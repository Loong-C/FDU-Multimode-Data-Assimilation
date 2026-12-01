"""Singular modes, nonlinear competing solutions and ray curvature experiments."""

import argparse
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares

from scripts.depth_design import (DEFAULT_CONFIG, DEFAULT_OUT, Experiment, csv_write, json_write, read, ROOT)
from scripts.depth_passage import passage
from badminton.camera import Camera, look_at_camera
from badminton.court import HALF_LENGTH, SINGLES_HALF_WIDTH
from badminton.depth_information import depth_from_curvature, scaled_jacobian, spectrum, whiten_pixels
from badminton.flight import GRAVITY, simulate
from badminton.inverse import LOWER, UPPER, fit_track, predict_positions
from badminton.posterior import flight_states


def cameras(exp, launch=None):
    c = exp.camera
    target = np.array([0., 0., 2.])
    launch = exp.truth if launch is None else launch
    p, v = launch[:3], launch[3:6]
    horizontal = v[:2] / np.linalg.norm(v[:2])
    in_plane = np.r_[p[:2] - 30*horizontal, c.center[2]]
    angle = np.pi/4
    rotate = np.array([[np.cos(angle),-np.sin(angle),0.],[np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])
    r = c.R @ rotate.T
    rotated = Camera(c.image_size,c.focal_px,r,-r @ (p+rotate @ (c.center-p)),c.k1)
    far = Camera(c.image_size,c.focal_px,c.R,-c.R @ (p+1.5*(c.center-p)),c.k1)
    return dict(fuzhou=c, side=exp.camera2, rotated=rotated, far=far,
                in_plane=look_at_camera(in_plane, target, c.focal_px, c.image_size))


def singular_study(exp):
    rows, modes = [], []
    scales = np.array(exp.cfg["physical_scales_xyz_vxyz_logk_clock"])
    shots = read(ROOT / exp.cfg["source_shots"])["shots"]
    for shot, spec in shots.items():
        x = np.r_[spec["position_m"], spec["velocity_m_s"], np.log(exp.k)]
        f = simulate(x[:3], x[3:6], k=exp.k, dt=.002)
        for view, camera in cameras(exp,x).items():
            for span, fps, gap, sigma in [(s,25,False,1.) for s in (.12,.24,.48,1.2)] + [
                    (.48,50,False,1.), (.48,25,True,1.), (.48,25,False,2.)]:
                times = np.arange(int(np.floor(min(span, f.time[-1])*fps + 1e-8))+1)/fps
                if gap:
                    times = times[(times <= .08) | (times >= .40)]
                def path(q):
                    return predict_positions(q[:6], times, np.exp(q[6]))
                uv = camera.project(path(x))
                times = times[np.all((uv >= 0) & (uv < camera.image_size), axis=1)]
                if not len(times):
                    continue
                world = path(x)
                jxyz = scaled_jacobian(path, x, scales[:7])
                juv = scaled_jacobian(lambda q: camera.project(path(q)), x, scales[:7])
                # Flow composition makes d(pixel)/d(launch clock) = -J_initial * f(initial).
                acc = np.array([0.,0.,-GRAVITY]) - exp.k*np.linalg.norm(x[3:6])*x[3:6]
                rate = np.r_[x[3:6], acc] / scales[:6]
                clock_col = -(juv[:,:,:6] @ rate) * scales[7]
                j = whiten_pixels(np.concatenate([juv, clock_col[:,:,None]], axis=2), np.eye(2)*sigma**2)
                rays = (world-camera.center) / np.linalg.norm(world-camera.center, axis=1)[:,None]
                for dim in (6,7,8):
                    s, vt, rank, cov = spectrum(j[:,:dim])
                    row = dict(shot=shot, view=view, nominal_span_s=span, fps=fps, gap=int(gap),
                               sigma_px=sigma, points=len(times), visible_span_s=np.ptp(times),
                               parameters=dim, rank=rank, smallest=s[-1], condition=None,
                               hit_range_sd_m=None, weak_path_ray_fraction=None)
                    if cov is not None:
                        row["condition"] = s[0]/s[-1]
                        hit_ray = (x[:3] - camera.center) / np.linalg.norm(x[:3]-camera.center)
                        h = np.r_[hit_ray*scales[:3], np.zeros(dim-3)]
                        row["hit_range_sd_m"] = np.sqrt(h @ cov @ h)
                    if dim < 8:
                        v = vt[-1]
                        if v[0] < 0:
                            v = -v
                        move = jxyz[:,:,:dim] @ v
                        row["weak_path_ray_fraction"] = np.sum((rays*move).sum(axis=1)**2)/np.sum(move**2)
                        modes.append({k: row[k] for k in ("shot","view","nominal_span_s","fps","gap","sigma_px","parameters")} |
                                     dict(singular_values=s.tolist(), weak_scaled=v.tolist(),
                                          weak_physical=(v*scales[:dim]).tolist()))
                    rows.append(row)
    return rows, modes


def gauge_check(exp):
    shift = .02
    state = flight_states(exp.truth, [shift], exp.k)[0]
    times = np.arange(1, 9) / exp.fps
    a = predict_positions(exp.truth, times, exp.k)
    b = predict_positions(state, times-shift, exp.k)
    return dict(clock_shift_s=shift, contact_displacement_m=np.linalg.norm(state[:3]-exp.truth[:3]),
                max_world_m=np.max(np.linalg.norm(a-b, axis=1)),
                max_pixel_px=np.max(np.linalg.norm(exp.camera.project(a)-exp.camera.project(b),axis=1)))


def radial_speed_ambiguity(exp):
    """With exact depth, two radial speeds can give the very same angular acceleration."""
    pos, vel = exp.truth[:3], exp.truth[3:]
    ray = pos-exp.camera.center
    depth = np.linalg.norm(ray)
    ray /= depth
    radial = vel @ ray
    tangential = vel-radial*ray
    a = 2/depth
    damping = exp.k*np.linalg.norm(vel)+a*radial
    roots = np.roots([exp.k**2-a**2, 2*a*damping,
                      exp.k**2*(tangential@tangential)-damping**2])
    candidates = [r.real for r in roots if abs(r.imag)<1e-8 and abs(r.real-radial)>1e-5 and
                  abs(exp.k*np.hypot(r.real,np.linalg.norm(tangential))+a*r.real-damping)<1e-8]
    if not candidates:
        return dict(has_competitor=False)
    other = np.r_[pos,tangential+candidates[0]*ray]
    times = exp.master[::2]
    times = times[times <= exp.cfg["short_window_s"]+1e-10]
    duv = exp.camera.project(predict_positions(exp.truth,times,exp.k))-exp.camera.project(
        predict_positions(other,times,exp.k))
    gap = predict_positions(exp.truth,exp.score[-1:],exp.k)-predict_positions(other,exp.score[-1:],exp.k)
    return dict(has_competitor=True, depth_m=depth, radial_speeds_m_s=[radial,candidates[0]],
                longitudinal_speeds_m_s=[vel[0],other[3]], short_px_gap=np.linalg.norm(duv)/np.sqrt(len(times)),
                end_position_gap_m=np.linalg.norm(gap), k_m_inv=exp.k, two_over_depth_m_inv=a)


def nonlinear_profile(exp, out):
    # Gauge-free depth along the *measured first ray*. The two other launch
    # coordinates and velocity are free. No prior on depth or drag in this profile.
    rng = np.random.default_rng(exp.cfg["profile_seed"])
    t = exp.master[::2]
    pixels = exp.camera.project(exp.reference(t)) + rng.normal(0, exp.cfg["pixel_sigma"], (len(t),2))
    c, ray = exp.camera.rays(pixels[0])
    basis = null_space(ray.reshape(1,3))
    rows = []
    for span, k_mode in ((.12,"fixed"), (.12,"free"), (.48,"fixed"), (.48,"free")):
        keep = t <= span + 1e-10
        tt, yy = t[keep], pixels[keep]
        frozen = fit_track(exp.camera, tt, yy, k=exp.k).theta
        baseline = np.r_[basis.T @ (frozen[:3]-c), frozen[3:], np.log(exp.k)]
        bounds = (np.r_[[-1.,-1.],LOWER[3:],np.log(.075)],
                  np.r_[[1.,1.],UPPER[3:],np.log(.5)])
        dim = 6 if k_mode == "free" else 5
        for depth in np.arange(23., 41.001, .25):
            def unpack(q):
                return np.r_[c + depth*ray + basis @ q[:2], q[2:5]], np.exp(q[5]) if dim == 6 else exp.k
            def residual(q):
                x, k = unpack(q)
                return ((exp.camera.project(predict_positions(x, tt, k))-yy)/exp.cfg["pixel_sigma"]).ravel()
            starts = [baseline[:dim], np.r_[0.,0.,10.,3.,3.,np.log(.14)][:dim]]
            opts = [least_squares(residual, np.clip(seed, bounds[0][:dim]+1e-7, bounds[1][:dim]-1e-7),
                                  bounds=(bounds[0][:dim], bounds[1][:dim]), x_scale="jac",
                                  diff_step=1e-5, max_nfev=120) for seed in starts]
            converged = [opt for opt in opts if opt.success]
            best = min(converged or opts, key=lambda fit:fit.cost)
            x, k = unpack(best.x)
            world = predict_positions(x, tt, k)
            allowed = bool(converged and np.all(x >= LOWER) and np.all(x <= UPPER)
                           and np.min(world[:,2]) >= 0)
            rows.append(dict(span_s=span, drag=k_mode, depth_m=depth, chi2=2*best.cost, delta_chi2=None,
                             pixel_rmse=np.sqrt(2*best.cost/len(tt))*exp.cfg["pixel_sigma"],
                             admissible=int(allowed), converged_starts=len(converged),
                             start_cost_spread=abs(2*(opts[0].cost-opts[1].cost)), k_m_inv=k,
                             **dict(zip(("x","y","z","vx","vy","vz"),x))))
        group = [r for r in rows if r["span_s"] == span and r["drag"] == k_mode]
        minimum = min(r["chi2"] for r in group if r["admissible"])
        for r in group:
            r["delta_chi2"] = r["chi2"] - minimum

    csv_write(out/"profiles.csv", rows)
    figure = Figure(figsize=(11, 3.55), layout="constrained")
    ax, side, image = figure.subplots(1, 3)
    for (span, drag, color, style) in ((.12,"fixed","#255988","-"),(.12,"free","#255988","--"),
                                       (.48,"fixed","#a54925","-"),(.48,"free","#a54925","--")):
        g = [r for r in rows if r["span_s"]==span and r["drag"]==drag and r["admissible"]]
        ax.plot([r["depth_m"] for r in g],[r["delta_chi2"] for r in g],style,color=color,
                label=f"{span:.2f}s / {drag} k")
    ax.axhline(3.84, color="0.45", linestyle=":")
    ax.set(xlabel="Launch depth on first ray (m)",ylabel=r"Profile $\Delta\chi^2$",ylim=(-.4,12))
    ax.legend(fontsize=8)
    # Require a feasible launch and above-ground flight over the plotted interval.
    feasible = [r for r in rows if r["span_s"] == .12 and r["drag"] == "fixed" and r["admissible"]
                and r["delta_chi2"] <= 3.84 and predict_positions(
                    [r[k] for k in ("x","y","z","vx","vy","vz")],exp.score,r["k_m_inv"])[-1,2]>=0]
    def normal_return(r):
        x = [r[key] for key in ("x","y","z","vx","vy","vz")]
        return (-HALF_LENGTH <= x[0] < 0 and abs(x[1]) <= SINGLES_HALF_WIDTH
                and passage(x,exp.score[-1],r["k_m_inv"]))
    ordinary = [r for r in feasible if normal_return(r)]
    endpoints = [ordinary[0], ordinary[-1]]
    trajectories, projected = [], []
    for r, color in zip(endpoints, ("#255988","#a54925")):
        x = [r[k] for k in ("x","y","z","vx","vy","vz")]
        world = predict_positions(x, exp.score, r["k_m_inv"])
        uv = exp.camera.project(world[:4])
        trajectories.append(world)
        projected.append(uv)
        side.plot(world[:,0],world[:,2],color=color,label=f'{r["depth_m"]:.2f} m')
        image.plot(*uv.T,color=color, lw=1.4)
    side.legend(fontsize=8)
    side.set(xlabel="Court length x (m)",ylabel="Height (m)",title="Competing physical paths")
    image.scatter(*pixels[:4].T,color="black",s=12,label="Four observations")
    image.set(xlabel="u (px)",ylabel="v (px)",title="Observed image window")
    image.invert_yaxis()
    image.legend(fontsize=8)
    figure.savefig(out/"depth-profile.png",dpi=155)
    return dict(depths_m=[r["depth_m"] for r in endpoints],
                before_return_filter_depths_m=[feasible[0]["depth_m"],feasible[-1]["depth_m"]],
                launch_gap_m=np.linalg.norm(trajectories[0][0]-trajectories[1][0]),
                four_frame_pixel_rms_gap=np.sqrt(np.mean(np.sum((projected[0]-projected[1])**2,axis=1))),
                fit_rmse_px=[r["pixel_rmse"] for r in endpoints],
                grid_step_m=.25, reference_delta_chi2=3.84)


def curvature_study(exp):
    rows = []
    for view, camera in cameras(exp).items():
        for frames in (5,9,15):
            times = .28 + (np.arange(frames)-frames//2)/25
            uv = camera.project(exp.reference(times))
            if not np.all((uv >= 0) & (uv < camera.image_size)):
                raise ValueError("Curvature window left the image")
            truth = np.linalg.norm(exp.reference(.28) - camera.center)
            for sigma in (0.,.25,1.):
                samples, accepted = [], []
                for i in range(exp.cfg["curvature_replicates"] if sigma else 1):
                    rng = np.random.default_rng(np.random.SeedSequence([exp.cfg["seed"]+1,i]))
                    errors = rng.normal(size=(15,2))[7-frames//2:8+frames//2]
                    depth, _, _, resolved = depth_from_curvature(camera,times,uv+sigma*errors,sigma)
                    if np.isfinite(depth):
                        samples.append(depth)
                        if resolved:
                            accepted.append(depth)
                rows.append(dict(view=view, frames=frames, span_s=times[-1]-times[0], sigma_px=sigma,
                                 true_depth_m=truth, trials=exp.cfg["curvature_replicates"] if sigma else 1,
                                 finite=len(samples), positive=int(np.sum(np.array(samples)>0)),
                                 resolved=len(accepted), median_absolute_error_all_finite_m=
                                 np.median(np.abs(np.array(samples)-truth)) if samples else None,
                                 median_absolute_error_resolved_m=
                                 np.median(np.abs(np.array(accepted)-truth)) if accepted else None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    exp = Experiment(read(args.config))
    rows, modes = singular_study(exp)
    csv_write(args.out/"spectra.csv", rows)
    json_write(args.out/"weak-modes.json", modes)
    csv_write(args.out/"curvature.csv", curvature_study(exp))
    json_write(args.out/"profile-and-clock.json",
               dict(competition=nonlinear_profile(exp,args.out), clock=gauge_check(exp),
                    radial_speed=radial_speed_ambiguity(exp)))


if __name__ == "__main__":
    main()
