"""Paired observation designs on the Stage 2 drive, with matched scoring clocks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares

ROOT = Path(__file__).resolve().parents[1]
from badminton.camera import Camera, look_at_camera
from badminton.depth_information import scaled_jacobian, spectrum, whiten_pixels
from badminton.flight import simulate
from badminton.inverse import LOWER, UPPER, PRIOR_MEAN, PRIOR_STD, fit_track, predict_positions


DEFAULT_CONFIG = ROOT / "configs/depth-study/design.json"
DEFAULT_OUT = ROOT / "results/depth-study/design"
DESIGNS = ("short", "half_pixel_noise", "double_fps", "long_window", "middle_occlusion",
           "hit_height", "xyz_hit", "xyz_apex", "xyz_net", "xyz_receive",
           "net_height_at_time", "ground_at_time", "landing_xyzt",
           "view2_hit", "view2_receive", "view2_both", "focal_bias", "drag_bias",
           "long_clean", "long_focal_bias", "long_drag_bias")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def json_write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


class Experiment:
    def __init__(self, cfg):
        self.cfg = cfg
        self.camera = Camera.from_dict(read(ROOT / cfg["camera"]))
        self.camera2 = look_at_camera(cfg["second_camera_center_m"], [0, 0, 2],
                                      self.camera.focal_px, self.camera.image_size)
        self.k = cfg["fixed_drag_m_inv"]
        shot = read(ROOT / cfg["source_shots"])["shots"][cfg["design_shot"]]
        self.truth = np.r_[shot["position_m"], shot["velocity_m_s"]]
        self.flight = simulate(self.truth[:3], self.truth[3:], k=self.k, dt=.0005)
        f = self.flight
        self.events = dict(hit=0., apex=f.apex_time, net=np.interp(0., f.position[:, 0], f.time),
                           receive=cfg["score_until_s"], landing=f.time[-1])
        self.scale = np.array(cfg["physical_scales_xyz_vxyz_logk_clock"][:6])
        self.fps = cfg["primary_fps"]
        self.master = np.arange(round(cfg["long_window_s"] * 2 * self.fps) + 1) / (2 * self.fps)
        self.score = np.arange(round(cfg["score_until_s"] * self.fps) + 1) / self.fps
        self.score_xyz = self.reference(self.score)
        self.directions = self.score_xyz - self.camera.center
        self.directions /= np.linalg.norm(self.directions, axis=1)[:, None]

    def reference(self, times):
        # Independent RK4 reference, with explicit event times retained.
        return np.stack([np.interp(times, self.flight.time, coord)
                         for coord in self.flight.position.T], axis=-1)

    def design(self, name):
        cfg = self.cfg
        times = self.master
        long = name.startswith("long_") or name == "middle_occlusion"
        keep = times <= cfg["long_window_s" if long else "short_window_s"] + 1e-10
        if name != "double_fps":
            keep &= np.arange(len(times)) % 2 == 0
        if name == "middle_occlusion":
            keep &= (times <= .08) | (times >= .40)
        sigma = cfg["pixel_sigma"] * (.5 if name == "half_pixel_noise" else 1.)
        if name == "long_clean":
            sigma = .01  # weight for exact observations in the frozen MAP fit
        c = self.camera
        if name.endswith("focal_bias"):
            c = Camera(c.image_size, c.focal_px * 1.01, c.R, c.t, c.k1)
        k = self.k * (1.20 if name.endswith("drag_bias") else 1.)
        aux = None
        if name.startswith("xyz_"):
            aux = ("xyz", [self.events[name[4:]]], cfg["anchor_xyz_sigma_m"])
        elif name in ("hit_height", "net_height_at_time", "ground_at_time"):
            event = {"hit_height":"hit", "net_height_at_time":"net", "ground_at_time":"landing"}[name]
            aux = ("height", [self.events[event]], cfg["height_sigma_m"])
        elif name == "landing_xyzt":
            aux = ("xyz", [self.events["landing"]], cfg["anchor_xyz_sigma_m"])
        elif name.startswith("view2_"):
            sites = ("hit", "receive") if name == "view2_both" else [name[6:]]
            aux = ("view2", [self.events[site] for site in sites], cfg["second_view_sigma_px"])
        return keep, c, k, sigma, aux

    def aux_observe(self, positions, aux):
        kind = aux[0]
        if kind == "view2":
            return self.camera2.project(positions)
        if kind == "height":
            return positions[:, 2:3]
        return positions


def local_design(exp, name):
    keep, camera, k, sigma, aux = exp.design(name)
    j = scaled_jacobian(lambda x: camera.project(predict_positions(x, exp.master[keep], k)),
                        exp.truth, exp.scale)
    j = whiten_pixels(j, np.eye(2) * sigma**2)
    if aux:
        ja = scaled_jacobian(lambda x: exp.aux_observe(predict_positions(x, aux[1], k), aux),
                             exp.truth, exp.scale)
        j = np.vstack([j, ja.reshape(-1, 6) / aux[2]])
    values, _, rank, cov = spectrum(j)
    dxyz = scaled_jacobian(lambda x: predict_positions(x, exp.score, k), exp.truth, exp.scale)
    radial = np.einsum("ti,tij->tj", exp.directions, dxyz)
    return dict(design=name, left_points=int(keep.sum()), s_min=values[-1], rank=rank,
                condition=values[0]/values[-1],
                mean_radial_variance_m2=np.trace(radial @ cov @ radial.T)/len(radial))


def landing(theta, k):
    def height(t):
        return predict_positions(theta, [t], k)[0, 2]
    if theta[2] <= 1e-8 and theta[5] <= 0:
        return theta[:2]
    hit = brentq(height, 1e-9, 30., xtol=1e-8)
    return predict_positions(theta, [hit], k)[0, :2]


def run_one(exp, replicate):
    rng = np.random.default_rng(np.random.SeedSequence([exp.cfg["seed"], replicate]))
    noise = rng.normal(size=(len(exp.master), 2))
    spatial = rng.normal(size=(1, 3))
    stereo = rng.normal(size=(2, 2))  # fixed to event, independent across events
    left = exp.camera.project(exp.reference(exp.master))
    baseline = {}
    rows = []
    for name in DESIGNS:
        keep, cam, k, sigma, aux = exp.design(name)
        times = exp.master[keep]
        pixels = left[keep] if name == "long_clean" else (left + sigma * noise)[keep]
        aux_times = [] if aux is None else aux[1]
        all_times = np.r_[times, aux_times]
        aux_y = None
        if aux:
            aux_noise = spatial
            if aux[0] == "height":
                aux_noise = spatial[:, 2:3]
            elif aux[0] == "view2":
                aux_noise = stereo[[0 if t == 0 else 1 for t in aux_times]]
            aux_y = exp.aux_observe(exp.reference(aux_times), aux) + aux[2] * aux_noise

        def residual(x):
            xyz = predict_positions(x, all_times, k)
            image = (cam.project(xyz[:len(times)]) - pixels) / sigma
            parts = [image.ravel(), (x - PRIOR_MEAN) / PRIOR_STD]
            if aux:
                parts.append(((exp.aux_observe(xyz[len(times):], aux) - aux_y) / aux[2]).ravel())
            return np.concatenate(parts)

        row = dict(replicate=replicate, design=name, status="ok", n_score=len(exp.score),
                   n_above_floor=None, xyz_rmse_m=None, ray_rmse_m=None, cross_rmse_m=None,
                   first4_xyz_rmse_m=None, left_rmse_px=None, hit_m=None, height_rmse_m=None,
                   launch_speed_error_m_s=None, landing_xy_m=None, midpoint_depth_m=None,
                   midpoint_sd_m=None, midpoint_95_contains=None, near_parameter_bound=None,
                   original_xyz_rmse_m=None, original_objective=None, selected_objective=None)
        try:
            key = (tuple(times), sigma, k, cam.focal_px)
            if key not in baseline:
                baseline[key] = fit_track(cam, times, pixels, k=k, sigma_px=sigma)
            start = baseline[key].theta
            ray0 = cam.rays(pixels[0])[1]
            transversal = start[3:] - ray0*(ray0 @ start[3:])
            seeds = [np.r_[start[:3],transversal+rv*ray0] for rv in exp.cfg["extra_radial_seeds_m_s"]]
            candidates = []
            if aux:
                seeds.insert(0,start)
            else:
                candidates.append((np.sum(residual(start)**2)/2,start))
            original = None if aux else start
            for i,seed in enumerate(seeds):
                fit = least_squares(residual,np.clip(seed,LOWER+1e-6,UPPER-1e-6),
                                    bounds=(LOWER, UPPER),x_scale=exp.scale,
                                    max_nfev=140,diff_step=1e-5)
                if fit.success and predict_positions(fit.x,[times[-1]],k)[0,2] >= -1e-6:
                    candidates.append((fit.cost,fit.x))
                    if aux and i == 0:
                        original = fit.x
            if not candidates:
                raise ValueError("all starts failed to return an admissible fit")
            cost,x = min(candidates,key=lambda pair:pair[0])
            if original is not None:
                od = predict_positions(original,exp.score,k)-exp.score_xyz
                row["original_xyz_rmse_m"] = np.sqrt(np.mean(np.sum(od**2,axis=1)))
                row["original_objective"] = np.sum(residual(original)**2)/2
            row["selected_objective"] = cost
            pred = predict_positions(x, exp.score, k)
            if np.min(predict_positions(x, times, k)[:, 2]) < -1e-6:
                raise ValueError("predicted landing before a fitted left observation")
            diff = pred - exp.score_xyz
            ray = np.sum(exp.directions * diff, axis=1)
            cross = diff - ray[:, None] * exp.directions
            lerr = cam.project(predict_positions(x, times, k)) - pixels
            mid = len(exp.score) // 2
            def distance(state):
                return np.linalg.norm(predict_positions(state, exp.score[mid:mid+1], k)[0] - cam.center)
            jac = scaled_jacobian(residual, x, exp.scale)
            _, _, _, covariance = spectrum(jac)
            dr = scaled_jacobian(distance, x, exp.scale)
            sd = np.sqrt(dr @ covariance @ dr)
            truth_range = np.linalg.norm(exp.score_xyz[mid] - exp.camera.center)
            row.update(n_above_floor=int(np.sum(pred[:, 2] >= 0)),
                       xyz_rmse_m=np.sqrt(np.mean(np.sum(diff**2, axis=1))),
                       ray_rmse_m=np.sqrt(np.mean(ray**2)),
                       cross_rmse_m=np.sqrt(np.mean(np.sum(cross**2, axis=1))),
                       first4_xyz_rmse_m=np.sqrt(np.mean(np.sum(diff[exp.score <= exp.cfg["short_window_s"]]**2, axis=1))),
                       left_rmse_px=np.sqrt(np.mean(np.sum(lerr**2, axis=1))),
                       hit_m=np.linalg.norm(diff[0]), height_rmse_m=np.sqrt(np.mean(diff[:, 2]**2)),
                       launch_speed_error_m_s=abs(np.linalg.norm(x[3:]) - np.linalg.norm(exp.truth[3:])),
                       landing_xy_m=np.linalg.norm(landing(x, k) - exp.flight.position[-1, :2]),
                       midpoint_depth_m=distance(x), midpoint_sd_m=sd,
                       midpoint_95_contains=int(abs(truth_range-distance(x)) <= 1.96*sd),
                       near_parameter_bound=int(np.min(np.minimum(x-LOWER, UPPER-x)/exp.scale) < 1e-4))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            row["status"] = str(exc)
        rows.append(row)
    return rows


def summarize(rows):
    result = []
    for name in DESIGNS:
        group = [r for r in rows if r["design"] == name]
        ok = [r for r in group if r["status"] == "ok"]
        summary = dict(design=name, planned=len(group), fitted=len(ok),
                       scored_times=sum(r["n_score"] for r in ok),
                       above_floor_times=sum(r["n_above_floor"] for r in ok))
        for metric in ("xyz_rmse_m", "ray_rmse_m", "cross_rmse_m", "first4_xyz_rmse_m",
                       "left_rmse_px", "height_rmse_m", "hit_m", "launch_speed_error_m_s", "landing_xy_m"):
            summary[metric] = np.sqrt(np.mean([r[metric]**2 for r in ok])) if ok else None
        summary["covered_95"] = sum(r["midpoint_95_contains"] for r in ok)
        summary["median_95_width_m"] = np.median([3.92*r["midpoint_sd_m"] for r in ok]) if ok else None
        summary["bound_count"] = sum(r["near_parameter_bound"] for r in ok)
        result.append(summary)
    return result


def plot_design(out, rows, seed):
    from matplotlib.figure import Figure
    subset = ["short","half_pixel_noise","double_fps","long_window","hit_height","xyz_hit",
              "xyz_apex","xyz_net","xyz_receive","landing_xyzt","view2_hit","view2_receive","view2_both"]
    labels = ["4 detections over 0.12 s","Half coordinate noise","Double frame rate","0.48 s of detections",
              "Hit height","3D hit","3D apex","3D net passage","3D reception","3D landing + clock",
              "2nd view at hit","2nd view at reception","2nd view at both"]
    fig = Figure(figsize=(10,5.5),layout="constrained")
    ax, width = fig.subplots(1,2,gridspec_kw=dict(width_ratios=[1.5,1]), sharey=True)
    rng = np.random.default_rng(seed+2)
    baseline = {r["replicate"]:r for r in rows if r["design"]=="short" and r["status"]=="ok"}
    effects = []
    for i,name in enumerate(subset):
        arm = [r for r in rows if r["design"]==name and r["status"]=="ok" and r["replicate"] in baseline]
        if not arm:
            continue
        err = np.array([r["xyz_rmse_m"] for r in arm])
        base = np.array([baseline[r["replicate"]]["xyz_rmse_m"] for r in arm])
        ids = rng.integers(0,len(arm),(4000,len(arm)))
        estimates=np.sqrt(np.mean(err[ids]**2,axis=1))
        paired=estimates-np.sqrt(np.mean(base[ids]**2,axis=1))
        change=np.sqrt(np.mean(err**2))-np.sqrt(np.mean(base**2))
        lo, hi = np.quantile(paired,[.025,.975])
        effects.append(dict(design=name, matched_seeds=len(arm), rmse_change_m=change,
                            bootstrap_low_m=lo,bootstrap_high_m=hi))
        color = "#276084" if i<4 else "#9a4e29"
        ax.barh(i,np.sqrt(np.mean(err**2)),color=color,height=.56)
        ax.plot(np.quantile(estimates,[.025,.975]),[i,i],color="0.15",lw=1.1)
        interval=np.median([3.92*r["midpoint_sd_m"] for r in arm])
        width.barh(i,interval,color=color,height=.56)
        width.text(interval+.33,i,f'{sum(r["midpoint_95_contains"] for r in arm)}/{len(arm)}',
                   va="center",fontsize=8)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set(xlabel="3D RMSE over 0–0.72 s (m)",title="Point estimates and bootstrap intervals")
    width.set(xlabel="Median local 95% interval width (m)",title="Depth at 0.36 s · labels show coverage")
    width.set_xlim(0,width.get_xlim()[1]*1.17)
    fig.savefig(out/"observation-design.png",dpi=160)
    csv_write(out/"paired-bootstrap.csv",effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = read(args.config)
    exp = Experiment(cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_write(args.out/"fisher-design.csv", [local_design(exp, n) for n in DESIGNS])
    if args.workers == 1:
        runs = [run_one(exp, i) for i in range(cfg["replicates"])]
    else:
        from concurrent.futures import ProcessPoolExecutor
        from itertools import repeat
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            runs = list(pool.map(run_one, repeat(exp), range(cfg["replicates"])))
    rows = [r for group in runs for r in group]
    csv_write(args.out/"paired-runs.csv", rows)
    csv_write(args.out/"design-summary.csv", summarize(rows))
    plot_design(args.out, rows, cfg["seed"])
    json_write(args.out/"events.json", exp.events)
    print(f"{sum(r['status'] == 'ok' for r in rows)} / {len(rows)} fits")


if __name__ == "__main__":
    main()
