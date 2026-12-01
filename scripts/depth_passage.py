"""Isolate extra optimizer starts from the information of a confirmed normal return."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares

from scripts.depth_design import csv_write, json_write, read, ROOT
from badminton.camera import Camera
from badminton.court import DOUBLES_HALF_WIDTH, net_height
from badminton.flight import simulate
from badminton.inverse import fit_track, LOWER, UPPER, PRIOR_MEAN, PRIOR_STD, predict_positions


def crossing_coordinates(v, t_net, y_net, extra_height, times, end, k):
    """Eliminate launch xyz by translating one displacement curve through the net.

    vx > 0 fixes the direction throughout a flight. Monotone x gives exactly
    one net passage. There is no interior minimum of z during free flight.
    """
    offsets = predict_positions(np.r_[np.zeros(3),v], np.r_[t_net, end, times], k)
    at_net, at_end = offsets[:2]
    min_height = max(net_height(y_net), at_net[2], at_net[2]-at_end[2])
    start = np.array([0., y_net, min_height+extra_height]) - at_net
    return np.r_[start,v], start+offsets[2:]


def passage(theta, end, k):
    endpoint = predict_positions(theta, [end], k)[0]
    if theta[0] >= 0 or endpoint[0] <= 0 or min(theta[2], endpoint[2]) < -1e-7:
        return False
    t = brentq(lambda s: predict_positions(theta,[s],k)[0,0], 0, end)
    _, y, z = predict_positions(theta,[t],k)[0]
    return bool(abs(y) <= DOUBLES_HALF_WIDTH + 1e-7 and
                z >= net_height(np.clip(y,-DOUBLES_HALF_WIDTH,DOUBLES_HALF_WIDTH))-1e-7)


def compare(cfg, index):
    shape, draw = divmod(index,cfg["repeats_per_state"])
    theta = np.asarray(cfg["held_out_states"][shape])
    rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"],shape,draw]))
    cam = Camera.from_dict(read(ROOT / cfg["camera"]))
    end, k = cfg["receive_time_s"], cfg["k_m_inv"]
    if not passage(theta,end,k):
        raise ValueError("Generator violates its confirmed ordinary return")
    t = np.asarray(cfg["left_times_s"])
    score = np.linspace(0,end,19)
    truth = simulate(theta[:3],theta[3:],k=k,dt=.001)
    assert truth.time[-1] >= end
    def reference(times):
        return np.stack([np.interp(times,truth.time,col) for col in truth.position.T],axis=-1)
    xyz = reference(score)
    directions = xyz-cam.center
    directions /= np.linalg.norm(directions,axis=1)[:,None]
    uv = cam.project(reference(t)) + rng.normal(size=(len(t),2))
    ray = cam.rays(uv[0])[1]
    anchor = theta[:3] + cfg["hit_anchor_sigma_m"]*rng.normal(size=3)
    frozen = fit_track(cam,t,uv,k=k)
    x0 = frozen.theta
    rows = []
    for has_anchor in (False, True):
        def residual(x, positions):
            parts = [(cam.project(positions)-uv).ravel(),(x-PRIOR_MEAN)/PRIOR_STD]
            if has_anchor:
                parts.append((x[:3]-anchor)/cfg["hit_anchor_sigma_m"])
            return np.concatenate(parts)

        def cartesian(x):
            return residual(x, predict_positions(x,t,k))

        def crossing(q):
            x, positions = crossing_coordinates(q[3:],*q[:3],t,end,k)
            # Maintain the same generous Stage 4 launch box; final fits are checked.
            box = (np.minimum(x[:3]-LOWER[:3],0)+np.maximum(x[:3]-UPPER[:3],0)) / 1e-4
            return np.r_[residual(x,positions),box]

        tangential_v = x0[3:]-ray*(ray @ x0[3:])
        seeds = [x0,*[np.r_[x0[:3],tangential_v+rv*ray] for rv in (-25., 8., 32.)]]
        cart = []
        for seed in seeds:
            opt = least_squares(cartesian,np.clip(seed,LOWER+1e-6,UPPER-1e-6),
                                bounds=(LOWER,UPPER),x_scale=PRIOR_STD,diff_step=1e-5)
            if opt.success and predict_positions(opt.x,[t[-1]],k)[0,2] >= -1e-6:
                cart.append((opt.cost,opt.x))
            elif not cart and seed is x0:
                # Preserve a missing single-start fit even if subsequent starts succeed.
                cart.append((np.inf,None))
        single = cart[0][1] if has_anchor else x0
        multi = min(cart,key=lambda pair:pair[0])[1] if cart else None
        constrained = []
        if multi is not None and passage(multi,end,k):
            constrained.append((np.sum(cartesian(multi)**2)/2, multi))
        low = [1e-6,-DOUBLES_HALF_WIDTH,0,1e-5,-130,-130]
        high = [end-1e-6,DOUBLES_HALF_WIDTH,15,130,130,130]
        for tc, seed in zip((.12,end*.55,end*.8), (seeds[0],seeds[2],seeds[3])):
            trial = predict_positions(seed,[tc],k)[0]
            q = np.r_[tc,trial[1],max(.05,trial[2]-1.53),max(4.,seed[3]),seed[4:]]
            opt = least_squares(crossing,np.clip(q,np.array(low)+1e-7,np.array(high)-1e-7),
                                bounds=(low,high),x_scale=[.2,1,1,10,10,10],max_nfev=220,
                                diff_step=1e-5)
            x, _ = crossing_coordinates(opt.x[3:],*opt.x[:3],t,end,k)
            if (opt.success and np.all(x >= LOWER-1e-5) and np.all(x <= UPPER+1e-5)
                    and passage(x,end,k)):
                constrained.append((np.sum(cartesian(x)**2)/2,x))
        hard = min(constrained,key=lambda pair:pair[0])[1] if constrained else None
        for method,x in (("single",single),("multistart",multi),("verified_passage",hard)):
            row = dict(shape=shape,seed=draw,anchor=int(has_anchor),method=method,ok=int(x is not None),
                       normal=None,xyz_m=None,radial_m=None,left_px=None,hit_m=None,objective=None,
                       below_floor_frames=None)
            row.update(zip(("x","y","z","vx","vy","vz"), x if x is not None else [None]*6))
            if x is not None:
                est = predict_positions(x,score,k)
                err = est-xyz
                row.update(normal=int(passage(x,end,k)),xyz_m=np.sqrt(np.mean(np.sum(err**2,axis=1))),
                           radial_m=np.sqrt(np.mean(np.sum(err*directions,axis=1)**2)),
                           left_px=np.sqrt(np.mean(np.sum((cam.project(predict_positions(x,t,k))-uv)**2,axis=1))),
                           hit_m=np.linalg.norm(err[0]),objective=np.sum(cartesian(x)**2)/2,
                           below_floor_frames=int(np.sum(est[:,2] < -1e-7)))
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/depth-study/passage.json")
    parser.add_argument("--out",type=Path,default=ROOT/"results/depth-study/passage")
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    cfg = read(args.config)
    indices = range(cfg["repeats_per_state"]*len(cfg["held_out_states"]))
    run = partial(compare,cfg)
    if args.workers == 1:
        groups = list(map(run,indices))
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            groups = list(pool.map(run,indices))
    rows = [row for group in groups for row in group]
    # Common replicates across all six arms, even with a solver failure.
    common = {(g[0]["shape"],g[0]["seed"]) for g in groups if all(r["ok"] for r in g)}
    summary = []
    for has_anchor in (0,1):
        for method in ("single","multistart","verified_passage"):
            arm = [r for r in rows if r["anchor"]==has_anchor and r["method"]==method]
            matched = [r for r in arm if (r["shape"],r["seed"]) in common]
            row = dict(anchor=has_anchor,method=method,attempts=len(arm),fitted=sum(r["ok"] for r in arm),
                       matched=len(matched),crossed=sum(r["normal"] for r in matched),
                       below_floor_frames=sum(r["below_floor_frames"] for r in matched))
            for metric in ("xyz_m","radial_m","hit_m","left_px"):
                row[metric]=np.sqrt(np.mean([r[metric]**2 for r in matched])) if matched else None
            summary.append(row)
    args.out.mkdir(parents=True,exist_ok=True)
    csv_write(args.out/"runs.csv",rows)
    json_write(args.out/"common-summary.json",summary)


if __name__ == "__main__":
    main()
