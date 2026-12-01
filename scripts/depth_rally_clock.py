"""Fresh-seed timing validation. Freeze strong outer flight curves while refining junction times."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import odeint
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from badminton.inverse import LOWER, UPPER, _motion
from badminton.observations import ContactWindow
from badminton.posterior import fit_map, flight_states, soft_l1_residual
from badminton.rally import RallyObservations, fit_rally
from badminton.reconstruct import write_json
from scripts.depth_rally import CFG, K, OUT, aggregate, bridge, create, error_pair, local_model, score


def move_to(state, elapsed):
    if elapsed >= 0:
        return flight_states(state,[elapsed],K)[0]
    # The manual window permits the actual racket to precede the nominal
    # start by at most 25 ms. Integrate the fitted *outgoing* lift back to it.
    return odeint(_motion, state, [0., elapsed], args=(K,),rtol=2e-9,atol=3e-11)[-1]


def estimate_times(camera, t, uv, train, windows, states):
    nominal = np.array([w.time_s for w in windows])
    safe = train & (t > windows[1].latest_s) & (t < windows[2].earliest_s)
    t_fit, uv_fit = t[safe], uv[safe]
    radius = CFG["manual_radius_s"]
    def values(x):
        left = nominal[1] + x[3]
        right = nominal[2] + x[4]
        start = move_to(states[0], left-nominal[0])[:3]
        target = move_to(states[2], right-nominal[2])
        theta = np.r_[start, x[:3]]
        path = flight_states(theta, np.r_[t_fit-left,right-left],K)
        return path, target, theta, np.array([nominal[0],left,right])
    def residual(x):
        path,target,_,_ = values(x)
        pixel = (camera.project(path[:-1,:3])-uv_fit)/CFG["pixel_sd"]
        return np.r_[soft_l1_residual(pixel.ravel(),2.),(path[-1,:3]-target[:3])/.001,
                     x[3:] / (radius/np.sqrt(3.))]
    result = least_squares(residual,np.r_[states[1,3:],0.,0.],
                           bounds=(np.r_[LOWER[3:],-radius,-radius],np.r_[UPPER[3:],radius,radius]),
                           x_scale=[40.,12.,12.,.015,.015],max_nfev=150,diff_step=1e-5)
    _,target,theta,times = values(result.x)
    dt = times[2]-times[1]
    def seam(v):
        return flight_states(np.r_[theta[:3],v],[dt],K)[0,:3]-target[:3]
    exact = least_squares(seam,theta[3:],bounds=(LOWER[3:],UPPER[3:]),
                          xtol=1e-10,ftol=1e-12,gtol=1e-10)
    if not result.success or not exact.success or np.linalg.norm(exact.fun)>1e-6:
        return None
    return times,np.vstack((states[0],np.r_[theta[:3],exact.x],target)),[True]*3


def run(seed):
    camera,t,raw,cov,train,hold,pose,_,nominal,truth,ref,owner = create(seed,"sharper_neighbours")
    exact = np.array(CFG["times_s"][:3])
    radius = CFG["manual_radius_s"]
    windows = [ContactWindow(s,s-radius if j else s,s+radius if j else s,"simulated manual") for j,s in enumerate(nominal)]
    feet = np.array([p.foot for p in pose])
    previous, records = {}, []
    for fault in ("clean","biased_middle"):
        uv = raw.copy()
        if fault == "biased_middle":
            uv[train & (owner==1)] += CFG["detector_bias_px"]
        obs = RallyObservations(t,uv,windows,source="monocular",feet_xy_m=feet,covariance_px2=cov)
        strict = fit_rally(camera,obs,train,estimate_times=True,use_terminal=False,fixed_k=K)
        frozen = (strict.contact_times_s,strict.launches,[s=="ok" for s in strict.segment_status])
        models = [local_model(camera,t,uv,cov,train,windows,j,feet,both=True) for j in range(3)]
        fits = [fit_map(m) for m in models]
        state,status,active,_ = bridge(models,fits,nominal,frozen[1:])
        locked = (nominal,state,status) if active else frozen
        updated = estimate_times(camera,t,uv,train,windows,state) if active else None
        methods = {"strict_window":frozen, "bridge_nominal":locked,
                   "bridge_window":updated if updated is not None else frozen}
        for name,(times,states,ok) in methods.items():
            scores, prediction = score(camera,t,raw,hold,truth,ref,owner,times,states,ok,exact)
            if fault=="clean":
                previous[name]=prediction
            else:
                scores["neighbour_shift"] = error_pair(prediction[:,:3]-previous[name][:,:3],owner!=1)
            records.append(dict(seed=seed,fault=fault,method=name,ok=[bool(x) for x in ok],
                                bridge_used=bool(active and (name=="bridge_nominal" or
                                                     (name=="bridge_window" and updated is not None))),
                                scores=scores))
    return records


def worker(seed):
    with threadpool_limits(limits=1):
        return run(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    start = CFG["clock_validation_seed_first"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [r for batch in pool.map(worker,range(start,start+CFG["n_seeds"])) for r in batch]
    summary = aggregate(records,["fault","method"])
    for row in records:
        assert row["scores"]["seam"][2] < 2e-12
    OUT.mkdir(exist_ok=True,parents=True)
    write_json(OUT/"clock-rallies.json",records)
    write_json(OUT/"clock-summary.json",summary)


if __name__ == "__main__":
    main()
