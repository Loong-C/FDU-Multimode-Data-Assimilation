"""Finite changes in native pixel observations, followed by complete reinitialization and fitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import create_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import (ACCEPTANCE, OUT, check_selection, fit_estimator, read, source_digest)


def perturb(case, pattern, amplitude):
    observations=case.observations
    times=observations.times_s
    rng=np.random.default_rng(np.random.SeedSequence([case.seed,48377]))
    angle=rng.uniform(-np.pi,np.pi)
    direction=np.array([np.cos(angle),np.sin(angle)])
    angles=rng.uniform(-np.pi,np.pi,len(times))
    short_start=observations.contacts[1].time_s
    short_end=observations.contacts[2].time_s
    take=case.fit_mask.copy()
    if pattern=="short_translation":
        take &= (times>=short_start)&(times<short_end)
    elif pattern=="short_block":
        take &= (times>=short_start+.25*(short_end-short_start)) & (
            times<=short_start+.75*(short_end-short_start))
    shift=np.broadcast_to(direction,(len(times),2)).copy()
    if pattern=="independent_jitter":
        shift=np.column_stack([np.cos(angles),np.sin(angles)])
    shifted=observations.uv.copy()
    shifted[take]+=amplitude*shift[take]
    return replace(case,observations=replace(observations,uv=shifted)),int(take.sum())


def fit_and_predict(case,method):
    try:
        fitted=fit_estimator(method,case)
        predicted,_=fitted.predict(case.score_time)
        return fitted,predicted
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError):
        return None,np.full((len(case.score_time),3),np.nan)


def worker(job):
    seed,scenario,methods=job
    protocol=read(ACCEPTANCE)["finite_pixel_stability"]
    case=create_case(seed,scenario)
    truth=case.true_states[:,:3]
    ray=truth-case.true_camera.center
    ray/=np.linalg.norm(ray,axis=1)[:,None]
    rows=[]
    with threadpool_limits(limits=1):
        nominal={method:fit_and_predict(case,method) for method in methods}
        for pattern in protocol["patterns"]:
            for amplitude in protocol["amplitude_euclidean_px"]:
                changed,count=perturb(case,pattern,amplitude)
                fits={method:fit_and_predict(changed,method) for method in methods}
                common=np.ones(len(case.score_time),bool)
                for method in methods:
                    common &= np.isfinite(nominal[method][1]).all(axis=1)
                    common &= np.isfinite(fits[method][1]).all(axis=1)
                for method in methods:
                    fit,pred=fits[method]
                    base,original=nominal[method]
                    delta=pred-original
                    radial=np.sum(delta*ray,axis=1)
                    valid=np.isfinite(pred).all(axis=1)&np.isfinite(original).all(axis=1)
                    neighbour=common & (case.owner!=1)
                    common_count=int(common.sum())
                    row=dict(seed=seed,scenario=scenario,method=method,pattern=pattern,
                             amplitude_px=amplitude,shifted_input_count=count,planned=len(pred),
                             available=int(valid.sum()),common=common_count,
                             xyz_sse=float(np.sum(delta[common]**2)),
                             radial_sse=float(np.sum(radial[common]**2)),
                             transverse_sse=float(np.sum(delta[common]**2)-np.sum(radial[common]**2)),
                             truth_sse=float(np.sum((pred[common]-truth[common])**2)),
                             base_truth_sse=float(np.sum((original[common]-truth[common])**2)),
                             neighbour_sse=float(np.sum(delta[neighbour]**2)),neighbour_n=int(neighbour.sum()),
                             max_point_m=float(np.max(np.linalg.norm(delta[common],axis=1))) if common_count else None,
                             own_path_rmse_m=float(np.linalg.norm(delta[valid])/np.sqrt(valid.sum())) if valid.any() else None,
                             own_max_point_m=float(np.max(np.linalg.norm(delta[valid],axis=1))) if valid.any() else None,
                             contact_shift_m=(np.linalg.norm(fit.launches[:,:3]-base.launches[:,:3],axis=1).tolist()
                                               if fit is not None and base is not None else None))
                    rows.append(row)
    return rows


def summarize(rows):
    keys=sorted({(r["scenario"],r["pattern"],r["amplitude_px"],r["method"]) for r in rows})
    summary=[]
    for scenario,pattern,amplitude,method in keys:
        group=[r for r in rows if (r["scenario"],r["pattern"],r["amplitude_px"],r["method"])==
               (scenario,pattern,amplitude,method)]
        n=sum(r["common"] for r in group)
        individual=[np.sqrt(r["xyz_sse"]/r["common"]) for r in group if r["common"]]
        own=[r["own_path_rmse_m"] for r in group if r["own_path_rmse_m"] is not None]
        row=dict(scenario=scenario,pattern=pattern,amplitude_px=amplitude,method=method,
                 rallies=len(group),planned=sum(r["planned"] for r in group),
                 available=sum(r["available"] for r in group),common=n,
                 p90_rally_change_m=float(np.quantile(individual,.90)) if individual else None,
                 p90_own_rally_change_m=float(np.quantile(own,.90)) if own else None,
                 own_max_point_change_m=max((r["own_max_point_m"] for r in group if r["own_max_point_m"] is not None),default=None),
                 max_point_change_m=max((r["max_point_m"] for r in group if r["max_point_m"] is not None),default=None))
        for metric in ("xyz","radial","transverse","truth","base_truth"):
            row[metric+"_rms_m"]=float(np.sqrt(sum(r[metric+"_sse"] for r in group)/n)) if n else None
        row["amplification_m_per_px"]=row["xyz_rms_m"]/amplitude if n else None
        summary.append(row)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("development","test"),default="development")
    parser.add_argument("--methods",nargs="+",default=["baseline"])
    parser.add_argument("--count",type=int)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    acceptance=read(ACCEPTANCE)
    config=acceptance["simulation"]
    count=args.count or config[args.phase+"_count"]
    first=config[args.phase+"_seed_first"]
    selection=None
    if args.phase=="test":
        selection=check_selection(args.methods)
        if count!=config["test_count"]:
            raise ValueError("All test seeds must be evaluated")
    path=args.out or OUT/("stability-"+args.phase)
    path.mkdir(parents=True,exist_ok=True)
    jobs=[(seed,scenario,args.methods) for seed in range(first,first+count)
          for scenario in acceptance["finite_pixel_stability"]["scenarios"]]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in pool.map(worker,jobs):
            rows.extend(group)
            print(group[0]["seed"],group[0]["scenario"],"finished",flush=True)
    if selection is not None and check_selection(args.methods)!=selection:
        raise ValueError("Candidate seal changed while stability evaluation was running")
    write_json(path/"runs.json",rows)
    write_json(path/"summary.json",summarize(rows))
    write_json(path/"protocol.json",dict(acceptance=acceptance,selection=selection,
               code_sha=source_digest(Path(__file__)),phase=args.phase,count=count,methods=args.methods))


if __name__=="__main__":
    main()
