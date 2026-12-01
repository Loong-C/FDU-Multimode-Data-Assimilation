"""Reacquire visible ball pixels within manual time windows, preserving native holdout and occlusion."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import SCENARIOS,create_case
from badminton.depth3_rally import fit_depth3_rally
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator
from scripts.depth2_weak_pixels import amplified_direction
from scripts.depth3_rally_develop import OUT


def reacquire(case,scope="window"):
    obs=case.observations
    times=obs.times_s
    windows=np.logical_or.reduce([(times>=clock.earliest_s)&(times<=clock.latest_s) for clock in obs.contacts[1:]])
    # Only the simulated camera layer knows whether a pixel was actually
    # acquired. The fitting API receives the resulting mask and covariance.
    hidden=np.zeros(len(times),bool)
    if case.scenario in ("occlusion","combined"):
        hidden=(times>case.true_contact_times[1]+.06)&(times<case.true_contact_times[1]+.19)
    hold=np.arange(1,len(times)+1)%5==0
    uv=obs.uv.copy()
    raw=uv.copy()
    bias=None
    if case.scenario in ("coherent_bias","combined"):
        # The frozen generator corrupted only its own training samples. Newly
        # visible middle-flight samples must encounter the same tracking fault.
        stress=np.random.default_rng(np.random.SeedSequence(case.seed).spawn(5)[4])
        stress.uniform(-.15,.15,3)
        stress.choice([-1.,1.])
        bias=stress.choice([-1.,1.],2)*stress.uniform([4.,7.],[8.,13.])
        raw[case.fit_mask & (case.owner==1)]-=bias
    visible=np.all((raw>=0)&(raw<case.camera.image_size),axis=1)
    native=~hold & ~hidden & visible
    added=~case.fit_mask & native
    if scope=="window":
        added &= windows
    elif scope!="all_visible":
        raise ValueError("Unknown acquisition schedule")
    if bias is not None:
        uv[added & (case.owner==1)]+=bias
    assert not np.any(added&(hold|hidden|~visible))
    if scope=="all_visible":
        assert np.array_equal(case.fit_mask|added,native)
    return replace(case,observations=replace(obs,uv=uv),fit_mask=case.fit_mask|added),added


def jitter(case):
    rng=np.random.default_rng(np.random.SeedSequence([case.seed,48377]))
    rng.uniform(-np.pi,np.pi)
    angle=rng.uniform(-np.pi,np.pi,len(case.fit_mask))
    return np.c_[np.cos(angle),np.sin(angle)]


def fit(case,method):
    if method in ("multistart","clock_cells"):
        return fit_depth3_rally(case.camera,case.observations,case.fit_mask,method=method)
    return fit_estimator(method,case)


def fields(seed,scenario,schedule,method,est,case,added):
    xyz=est.predict(case.score_time)[0]
    delta=xyz-case.true_states[:,:3]
    ray=case.true_states[:,:3]-case.true_camera.center
    ray/=np.linalg.norm(ray,axis=1)[:,None]
    clock=1000*(est.contact_times_s[1:]-case.true_contact_times[1:])
    return dict(seed=seed,scenario=scenario,schedule=schedule,method=method,
                added_points=int(added.sum()),fit_points=int(case.fit_mask.sum()),planned=len(xyz),
                available=int(np.isfinite(xyz).all(axis=1).sum()),status=list(est.segment_status),
                clock_errors_ms=clock.tolist()),xyz,delta,ray


def task(job):
    seed,scenario,methods,stability,scope=job
    with threadpool_limits(limits=1):
        original=create_case(seed,scenario)
        expanded,added=reacquire(original,scope)
        cases={"old":original,scope:expanded}
        nominal={}
        rows=[]
        for schedule,case in cases.items():
            for method in methods:
                est=nominal["old",method][0] if schedule==scope and not added.any() else fit(case,method)
                row,pred,diff,ray=fields(seed,scenario,schedule,method,est,case,added)
                nominal[schedule,method]=(est,pred,diff)
                rows.append(row)
        common=np.logical_and.reduce([np.isfinite(h[1]).all(axis=1) for h in nominal.values()])
        for row in rows:
            diff=nominal[row["schedule"],row["method"]][2]
            short=common&(original.owner==1)
            radial=np.sum(diff[short]*ray[short],axis=1)
            row.update(common=int(common.sum()),short=int(short.sum()),
                       xyz_sse=float(np.sum(diff[common]**2)),short_los_sse=float(radial@radial),
                       max_error_m=float(np.max(np.linalg.norm(diff[common],axis=1))) if common.any() else None)
        changes=[]
        if stability and scenario in ("manual_clean","occlusion","combined"):
            patterns={"independent_jitter":jitter(original)}
            if seed in (87001,87012,87018) and scenario=="manual_clean":
                direction,_=amplified_direction(original,nominal["old","baseline"][0])
                train=original.fit_mask
                for axis in range(2):
                    direction[added,axis]=np.interp(original.score_time[added],original.score_time[train],
                                                    direction[train,axis])
                patterns["baseline_weak_extended"]=direction
            for pattern,direction in patterns.items():
                signs=(-1,1) if pattern=="baseline_weak_extended" else (1,)
                amp=3 if pattern=="baseline_weak_extended" else 2
                for sign in signs:
                    shifted={}
                    for schedule,case in cases.items():
                        shift=np.zeros_like(direction)
                        shift[case.fit_mask]=amp*sign*direction[case.fit_mask]
                        perturbed=replace(case,observations=replace(case.observations,uv=case.observations.uv+shift))
                        for method in methods:
                            if schedule==scope and not added.any():
                                shifted[schedule,method]=shifted["old",method]
                            else:
                                shifted[schedule,method]=fit(perturbed,method).predict(case.score_time)[0]
                    common_change=common.copy()
                    for p in shifted.values():
                        common_change &= np.isfinite(p).all(axis=1)
                    for (schedule,method),p in shifted.items():
                        base=nominal[schedule,method][1]
                        d=p-base
                        valid=np.isfinite(d).all(axis=1)
                        changes.append(dict(seed=seed,scenario=scenario,schedule=schedule,method=method,pattern=pattern,sign=sign,
                            amplitude=amp,added_points=int(added.sum()),shifted_fit_points=int(cases[schedule].fit_mask.sum()),
                            maximum_extra_input_shift_px=float(np.max(np.linalg.norm(amp*direction[added],axis=1)))
                                if added.any() and schedule==scope else None,
                            common=int(common_change.sum()),planned=len(p),available=int(valid.sum()),
                            path_change_sse=float(np.sum(d[common_change]**2)),
                            path_change_m=float(np.linalg.norm(d[common_change])/np.sqrt(common_change.sum()))
                                if common_change.any() else None))
        print(seed,scenario,"added",added.sum(),flush=True)
        return rows,changes


def summarize(rows):
    out=[]
    for scenario in ["all",*dict.fromkeys(r["scenario"] for r in rows)]:
        for schedule in dict.fromkeys(r["schedule"] for r in rows):
            for method in dict.fromkeys(r["method"] for r in rows):
                group=[r for r in rows if r["schedule"]==schedule and r["method"]==method and scenario in ("all",r["scenario"])]
                n=sum(r["common"] for r in group)
                short=sum(r["short"] for r in group)
                clocks=np.array([r["clock_errors_ms"] for r in group])
                out.append(dict(scenario=scenario,schedule=schedule,method=method,cases=len(group),
                    planned=sum(r["planned"] for r in group),available=sum(r["available"] for r in group),common=n,
                    xyz_rmse_m=float(np.sqrt(sum(r["xyz_sse"] for r in group)/n)),
                    short_los_rmse_m=float(np.sqrt(sum(r["short_los_sse"] for r in group)/short)),
                    clock_mae_ms=float(np.mean(abs(clocks))),clock_rmse_ms=float(np.sqrt(np.mean(clocks**2))),
                    p90_rally_rmse_m=float(np.quantile([np.sqrt(r["xyz_sse"]/r["common"]) for r in group if r["common"]],.9)),
                    newly_acquired_pixels=sum(r["added_points"] for r in group) if schedule!="old" else 0))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,nargs="+",default=list(range(87001,87025)))
    parser.add_argument("--scenarios",nargs="+",choices=SCENARIOS,default=SCENARIOS)
    parser.add_argument("--methods",nargs="+",choices=("baseline","feet_posture_white","multistart","clock_cells"),default=["baseline","feet_posture_white"])
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--no-stability",action="store_true")
    parser.add_argument("--scope",choices=("window","all_visible"),default="window")
    parser.add_argument("--output",default="window-acquisition-development")
    args=parser.parse_args()
    if any(not 87001<=s<=87024 for s in args.seeds):
        raise ValueError("Acquisition development uses only the original 24 seeds")
    rows,changes=[],[]
    jobs=[(s,t,args.methods,not args.no_stability,args.scope) for s in args.seeds for t in args.scenarios]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group,challenge in pool.map(task,jobs):
            rows.extend(group)
            changes.extend(challenge)
    directory=OUT/args.output
    directory.mkdir(exist_ok=True,parents=True)
    write_json(directory/"runs.json",rows)
    write_json(directory/"summary.json",summarize(rows))
    write_json(directory/"perturbations.json",changes)
    hist=Counter(r["added_points"] for r in rows if r["schedule"]==args.scope and r["method"]==args.methods[0] and
                 r["scenario"]=="manual_clean")
    write_json(directory/"protocol.json",dict(seeds=args.seeds,scenarios=args.scenarios,methods=args.methods,
        acquisition=args.scope,scope_definition="Window adds only recorded centres inside public manual windows. All visible uses the native acquisition with no guard around true or reported events. Both retain every fifth frame holdout and actual occlusion.",
        manual_clean_added_points_histogram={str(k):v for k,v in sorted(hist.items())},
        coherent_fault="Apply original middle-flight offset to reacquired points owned by that flight in the mock sensor",
        perturbations="Seeded unit jitter on all visible training centres; shared old-mask baseline weak direction linearly extended for the additional pixels"))


if __name__=="__main__":
    main()
