"""Score candidates on fresh development case variants, keeping all physical video times."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import SCENARIOS, create_case
from badminton.depth2_rally import fit_depth2_rally
from badminton.posterior import flight_states
from badminton.reconstruct import write_json,write_rows
from scripts.depth2_rally_dev import CONFIG,OUT,summarize
from scripts.depth_rally import error_pair


def evaluate(case,fit):
    times=case.score_time
    xyz,_=fit.predict(times)
    velocities=np.full_like(xyz,np.nan)
    for j,(tau,state,k) in enumerate(zip(fit.contact_times_s,fit.launches,fit.k)):
        selected=(times>=tau)&np.isfinite(xyz).all(axis=1)
        if j+1<len(fit.contact_times_s):
            selected &= times<fit.contact_times_s[j+1]
        if selected.any():
            velocities[selected]=flight_states(state,times[selected]-tau,k)[:,3:]
    error=xyz-case.true_states[:,:3]
    ray=case.true_states[:,:3]-case.true_camera.center
    ray/=np.linalg.norm(ray,axis=1)[:,None]
    mid=case.owner==1
    all_t=np.ones(len(times),bool)
    seams=np.array([np.linalg.norm(flight_states(state,[duration],k)[0,:3]-target[:3])
                    for state,duration,k,target in zip(fit.launches,np.diff(fit.contact_times_s),fit.k,fit.launches[1:])])
    return dict(xyz=error_pair(error,all_t),short_xyz=error_pair(error,mid),long_xyz=error_pair(error,~mid),
                short_ray=error_pair(np.sum(error*ray,axis=1)[:,None],mid),
                short_speed=error_pair((np.linalg.norm(velocities,axis=1)-
                                       np.linalg.norm(case.true_states[:,3:],axis=1))[:,None],mid),
                clock_s=error_pair((fit.contact_times_s[1:]-case.true_contact_times[1:])[:,None],np.ones(2,bool)),
                seam=error_pair(seams[:,None],np.ones(2,bool)))


def worker(job):
    seed,scenario,methods=job
    rows=[]
    with threadpool_limits(1):
        case=create_case(seed,scenario)
        for name in methods:
            fit=fit_depth2_rally(case.camera,case.observations,case.fit_mask,method=name)
            scores=evaluate(case,fit)
            rows.append(dict(seed=seed,quality="stress",fault=scenario,method=name,
                             ok=[s in ("ok","supported_by_neighbours") for s in fit.segment_status],scores=scores))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--n",type=int,choices=range(1,25),default=24)
    parser.add_argument("--methods",nargs="+",choices=CONFIG["methods"],default=CONFIG["methods"])
    parser.add_argument("--scenarios",nargs="+",choices=SCENARIOS,default=SCENARIOS)
    args=parser.parse_args()
    first,_=CONFIG["development_seeds"]
    jobs=[(seed,s,args.methods) for s in args.scenarios for seed in range(first,first+args.n)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for batch in pool.map(worker,jobs) for r in batch]
    OUT.mkdir(exist_ok=True,parents=True)
    path=OUT/"stress-runs.json"
    if path.exists():
        keys={(r["seed"],r["fault"],r["method"]) for r in rows}
        old=json.loads(path.read_text())
        rows=[r for r in old if (r["seed"],r["fault"],r["method"]) not in keys]+rows
    write_json(path,rows)
    write_rows(OUT/"stress-summary.csv",summarize(rows))


if __name__=="__main__":
    main()
