"""Clock oracle on unchanged airborne measurements and visibility masks."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth6_wings import wing_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read
from scripts.depth6_wings import CFG,OUT,measurement,safe_fit


def run(job):
    seed,sc,v=job
    rows=[]
    with threadpool_limits(limits=1):
        for a in read(CFG)["wing_scales"]:
            c,dt,geo=wing_case(seed,sc,a,v)
            hits=[replace(event,time_s=t,earliest_s=t,latest_s=t) for event,t in zip(c.observations.contacts,c.true_contact_times)]
            exact=replace(c,observations=replace(c.observations,contacts=hits))
            methods=("baseline","feet_posture_white")
            pp={m:safe_fit(exact,m) for m in methods}
            common=np.logical_and.reduce([np.isfinite(p).all(axis=1) for _,p,_ in pp.values()])
            mid=c.owner==1
            ray=c.true_states[:,:3]-c.true_camera.center
            ray/=np.linalg.norm(ray,axis=1)[:,None]
            for m,(fit,p,exc) in pp.items():
                d=p-c.true_states[:,:3]
                uv=np.sum(d[mid]**2,axis=1)
                rr=np.sum(d[mid]*ray[mid],axis=1)**2
                rows.append(dict(seed=seed,view=v,scenario=sc,scale=a,method=m,
                    status=fit.segment_status if fit else [exc],all=measurement(d,ray,np.ones(len(mid),bool)),
                    all_pair=measurement(d,ray,common),short=measurement(d,ray,mid),
                    short_pair=measurement(d,ray,mid&common),short_xyz_and_los_squared=[
                    [float(x),float(y)] if np.isfinite(x) else None for x,y in zip(uv,rr)],
                    contact_errors_m=np.linalg.norm(fit.launches[:,:3]-c.true_launches[:,:3],axis=1).tolist() if fit else None))
    print(seed,sc,v,flush=True)
    return rows


def main():
    cfg=read(CFG)
    jobs=[(s,sc,v) for s in cfg["development_seeds"] for sc in cfg["scenarios"] for v in cfg["views"]]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[r for group in pool.map(run,jobs) for r in group]
    OUT.mkdir(exist_ok=True,parents=True)
    write_json(OUT/"exact-clock-oracle.json",rows)


if __name__=="__main__":
    main()
