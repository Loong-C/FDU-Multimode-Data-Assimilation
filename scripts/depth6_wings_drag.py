"""Test the existing NYCU-derived shrinkage in the new long-wing observation regime."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth4_drag import fit_depth4_drag
from badminton.depth6_wings import wing_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read
from scripts.depth6_wings import CFG,OUT,measurement


def run(job):
    seed,view,scenario=job
    rows=[]
    with threadpool_limits(limits=1):
        for scale in read(CFG)["wing_scales"]:
            c,_,_=wing_case(seed,scenario,scale,view)
            estimates={}
            for m in ("fixed","hierarchical_dates"):
                audit={}
                fit=fit_depth4_drag(c.camera,c.observations,c.fit_mask,method=m,audit=audit)
                estimates[m]=(fit,fit.predict(c.score_time)[0]-c.true_states[:,:3],audit)
            common=np.logical_and.reduce([np.isfinite(d).all(axis=1) for _,d,_ in estimates.values()])
            mid=c.owner==1
            ray=c.true_states[:,:3]-c.true_camera.center
            ray/=np.linalg.norm(ray,axis=1)[:,None]
            for m,(fit,d,audit) in estimates.items():
                rows.append(dict(seed=seed,view=view,scenario=scenario,scale=scale,method=m,all=measurement(d,ray,np.ones(len(mid),bool)),
                    short=measurement(d,ray,mid),common_all=measurement(d,ray,common),common_short=measurement(d,ray,common&mid),
                    estimated_drag_per_m=fit.k.tolist(),true_drag_per_m=c.true_drag.tolist(),drag_identification=audit))
    print(seed,view,scenario,flush=True)
    return rows


def main():
    cfg=read(CFG)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[r for block in pool.map(run,[(s,v,sc) for s in cfg["development_seeds"] for v in cfg["views"] for sc in cfg["scenarios"]]) for r in block]
    OUT.mkdir(exist_ok=True,parents=True)
    write_json(OUT/"historical-shrinkage.json",rows)


if __name__=="__main__":
    main()
