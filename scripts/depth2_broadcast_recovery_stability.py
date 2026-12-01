"""Finite cold-refit challenges on the recovered grey court and independent BFMD net finish."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.depth2_broadcast_features import OUT,read_json,write_json
from scripts.depth2_broadcast_multistart import compare
from scripts.depth2_broadcast_recovery import solve
from scripts.depth2_broadcast_stability import stroke_mask


def compact(fit):
    return dict(xyz=fit["position_m"],contacts=np.array(fit["launches"])[:,:3].tolist(),status=fit["segment_status"])


def challenge(job):
    tag,region,axis,delta=job
    folder=OUT/"recovery"
    data=read_json(folder/"inputs"/(tag+".json"))
    original=read_json(folder/"fits"/(tag+"-original-body.json"))
    t=np.array(data["times_s"])
    tau=np.array([h["time_s"] for h in data["variants"]["original"]["contacts"]])
    uv=np.array(data["uv"],float)
    fitmask=np.array(data["fit_mask"],bool)&np.isfinite(uv).all(1)
    _,short=stroke_mask(t,tau,fitmask,uv,False)
    mask=fitmask&short if region=="short_flight" else fitmask
    shift=np.zeros(2)
    shift[axis]=delta
    new=solve(data,"original","body",perturb=(mask,shift))
    active=(t>=tau[0]-1e-7)&(t<=data["terminal"]["time_s"]+1e-7)
    metrics=compare(compact(new),compact(original),np.array(data["camera"]["center_world_m"]),active)
    return dict(tag=tag,region=region,axis="uv"[axis],delta_px=delta,
                changed_training_centres=int(mask[new["training_frame_ids"]].sum()),
                ok_shots=new["segment_status"].count("ok"),**metrics)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=4)
    args=cli.parse_args()
    jobs=[(tag,r,a,n) for tag in ("yonex","petronas") for r in ("global","short_flight") for a in (0,1)
          for n in (-3,-2,-1,1,2,3)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(challenge,jobs))
    write_json(OUT/"recovery"/"finite-challenges.json",
               dict(geometry="Fixed camera, archived alternating-player association, original body and hit/terminal data",rows=rows))
