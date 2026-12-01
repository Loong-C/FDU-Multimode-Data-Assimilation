"""Cold-refit bounded pixel challenges after acquiring the landing observation packet."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth4_landing import fit_landing,floor_anchor
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read
from scripts.depth4_landing import METHODS,OUT,ROOT,config,extend,inputs,score
from scripts.depth4_pixel_audit import bounded_direction


ARMS=("long_open","long_manual","long_manual_resting_pixels")


def run(job):
    arm,method,step=job
    with threadpool_limits(limits=1):
        ext=extend(87001,"manual_clean")
        obs,mask,anchor=inputs(ext,arm)
        original=len(ext.case.score_time)
        source=method if method in METHODS else "feet_posture_white"
        direction=np.array(next(r["direction"] for r in read(ROOT/"results/depth4/pixel-audit/directions.json")
            if r["seed"]==87001 and r["status"]=="ok" and r["method"]==source))
        added=np.flatnonzero(mask&(np.arange(len(mask))>=original))
        # The frozen ground fit may exclude a center after the reported event.
        # Keep it in the sensor vector and measure its possibly zero derivative.
        blocks=1+len(added)+int(anchor is not None)
        resting=anchor is not None
        zero=np.zeros((blocks,2))
        def predict(q):
            uv=obs.uv.copy()
            uv[:original]+=q[0,0]*direction
            uv[added]+=q[1:1+len(added)]
            ground=anchor
            if resting:
                # This is one common translation applied to EACH static detection,
                # even when the extractor ultimately uses only their mean.
                ground=floor_anchor(ext.case.camera,ext.rest_uv+q[-1],ext.rest_cov,config()["resting_endpoint_model_sd_m"])
            result=fit_landing(ext.case.camera,replace(obs,uv=uv),mask,method,ground)
            return result.predict(ext.times)[0]
        nominal=predict(zero)
        use=np.isfinite(nominal[:original]).all(axis=1)
        if not use.all():
            return dict(arm=arm,method=method,status="incomplete_nominal",available=int(use.sum()))
        basis=np.zeros((int(use.sum())*3,blocks*2))
        for column in range(blocks*2):
            if column==1:
                continue
            move=zero.copy()
            move.ravel()[column]=step
            hi,lo=predict(move)[:original][use],predict(-move)[:original][use]
            if not np.isfinite([hi,lo]).all():
                return dict(arm=arm,method=method,status="incomplete_difference",column=column)
            basis[:,column]=((hi-lo)/(2*step)).ravel()/np.sqrt(use.sum())
        winner,diagnostics=bounded_direction(basis,blocks)
        # Transform physical scalar, per-pixel 2-vectors, mean-packet 2-vector
        # back to every original/added/resting sensor for direct bound checking.
        prefix=winner[0,0]*direction
        tail=winner[1:1+len(added)]
        static=np.broadcast_to(winner[-1],(len(ext.rest_uv),2)) if resting else np.empty((0,2))
        max_px=float(np.max(np.linalg.norm(np.vstack([prefix,tail,static]),axis=1)))
        if max_px>1+1e-12:
            raise ValueError("Pixel ball exceeded")
        check=(predict(.5*step*winner)[:original]-predict(-.5*step*winner)[:original]).ravel()/(step*np.sqrt(original))
        linear=basis@winner.ravel()
        finite=[]
        for sign in (-1,1):
            p=predict(sign*3*winner)
            delta=p-nominal
            for window,take in (("original",np.arange(len(p))<original),("added",np.arange(len(p))>=original)):
                available=take&np.isfinite(delta).all(axis=1)
                stats=score(delta,take)
                finite.append(dict(sign=sign,window=window,**stats,
                    path_rms_m=float(np.sqrt(stats["sse"]/stats["available"])) if available.any() else None,
                    max_point_m=float(np.max(np.linalg.norm(delta[available],axis=1))) if available.any() else None,
                    nominal_truth=score(nominal-ext.truth[:,:3],available),
                    perturbed_truth=score(p-ext.truth[:,:3],available)))
        print(arm,method,flush=True)
        return dict(seed=87001,scenario="manual_clean",status="ok",arm=arm,method=method,
            original_direction_source=source,source_sha256=hashlib.sha256(direction.astype("<f8").tobytes()).hexdigest(),
            central_difference_px=step,original_times=len(use),prefix_scale=winner[0,0],added_indices=added.tolist(),
            added_delta_per_px=tail.tolist(),resting_frame_ids=ext.rest_ids.tolist() if resting else [],
            per_resting_raw_center_delta_per_px=static.tolist(),maximum_pixel_change_at_3px=3*max_px,
            restricted_local_directional_derivative_disagreement=float(np.linalg.norm(linear-check)/max(1e-12,np.linalg.norm(linear))),
            **diagnostics,finite=finite)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    parser.add_argument("--methods",nargs="+",choices=(*METHODS,"gp07","gp15"),default=METHODS)
    parser.add_argument("--out-name",default="tail-subspace-challenge.json")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--step",type=float,default=.10)
    args=parser.parse_args()
    jobs=[(a,m,args.step) for a in args.arms for m in args.methods]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records=list(pool.map(run,jobs))
    out=OUT/"development"
    out.mkdir(exist_ok=True,parents=True)
    write_json(out/args.out_name,dict(records=records,protocol=
        "For 87001 only. Optimize original-window change with the old method-specific direction as one scalar, "
        "each acquired training center as a 2D block, and each static packet's common translation as a 2D block. "
        "The static block is applied to every raw detection before averaging. The linear upper bound applies "
        "only in this restricted subspace. Nonlinear finite results are examples, without a worst-case guarantee."))


if __name__=="__main__":
    main()
