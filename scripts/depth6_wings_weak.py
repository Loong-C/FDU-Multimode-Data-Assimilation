"""Whole-estimator, per-visible-center finite differences for short and entire paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth6_wings import wing_case
from badminton.reconstruct import write_json
from scripts.depth4_pixel_audit import bounded_direction
from scripts.depth6_wings import OUT,measurement,safe_fit,sensor_change
from scripts.depth2_evaluate import read


def job(args):
    method,scale,reuse=args
    c,_,_=wing_case(87001,"manual_clean",scale,"stage4_oblique")
    with threadpool_limits(limits=1):
        base=c.observations
        take=np.flatnonzero(c.fit_mask)
        def predict(shift):
            uv,_=sensor_change(c,shift)
            return safe_fit(replace(c,observations=replace(base,uv=uv)),method)[1]
        zero=np.zeros_like(base.uv)
        nominal=predict(zero)
        if not np.isfinite(nominal).all():
            return dict(method=method,scale=scale,status="incomplete_nominal",available=int(np.isfinite(nominal).all(axis=1).sum()))
        M=np.empty((nominal.size,2*len(take)))
        step=.1
        half=[]
        out=OUT/"full-direction"
        suffix=f'{method}-x{scale:g}'
        stored=out/f"{suffix}.npz"
        reused=False
        if reuse and stored.is_file() and (out/f"{suffix}.json").is_file():
            edge_distance=np.min(np.minimum(base.uv[take],np.asarray(c.camera.image_size)-base.uv[take]))
            data=np.load(stored)
            if (edge_distance>step and np.array_equal(data["training"],take) and np.array_equal(data["time_s"],c.score_time)
                    and np.max(np.abs(data["nominal_positions_m"]-nominal))<1e-10):
                M=data["jacobian"]
                half=read(out/f"{suffix}.json")["halfstep_relative_errors"]
                reused=True
        for j in range(0 if reused else M.shape[1]):
            move=zero.copy()
            move[take[j//2],j%2]=step
            a,b=predict(move),predict(-move)
            if not np.isfinite([a,b]).all():
                return dict(method=method,scale=scale,status="incomplete_difference",column=j)
            M[:,j]=(a-b).ravel()/(2*step)
            if j%23==0:
                fd=(predict(move/2)-predict(-move/2)).ravel()/step
                half.append(float(np.linalg.norm(fd-M[:,j])/max(1e-12,np.linalg.norm(fd))))
        selected=[]
        # Membership in the target RMS is taken from the supplied nominal hit labels.
        # These two score clocks mark the short stroke; 3D true positions are never
        # passed to search or to finite-difference refits.
        time=c.score_time
        nominal_short=(time>=base.contacts[1].time_s)&(time<base.contacts[2].time_s)
        for aim,target in (("whole",np.ones(len(time),bool)),("reported_short",nominal_short)):
            normalized=M[np.repeat(target,3)]/np.sqrt(target.sum())
            direction,diagnostics=bounded_direction(normalized,len(take))
            selected.append((aim,direction,diagnostics))
        rows=[]
        true_mid=c.owner==1
        ray=c.true_states[:,:3]-c.true_camera.center
        ray/=np.linalg.norm(ray,axis=1)[:,None]
        for aim,d,diag in selected:
            actual=zero.copy()
            actual[take]=d
            valid=np.ones(len(time),bool)
            for sign in (-1,1):
                track=predict(sign*3*actual)
                delta=track-nominal
                updated,clipped=sensor_change(c,sign*3*actual)
                rows.append(dict(aim=aim,sign=sign,all=measurement(delta,ray,valid),short=measurement(delta,ray,true_mid),
                    nominal_truth=measurement(nominal-c.true_states[:,:3],ray,valid),
                    changed_truth=measurement(track-c.true_states[:,:3],ray,valid),
                    maximum_raw_change_px=float(np.max(np.linalg.norm(updated-base.uv,axis=1))),clipped_centers=clipped,direction=actual.tolist(),
                    local_searched_gain_m_per_px=diag["searched_local_gain_m_per_px"],
                    local_upper_m_per_px=diag["local_upper_bound_m_per_px"]))
        out.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(out/f"{suffix}.npz",jacobian=M,training=take,time_s=time,
                            nominal_positions_m=nominal,reported_short=nominal_short)
        record=dict(seed=87001,view="stage4_oblique",scenario="manual_clean",method=method,scale=scale,status="ok",
                    raw_training=len(take),planned=len(time),short_planned=int(true_mid.sum()),
                    finite_step_px=step,halfstep_relative_errors=half,records=rows)
        write_json(out/f"{suffix}.json",record)
        print(method,scale,len(take),flush=True)
        return record


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reuse-matrices",action="store_true",help="Reuse verified central differences, then cold-refit both signs again")
    args=parser.parse_args()
    (OUT/"full-direction").mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(job,[(m,a,args.reuse_matrices) for a in (2.,1.) for m in ("baseline","feet_posture_white")]))
    write_json(OUT/"full-direction/summary.json",rows)


if __name__=="__main__":
    main()
