"""Matched development-only rally fits for partially pooled quadratic drag."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from scipy.optimize import root
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT,create_case,reference_motion
from badminton.depth4_drag import config,fit_depth4_drag
from badminton.flight import GRAVITY
from badminton.reconstruct import write_json
from scripts.depth2_weak_pixels import amplified_direction


OUT=ROOT/"results/depth4/rally-drag"


def case_for(seed,scenario):
    if scenario not in ("shared_shift","shared_and_local"):
        return create_case(seed,scenario)
    original=create_case(seed,"manual_clean" if scenario=="shared_shift" else "drag_mismatch")
    # Keep the sampled four contacts and three durations fixed; re-shoot the
    # new true dynamics with independent high-accuracy integration.
    rng=np.random.default_rng(np.random.SeedSequence(seed).spawn(5)[0])
    points=np.array([[-4.8,-.6,2.15],[4.2,.6,2.63],[-2.5,-.4,1.42],[4.2,.4,2.15]])
    points+=rng.uniform(-1.,1.,points.shape)*[.3,.35,.15]
    durations=np.array([1.2,.36,1.04])*rng.uniform(.94,1.06,3)
    np.testing.assert_allclose(points[:3],original.true_launches[:,:3],atol=1e-10)
    sign=np.random.default_rng([seed,829631]).choice([-1.,1.])
    drag=original.true_drag*np.exp(sign*config()["positive_control_log_shared_shift"])
    states=original.true_states.copy()
    launches=[]
    for j,(start,end,dt,k) in enumerate(zip(points,points[1:],durations,drag)):
        def miss(v):
            return reference_motion(np.r_[start,v],dt,k)(dt)[:3]-end
        guess=(end-start)/dt+np.array([0.,0.,.5*GRAVITY*dt])
        opt=root(miss,guess)
        if not opt.success or np.linalg.norm(opt.fun)>1e-7:
            raise RuntimeError("Positive-control shooting failed")
        launch=np.r_[start,opt.x]
        launches.append(launch)
        take=original.owner==j
        states[take]=reference_motion(launch,dt,k)(original.score_time[take]-original.true_contact_times[j]).T
    uv=original.observations.uv+original.true_camera.project(states[:,:3])-original.true_camera.project(original.true_states[:,:3])
    visible=np.all((uv>=0)&(uv<original.camera.image_size),axis=1)
    hold=np.arange(1,len(uv)+1)%5==0
    guard=np.min(abs(original.score_time[:,None]-original.true_contact_times[None,1:]),axis=1)>.026
    return replace(original,scenario=scenario,true_states=states,true_launches=np.array(launches),true_drag=drag,
                   observations=replace(original.observations,uv=uv),fit_mask=~hold&guard&visible)


def job(item):
    seed,scenario,methods,weak=item
    with threadpool_limits(limits=1):
        c=case_for(seed,scenario)
        fits,tracks,info={},{},{}
        issues={}
        for method in methods:
            audit={}
            try:
                fit=fit_depth4_drag(c.camera,c.observations,c.fit_mask,method=method,audit=audit)
                fits[method]=fit
                tracks[method]=fit.predict(c.score_time)[0]
                info[method]=audit
            except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError) as exc:
                tracks[method]=np.full((len(c.score_time),3),np.nan)
                issues[method]=str(exc)
        common=np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in tracks.values()])
        rays=c.true_states[:,:3]-c.true_camera.center
        rays/=np.linalg.norm(rays,axis=1)[:,None]
        rows=[]
        for method,xyz in tracks.items():
            diff=xyz-c.true_states[:,:3]
            short=common&(c.owner==1)
            along=np.sum(diff[short]*rays[short],axis=1)
            rec=dict(seed=seed,scenario=scenario,method=method,planned=len(xyz),available=int(np.isfinite(xyz).all(axis=1).sum()),
                     common=int(common.sum()),xyz_sse=float(np.sum(diff[common]**2)),short=int(short.sum()),short_los_sse=float(along@along),
                     segment_count=[int(np.sum(common&(c.owner==j))) for j in range(3)],
                     segment_sse=[float(np.sum(diff[common&(c.owner==j)]**2)) for j in range(3)],
                     truth_drag_per_m=c.true_drag.tolist())
            if method in fits:
                f=fits[method]
                rec.update(estimated_drag_per_m=f.k.tolist(),clock_errors_ms=(1000*(f.contact_times_s[1:]-c.true_contact_times[1:])).tolist(),
                           launch_speed_error_m_s=(np.linalg.norm(f.launches[:,3:],axis=1)-np.linalg.norm(c.true_launches[:,3:],axis=1)).tolist(),
                           log_drag_error=np.log(f.k/c.true_drag).tolist(),status=f.segment_status,**info[method])
            else:
                rec["failure"]=issues[method]
            rows.append(rec)
        changes=[]
        if weak:
            direction,_=amplified_direction(c,fits["baseline"])
            for sign in (-1,1):
                shifted=replace(c.observations,uv=c.observations.uv+3*sign*direction)
                d={}
                for method in methods:
                    try:
                        pert=fit_depth4_drag(c.camera,shifted,c.fit_mask,method=method)
                        d[method]=pert.predict(c.score_time)[0]-tracks[method]
                    except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError):
                        d[method]=np.full_like(tracks[method],np.nan)
                valid=np.logical_and.reduce([np.isfinite(v).all(axis=1) for v in d.values()])
                for method,delta in d.items():
                    changes.append(dict(seed=seed,scenario=scenario,method=method,sign=sign,common=int(valid.sum()),
                        available=int(np.isfinite(delta).all(axis=1).sum()),planned=len(delta),
                        path_change_m=float(np.linalg.norm(delta[valid])/np.sqrt(valid.sum())) if valid.any() else None))
        print(seed,scenario,flush=True)
        return rows,changes


def summarize(rows):
    summary=[]
    official=("manual_clean","drag_mismatch","combined")
    for scenario in [*dict.fromkeys(r["scenario"] for r in rows),"three_original_pressures"]:
        for method in dict.fromkeys(r["method"] for r in rows):
            group=[r for r in rows if r["method"]==method and (r["scenario"]==scenario or
                   scenario=="three_original_pressures" and r["scenario"] in official)]
            n=sum(r["common"] for r in group)
            ns=sum(r["short"] for r in group)
            estimates=[r for r in group if "estimated_drag_per_m" in r]
            if not group:
                continue
            out=dict(scenario=scenario,method=method,cases=len(group),common=n,planned=sum(r["planned"] for r in group),
                available=sum(r["available"] for r in group),failed=sum("failure" in r for r in group),
                no_issued_cases=sum(r["available"]==0 for r in group),
                partial_cases=sum(0<r["available"]<r["planned"] for r in group),
                xyz_rmse_m=float(np.sqrt(sum(r["xyz_sse"] for r in group)/n)) if n else None,
                short_los_rmse_m=float(np.sqrt(sum(r["short_los_sse"] for r in group)/ns)) if ns else None,
                p90_rally_rmse_m=float(np.quantile([np.sqrt(r["xyz_sse"]/r["common"]) for r in group if r["common"]],.9)) if n else None)
            if estimates:
                for key,name in (("log_drag_error","log_drag_rmse"),("clock_errors_ms","clock_rmse_ms"),
                                 ("launch_speed_error_m_s","launch_speed_rmse_m_s")):
                    out[name]=float(np.sqrt(np.mean(np.array([r[key] for r in estimates])**2)))
                if "effective_drag_dimensions" in estimates[0]:
                    out["mean_effective_drag_dimensions"]=float(np.mean([r["effective_drag_dimensions"] for r in estimates]))
            summary.append(out)
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,nargs="+",default=list(range(87001,87025)))
    parser.add_argument("--scenarios",choices=config()["scenarios"],nargs="+",default=config()["scenarios"])
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--output",default="development")
    args=parser.parse_args()
    if any(not 87001<=s<=87024 for s in args.seeds):
        raise ValueError("This study may only open the original development partition")
    methods=config()["methods"]
    jobs=[(s,sc,methods,s in (87001,87012,87018) and sc in ("manual_clean","drag_mismatch","combined"))
          for s in args.seeds for sc in args.scenarios]
    rows,weak=[],[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for records,changed in pool.map(job,jobs):
            rows.extend(records)
            weak.extend(changed)
    out=OUT/args.output
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"runs.json",rows)
    write_json(out/"weak-pixels.json",weak)
    write_json(out/"summary.json",summarize(rows))
    write_json(out/"protocol.json",dict(seeds=args.seeds,scenarios=args.scenarios,methods=methods,prior=config()))


if __name__=="__main__":
    main()
