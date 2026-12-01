"""Continue the same cropped rallies to first ground impact. Keep acquisition and terminal evidence separate."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass,replace
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT,create_case,reference_motion
from badminton.depth3_rally import fit_depth3_rally
from badminton.depth4_landing import fit_landing,floor_anchor
from badminton.posterior import landing_event
from badminton.rally import TerminalEvent
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read


OUT=ROOT/"results/depth4/landing"
METHODS=("baseline","feet_posture_white")


@lru_cache(maxsize=1)
def config():
    return read(ROOT/"configs/depth4/landing.json")


@dataclass
class Extended:
    case: object
    times: np.ndarray
    truth: np.ndarray
    uv: np.ndarray
    cov: np.ndarray
    mask: np.ndarray
    impact_time: float
    impact_xy: np.ndarray
    manual_time: float
    rest_uv: np.ndarray
    rest_cov: np.ndarray
    rest_ids: np.ndarray
    settling_distance_m: float


def extend(seed,scenario):
    c=create_case(seed,scenario)
    cfg=config()
    fps=cfg["fps"]
    start=c.true_contact_times[-1]
    solution=reference_motion(c.true_launches[-1],4.,c.true_drag[-1])
    old_end=c.score_time[-1]-start
    duration=brentq(lambda t:solution(t)[2],old_end,4.,xtol=1e-12)
    impact=start+duration
    endpoint=solution(duration)
    old_n=len(c.score_time)
    new_ids=np.arange(old_n+1,int(np.floor(impact*fps))+1)
    new_t=new_ids/fps
    new_states=solution(new_t-start).T
    # Retain the exact original pixel array. A component of the last issued
    # pixel's error persists through both continuation and static extraction.
    idx=np.flatnonzero(c.fit_mask)[-1]
    previous_error=c.observations.uv[idx]-c.true_camera.project(c.true_states[idx,:3])
    sd=np.sqrt(c.observations.covariance_px2[idx,0,0])
    frozen_noise=cfg["continuation_common_noise_fraction"]
    rng=np.random.default_rng([seed,611731])
    innovations=rng.normal(0,sd*np.sqrt(1-frozen_noise**2),(len(new_t),2))
    new_uv=c.true_camera.project(new_states[:,:3])+frozen_noise*previous_error+innovations
    added_mask=(new_ids%5!=0)&np.all((new_uv>=0)&(new_uv<c.camera.image_size),axis=1)
    manual=impact+np.random.default_rng([seed,238571]).uniform(-.025,.025)
    rest=np.random.default_rng([seed,162409])
    settle=rest.uniform(0,cfg["resting_position_displacement_max_m"])
    heading=endpoint[3:5]/np.linalg.norm(endpoint[3:5])
    resting_point=np.r_[endpoint[:2]+settle*heading,0.]
    first=int(np.ceil((impact+cfg["resting_frames_first_delay_s"])*fps))
    rest_ids=np.arange(first,first+cfg["resting_frame_count"])
    shared=frozen_noise*previous_error+rest.normal(0,cfg["resting_centroid_common_sd_px"],2)
    rest_uv=c.true_camera.project(resting_point)+shared+rest.normal(0,sd*np.sqrt(1-frozen_noise**2),(len(rest_ids),2))
    valid=(rest_ids%5!=0)&np.all((rest_uv>=0)&(rest_uv<c.camera.image_size),axis=1)
    if rest.random()<cfg["resting_packet_occlusion_probability"]:
        valid[:]=False
    rest_uv,rest_ids=rest_uv[valid],rest_ids[valid]
    var=sd**2*(frozen_noise**2+(1-frozen_noise**2)/max(len(rest_uv),1))+cfg["resting_centroid_common_sd_px"]**2
    return Extended(c,np.r_[c.score_time,new_t],np.vstack([c.true_states,new_states]),np.vstack([c.observations.uv,new_uv]),
                    np.concatenate([c.observations.covariance_px2,np.broadcast_to(sd**2*np.eye(2),(len(new_t),2,2))]),
                    np.r_[c.fit_mask,added_mask],impact,endpoint[:2],manual,rest_uv,np.eye(2)*var,rest_ids,settle)


def inputs(ext,arm,direction=None,sign=0):
    c=ext.case
    n=len(c.score_time) if arm.startswith("crop_") else len(ext.times)
    manual="manual" in arm
    exact="exact" in arm or "true_clock" in arm
    event=None
    if manual or exact:
        observed=ext.impact_time if exact else ext.manual_time
        sd=config()["exact_clock_likelihood_sd_s"] if "exact" in arm else config()["manual_half_width_s"]/np.sqrt(3)
        event=TerminalEvent("ground",observed,"simulated confirmed impact",sd)
    mask=ext.mask[:n].copy()
    if arm=="long_open_trimmed":
        mask &= ext.times[:n]<=ext.manual_time
    uv=ext.uv[:n].copy()
    rest_uv=ext.rest_uv.copy()
    if direction is not None:
        last=direction[np.flatnonzero(c.fit_mask)[-1]]
        continued=np.vstack([direction,np.broadcast_to(last,(len(ext.times)-len(direction),2))])
        uv[mask]+=sign*3*continued[:n][mask]
        rest_uv+=sign*3*last
    obs=replace(c.observations,times_s=ext.times[:n],uv=uv,covariance_px2=ext.cov[:n],terminal=event)
    anchor=floor_anchor(c.camera,rest_uv,ext.rest_cov,config()["resting_endpoint_model_sd_m"]) if "resting_pixels" in arm else None
    return obs,mask,anchor


def estimate(ext,arm,method,direction=None,sign=0):
    obs,mask,anchor=inputs(ext,arm,direction,sign)
    try:
        result=fit_landing(ext.case.camera,obs,mask,method,anchor)
        pred=result.predict(ext.times)[0]
        if result.segment_status[-1] in ("ok","supported_by_neighbours") and result.launches[-1,2]>=0:
            dt,xy=landing_event(result.launches[-1],result.k[-1])
            landing=result.contact_times_s[-1]+dt
            xy_error=float(np.linalg.norm(xy-ext.impact_xy))
        else:
            landing=xy_error=None
        return pred,dict(status=result.segment_status,landing_xy_error_m=xy_error,
                         landing_time_error_ms=None if landing is None else 1000*(landing-ext.impact_time),
                         fit_points=int(result.fit_mask.sum()),input_points=int(mask.sum()),
                         estimated_contact_times=result.contact_times_s.tolist(),used_rest_anchor=anchor is not None)
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        return np.full((len(ext.times),3),np.nan),dict(failure=str(exc),fit_points=0,input_points=int(mask.sum()),
                                                       used_rest_anchor=anchor is not None)


def score(delta,mask):
    use=mask&np.isfinite(delta).all(axis=1)
    return dict(planned=int(mask.sum()),available=int(use.sum()),sse=float(np.sum(delta[use]**2)))


def job(item):
    seed,scenario,weak=item
    with threadpool_limits(limits=1):
        ext=extend(seed,scenario)
        crop=np.arange(len(ext.times))<len(ext.case.score_time)
        short=crop.copy()
        short[:crop.sum()]=ext.case.owner==1
        ray=ext.truth[:,:3]-ext.case.true_camera.center
        ray/=np.linalg.norm(ray,axis=1)[:,None]
        arms=config()["experiments"]
        tracks,metadata={},{}
        for arm in arms:
            for method in METHODS:
                tracks[arm,method],metadata[arm,method]=estimate(ext,arm,method)
        common=np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in tracks.values()])
        rows=[]
        for key,pred in tracks.items():
            arm,method=key
            d=pred-ext.truth[:,:3]
            own=np.isfinite(pred).all(axis=1)
            take=short&common
            along=np.sum(d[take]*ray[take],axis=1)
            # Pair support from both algorithms on the SAME input, as well as
            # an all-arm clock for factorial comparisons.
            pair=np.logical_and.reduce([np.isfinite(tracks[arm,m]).all(axis=1) for m in METHODS])
            control=tracks["crop_open",method]
            vs_open=own&np.isfinite(control).all(axis=1)
            matched={}
            for name,part in (("original",crop),("extended",~crop)):
                mask=vs_open&part
                matched[name+"_against_crop"]=score(d,mask)
                matched[name+"_crop_control"]=score(control-ext.truth[:,:3],mask)
                use=own&part
                radial=np.sum(d[use]*ray[use],axis=1)
                matched[name+"_radial_sse"]=float(radial@radial)
                matched[name+"_transverse_sse"]=float(np.sum(d[use]**2)-radial@radial)
            rows.append(dict(seed=seed,scenario=scenario,arm=arm,method=method,**metadata[key],
                **matched,
                original=score(d,crop),extended=score(d,~crop),common_original=score(d,crop&common),
                common_extended=score(d,~crop&common),pair_original=score(d,crop&pair),pair_extended=score(d,~crop&pair),
                common_short_n=int(take.sum()),common_short_los_sse=float(along@along),
                below_ground_before_true_impact=int(np.sum(own&(pred[:,2]<0))),true_extra_duration_s=ext.impact_time-ext.case.score_time[-1],
                true_impact_time=ext.impact_time,reported_impact_time=ext.manual_time,
                receiver_was_censored=True,static_ids=ext.rest_ids.tolist(),static_n=len(ext.rest_uv),
                simulated_settle_displacement_m=ext.settling_distance_m))
        challenges=[]
        if weak:
            sources=[r for r in read(ROOT/"results/depth4/pixel-audit/directions.json") if r["seed"]==seed
                     and r["method"] in METHODS and r["status"]=="ok"]
            for src in sources:
                direction=np.asarray(src["direction"])
                if direction.shape!=(len(ext.case.score_time),2):
                    raise ValueError("Weak-direction source no longer matches the original native input")
                for sign in (-1,1):
                    shifted={(a,m):estimate(ext,a,m,direction,sign)[0] for a in arms for m in METHODS}
                    both=common & np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in shifted.values()])
                    for (a,m),p in shifted.items():
                        delta=p-tracks[a,m]
                        valid=np.isfinite(delta).all(axis=1)
                        challenges.append(dict(seed=seed,source=src["method"],sign=sign,arm=a,method=m,
                           source_vector_sha256=hashlib.sha256(direction.astype("<f8").tobytes()).hexdigest(),
                           original=score(delta,crop),extended=score(delta,~crop),
                           common_original=score(delta,both&crop),common_extended=score(delta,both&~crop),
                           maximum_point_m=float(np.max(np.linalg.norm(delta[valid],axis=1))) if valid.any() else None,
                           tail_input_shift_px=float(3*np.linalg.norm(direction[np.flatnonzero(ext.case.fit_mask)[-1]]))))
                    # Separately audit earlier passage conditioning on exactly the original cropped input.
                    def passage(direction,sgn):
                        obs,mask,_=inputs(ext,"crop_open",direction,sgn)
                        return fit_depth3_rally(ext.case.camera,obs,mask,method="passage_conditional",
                            confirmed_crossings=(0,1)).predict(ext.case.score_time)[0]
                    delta=passage(direction,sign)-passage(None,0)
                    challenges.append(dict(seed=seed,source=src["method"],sign=sign,arm="crop_confirmed_normal_returns",
                                           method="passage_conditional",original=score(delta,np.ones(len(delta),bool))))
        print(seed,scenario,len(ext.times)-crop.sum(),len(ext.rest_uv),flush=True)
        return rows,challenges


def summarize(rows):
    result=[]
    for scenario in [*config()["scenarios"],"pooled"]:
        for arm in config()["experiments"]:
            for method in METHODS:
                group=[r for r in rows if r["arm"]==arm and r["method"]==method and scenario in ("pooled",r["scenario"])]
                if not group:
                    continue
                d=dict(scenario=scenario,arm=arm,method=method,cases=len(group),failed=sum("failure" in r for r in group),
                       input_points=sum(r["input_points"] for r in group),fitted_points=sum(r["fit_points"] for r in group),
                       below_ground_before_true_impact=sum(r["below_ground_before_true_impact"] for r in group))
                for part in ("original","extended","common_original","common_extended","pair_original","pair_extended",
                             "original_against_crop","original_crop_control","extended_against_crop","extended_crop_control"):
                    n=sum(r[part]["available"] for r in group)
                    d[part+"_n"]=n
                    d[part+"_planned"]=sum(r[part]["planned"] for r in group)
                    d[part+"_rmse_m"]=float(np.sqrt(sum(r[part]["sse"] for r in group)/n)) if n else None
                scoreable=[r for r in group if r.get("landing_xy_error_m") is not None]
                d["landing_scoreable"]=len(scoreable)
                for label,field in (("landing_xy_rmse_m","landing_xy_error_m"),("landing_time_rmse_ms","landing_time_error_ms")):
                    d[label]=float(np.sqrt(np.mean([r[field]**2 for r in scoreable]))) if scoreable else None
                n=sum(r["common_short_n"] for r in group)
                d["short_los_rmse_m"]=float(np.sqrt(sum(r["common_short_los_sse"] for r in group)/n)) if n else None
                result.append(d)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",nargs="+",type=int,default=list(range(87001,87025)))
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--output",default="development")
    parser.add_argument("--no-weak",action="store_true")
    args=parser.parse_args()
    if any(not 87001<=s<=87024 for s in args.seeds):
        raise ValueError("Only the original development seeds are permitted")
    jobs=[(s,sc,not args.no_weak and s==87001 and sc=="manual_clean") for s in args.seeds for sc in config()["scenarios"]]
    rows,weak=[],[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for records,change in pool.map(job,jobs):
            rows.extend(records)
            weak.extend(change)
    out=OUT/args.output
    out.mkdir(exist_ok=True,parents=True)
    write_json(out/"runs.json",rows)
    write_json(out/"amplified-pixels.json",weak)
    write_json(out/"summary.json",summarize(rows))
    write_json(out/"protocol.json",dict(seeds=args.seeds,**config()))


if __name__=="__main__":
    main()
