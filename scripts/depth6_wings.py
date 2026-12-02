"""Paired camera-duration experiment on locks supplied by the two neighbouring flights."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT
from badminton.depth6_wing_information import wing_information
from badminton.depth6_wings import wing_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator,read


OUT=ROOT/"results/depth6/wings"
CFG=ROOT/"configs/depth6/wings.json"


def measurement(d,ray,mask):
    valid=mask&np.isfinite(d).all(axis=1)
    dr=np.sum(d[valid]*ray[valid],axis=1)
    return dict(planned=int(mask.sum()),available=int(valid.sum()),xyz_sse=float(np.sum(d[valid]**2)),los_sse=float(dr@dr))


@lru_cache(maxsize=8)
def templates(seed):
    c,dt,_=wing_case(seed,"manual_clean",1.)
    rows=read(ROOT/"results/depth4/pixel-audit/directions.json")
    return c,dt,{v["method"]:np.array(v["direction"]) for v in rows if v["seed"]==seed and v["status"]=="ok"}


def phase_direction(c,duration,old,base_dt,d):
    shift=np.zeros_like(c.observations.uv)
    for j in range(3):
        take=c.fit_mask&(c.owner==j)
        orig=old.fit_mask&(old.owner==j)
        a=(old.score_time[orig]-old.true_contact_times[j])/base_dt[j]
        b=(c.score_time[take]-c.true_contact_times[j])/duration[j]
        vals=np.column_stack([np.interp(b,a,d[orig,axis]) for axis in (0,1)])
        shift[take]=vals/np.maximum(1.,np.linalg.norm(vals,axis=1))[:,None]
    return shift


def safe_fit(c,m):
    try:
        fit=fit_estimator(m,c)
        return fit,fit.predict(c.score_time)[0],None
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        return None,np.full((len(c.score_time),3),np.nan),str(exc)


def sensor_change(c,shift):
    """Move only actual training centers inside both their pixel disk and the native sensor."""
    uv=c.observations.uv.copy()
    use=c.fit_mask
    intended=uv[use]+shift[use]
    uv[use]=np.clip(intended,0.,np.nextafter(np.array(c.camera.image_size,dtype=float),-np.inf))
    clipped=int(np.count_nonzero(np.any(intended!=uv[use],axis=1)))
    return uv,clipped


def run(job):
    seed,scenario,view=job
    config=read(CFG)
    rows,controls=[],[]
    with threadpool_limits(limits=1):
        middle_reference=None
        for scale in config["wing_scales"]:
            c,dt,geom=wing_case(seed,scenario,scale,view)
            mid=c.owner==1
            middle_input=(c.observations.uv[mid],c.fit_mask[mid],c.true_states[mid],
                          c.score_time[mid]-c.true_contact_times[1],c.observations.feet_xy_m)
            if middle_reference is None:
                middle_reference=middle_input
            else:
                for a,b in zip(middle_input,middle_reference):
                    np.testing.assert_allclose(a,b,rtol=0.,atol=1e-8)
            ground=wing_information(c,dt)
            fits={m:safe_fit(c,m) for m in config["methods"]}
            ray=c.true_states[:,:3]-c.true_camera.center
            ray/=np.linalg.norm(ray,axis=1)[:,None]
            pair=np.isfinite(fits["baseline"][1]).all(axis=1)&np.isfinite(fits["feet_posture_white"][1]).all(axis=1)
            all_three=pair&np.isfinite(fits["feet_white"][1]).all(axis=1)
            diagnostics=dict(seed=seed,scenario=scenario,view=view,scale=scale,geometry=geom,wing_information=ground)
            for m,(f,p,exc) in fits.items():
                d=p-c.true_states[:,:3]
                info={}
                if f is not None:
                    info.update(status=f.segment_status,contact_errors_m=np.linalg.norm(f.launches[:, :3]-c.true_launches[:,:3],axis=1).tolist(),
                                contact_time_errors_ms=(1000*(f.contact_times_s-c.true_contact_times)).tolist(),
                                contact_positions_m=f.launches[:,:3].tolist(),launch_velocities_m_s=f.launches[:,3:].tolist())
                else:
                    info["failure"]=exc
                parts={}
                for label,mask in (("all",np.ones(len(mid),bool)),("first",c.owner==0),("short",mid),("last",c.owner==2)):
                    parts[label]=measurement(d,ray,mask)
                    parts[label+"_pair"]=measurement(d,ray,mask&pair)
                    parts[label+"_all_three"]=measurement(d,ray,mask&all_three)
                # Aligned middle timestamps allow direct comparison across different schedules.
                point=np.sum(d[mid]**2,axis=1)
                los=np.sum(d[mid]*ray[mid],axis=1)**2
                info["short_xyz_and_los_squared"]=[[float(u),float(v)] if np.isfinite(u) else None for u,v in zip(point,los)]
                rows.append(dict(seed=seed,scenario=scenario,view=view,scale=scale,method=m,**parts,**info))
            controls.append(diagnostics)
            if seed not in (87001,87012,87018):
                continue
            base,base_dt,sources=templates(seed)
            for source,direction in sources.items():
                change=phase_direction(c,dt,base,base_dt,direction)
                for sign in (-1,1):
                    uv,clipped=sensor_change(c,sign*3*change)
                    modified=replace(c,observations=replace(c.observations,uv=uv))
                    pp={m:safe_fit(modified,m)[1]-fits[m][1] for m in ("baseline","feet_posture_white")}
                    common=np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in pp.values()])
                    for m,d in pp.items():
                        valid=np.isfinite(d).all(axis=1)
                        rows.append(dict(seed=seed,scenario=scenario,view=view,scale=scale,method=m,source=source,sign=sign,
                            maximum_pixel_change_px=float(np.max(np.linalg.norm((uv-c.observations.uv)[c.fit_mask],axis=1))),
                            clipped_centers=clipped,
                            all=measurement(d,ray,np.ones(len(mid),bool)),short=measurement(d,ray,mid),
                            all_pair=measurement(d,ray,common),short_pair=measurement(d,ray,mid&common),
                            maximum_point_m=float(np.max(np.linalg.norm(d[valid],axis=1))) if valid.any() else None))
        print(seed,scenario,view,flush=True)
    return rows,controls


def main():
    cfg=read(CFG)
    jobs=[(s,sc,v) for s in cfg["development_seeds"] for sc in cfg["scenarios"] for v in cfg["views"]]
    nominal,weak,info=[],[],[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for records,controls in pool.map(run,jobs):
            nominal.extend(r for r in records if "sign" not in r)
            weak.extend(r for r in records if "sign" in r)
            info.extend(controls)
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/"nominal.json",nominal)
    write_json(OUT/"transferred-weak.json",weak)
    write_json(OUT/"acquisition-information.json",info)
    write_json(OUT/"protocol.json",cfg)


if __name__=="__main__":
    main()
