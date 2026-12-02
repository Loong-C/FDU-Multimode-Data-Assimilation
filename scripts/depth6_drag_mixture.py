"""Nominal accuracy and evidence instability for a normalized fixed/random-drag mixture."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth4_drag import fit_depth4_drag
from badminton.depth6_drag_mixture import mixture_rally
from badminton.depth6_wings import wing_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read
from scripts.depth6_wings import CFG,OUT,ROOT,measurement,phase_direction,sensor_change,templates


RESULTS=ROOT/"results/depth6/wing-mixture"


def fit(c):
    try:
        fits,meta=mixture_rally(c.camera,c.observations,c.fit_mask)
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        fits={m:fit_depth4_drag(c.camera,c.observations,c.fit_mask,method=old) for m,old in
              (("fixed","fixed"),("slab","hierarchical_dates"))}
        fits["mixture"]=fits["fixed"]
        meta=dict(fallback=str(exc),slab_probability=None)
    return {m:(f,f.predict(c.score_time)[0]) for m,f in fits.items()},meta


def shapes(c,dt,view,scale):
    if view=="fuzhou":
        old,base_dt,directions=templates(87001)
        return {f"fuzhou_{m}_whole":phase_direction(c,dt,old,base_dt,d) for m,d in directions.items()}
    records=read(OUT/"full-direction/summary.json")
    return {r["method"]+"_"+v["aim"]:np.asarray(v["direction"]) for r in records if r["scale"]==scale and r["status"]=="ok"
            for v in r["records"] if v["sign"]==1}


def run(job):
    seed,sc,view=job
    rows,weights,changes=[],[],[]
    with threadpool_limits(limits=1):
        for scale in read(CFG)["wing_scales"]:
            c,dt,_=wing_case(seed,sc,scale,view)
            fits,meta=fit(c)
            identity=dict(seed=seed,scenario=sc,view=view,scale=scale)
            weights.append(dict(**identity,**meta))
            ray=c.true_states[:,:3]-c.true_camera.center
            ray/=np.linalg.norm(ray,axis=1)[:,None]
            mid=c.owner==1
            common=np.logical_and.reduce([np.isfinite(p).all(axis=1) for _,p in fits.values()])
            for m,(f,p) in fits.items():
                d=p-c.true_states[:,:3]
                rows.append(dict(**identity,method=m,all=measurement(d,ray,np.ones(len(mid),bool)),
                    short=measurement(d,ray,mid),common_all=measurement(d,ray,common),common_short=measurement(d,ray,mid&common),
                    status=f.segment_status,k=f.k.tolist(),contact_times_s=f.contact_times_s.tolist(),launches=f.launches.tolist(),
                    fallback=meta.get("fallback"),slab_probability=meta["slab_probability"]))
            if seed!=87001 or scale==1.5:
                continue
            for src,direction in shapes(c,dt,view,scale).items():
                for sign in (-1,1):
                    uv,clipped=sensor_change(c,sign*3*direction)
                    shifted=replace(c,observations=replace(c.observations,uv=uv))
                    perturbed,updated=fit(shifted)
                    valid=common&np.logical_and.reduce([np.isfinite(p).all(axis=1) for _,p in perturbed.values()])
                    for m,(_,p) in perturbed.items():
                        diff=p-fits[m][1]
                        changes.append(dict(**identity,source=src,sign=sign,method=m,
                            nominal_slab_probability=meta["slab_probability"],changed_slab_probability=updated["slab_probability"],
                            fallback=updated.get("fallback"),native_planned=len(mid),short_planned=int(mid.sum()),clipped=clipped,
                            maximum_raw_shift_px=float(np.max(np.linalg.norm(uv-c.observations.uv,axis=1))),
                            common_all=measurement(diff,ray,valid),common_short=measurement(diff,ray,mid&valid)))
        print(seed,sc,view,flush=True)
    return rows,weights,changes


def main():
    cfg=read(CFG)
    nominal,weights,weak=[],[],[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for a,b,c in pool.map(run,[(s,sc,v) for s in cfg["development_seeds"] for sc in cfg["scenarios"] for v in cfg["views"]]):
            nominal.extend(a)
            weights.extend(b)
            weak.extend(c)
    RESULTS.mkdir(exist_ok=True,parents=True)
    write_json(RESULTS/"nominal.json",nominal)
    write_json(RESULTS/"weights.json",weights)
    write_json(RESULTS/"pixel-probes.json",weak)
    write_json(RESULTS/"protocol.json",read(ROOT/"configs/depth6/drag-mixture.json"))


if __name__=="__main__":
    main()
