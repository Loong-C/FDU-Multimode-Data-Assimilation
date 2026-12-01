"""Compare the original terminal likelihood, a hard window, and confirmed airborne support."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import reference_motion
from badminton.depth4_landing import fit_landing
from badminton.depth5_landing_bound import fit_boundary
from badminton.posterior import flight_states
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read,source_digest
from scripts.depth4_landing import ROOT,extend,inputs,score
from scripts.depth5_landing_diagnose import OUT


CFG=ROOT/"configs/depth5/landing-boundary.json"


def physical_check(fit,t):
    checks=[]
    for j in range(len(fit.k)-1):
        at=flight_states(fit.launches[j],[fit.contact_times_s[j+1]-fit.contact_times_s[j]],fit.k[j])[0,:3]
        checks.append(float(np.linalg.norm(at-fit.launches[j+1,:3])))
    dt=fit.terminal_time_s-fit.contact_times_s[-1]
    independent=reference_motion(fit.launches[-1],dt+.02,fit.k[-1])(dt)
    last=fit.fit_mask&(t>=fit.contact_times_s[-1])
    z=flight_states(fit.launches[-1],t[last]-fit.contact_times_s[-1],fit.k[-1])[:,2]
    return dict(max_seam_m=max(checks),independent_ground_height_m=independent[2],
                independent_impact_vz_m_s=independent[5],min_final_training_height_m=float(z.min()))


def run(job):
    seed,scenario=job
    cfg=read(CFG)
    with threadpool_limits(limits=1):
        e=extend(seed,scenario)
        obs,mask,_=inputs(e,"long_manual")
        crop=np.arange(len(e.times))<len(e.case.score_time)
        cobs,cmask,_=inputs(e,"crop_open")
        cropfit=fit_landing(e.case.camera,cobs,cmask,"feet_posture_white")
        tracks={"crop_open":cropfit.predict(e.times)}
        data={"crop_open":dict(segment_status=cropfit.segment_status)}
        for m in cfg["methods"]:
            fit,meta=fit_boundary(e.case.camera,obs,mask,m,cfg,confirmed_airborne_mask=mask)
            xyz,status=fit.predict(e.times)
            tracks[m]=(xyz,status)
            checks=physical_check(fit,e.times)
            data[m]=dict(**meta,**checks,segment_status=fit.segment_status,native_nfev=fit.nfev,
                         fit_points=int(fit.fit_mask.sum()),estimated_impact_s=fit.terminal_time_s,
                         first_launches=fit.launches[:-1].tolist(),final_launch=fit.launches[-1].tolist())
        soft=np.isfinite(tracks["soft"][0]).all(axis=1)
        common=np.logical_and.reduce([np.isfinite(p).all(axis=1) for p,_ in tracks.values()])
        cropbase=tracks["crop_open"][0]-e.truth[:,:3]
        rows=[]
        for m,(p,status) in tracks.items():
            d=p-e.truth[:,:3]
            good=np.isfinite(d).all(axis=1)
            own=good&np.isfinite(cropbase).all(axis=1)
            r=dict(seed=seed,scenario=scenario,method=m,**data[m],true_impact_s=e.impact_time,manual_impact_s=e.manual_time)
            for name,window in (("original",crop),("added",~crop)):
                r[name]=score(d,window)
                r[name+"_common"]=score(d,window&common)
                r[name+"_against_crop"]=score(d,window&own)
                r[name+"_crop_control"]=score(cropbase,window&own)
                r[name+"_newly_recovered"]=score(d,window&~soft)
                r[name+"_missing_status"]=dict(Counter(status[window&~good]))
            rows.append(r)
        print(seed,scenario,flush=True)
        return rows


def summarize(rows,group):
    out={}
    for m in ["crop_open",*read(CFG)["methods"]]:
        g=[r for r in rows if r["method"]==m and group in ("pooled",r["scenario"])]
        x=dict(rallies=len(g),changed=sum(r.get("modified",False) for r in g))
        for part in ("original","added"):
            missed=Counter()
            for r in g:
                missed.update(r[part+"_missing_status"])
            x[part+"_status"]=dict(missed)
            for suffix in ("","_common","_against_crop","_crop_control","_newly_recovered"):
                name=part+suffix
                n=sum(r[name]["available"] for r in g)
                x[name]=dict(planned=sum(r[name]["planned"] for r in g),available=n,
                    rmse_m=float(np.sqrt(sum(r[name]["sse"] for r in g)/n)) if n else None)
            stats=np.array([[sum(r[part+"_against_crop"]["sse"] for r in g if r["seed"]==s),
                             sum(r[part+"_crop_control"]["sse"] for r in g if r["seed"]==s),
                             sum(r[part+"_against_crop"]["available"] for r in g if r["seed"]==s)]
                             for s in sorted({r["seed"] for r in g})])
            draw=np.random.default_rng(804225).integers(len(stats),size=(10000,len(stats)))
            a=stats[draw].sum(axis=1)
            diff=np.sqrt(a[:,0]/a[:,2])-np.sqrt(a[:,1]/a[:,2])
            x[part+"_minus_crop_ci95_m"]=np.quantile(diff,[.025,.975]).tolist()
        if m!="crop_open":
            x["max_seam_m"]=max(r["max_seam_m"] for r in g)
            x["max_abs_independent_ground_height_m"]=max(abs(r["independent_ground_height_m"]) for r in g)
            x["min_impact_downward_speed_m_s"]=min(-r["independent_impact_vz_m_s"] for r in g)
            x["minimum_final_training_height_m"]=min(r["min_final_training_height_m"] for r in g)
            x["max_delta_vz_m_s"]=max(abs(r["delta_final_vz_m_s"]) for r in g)
            x["max_boundary_root_evaluations"]=max(r["root_evaluations"] for r in g)
        out[m]=x
    return out


def main():
    cfg=read(CFG)
    lo,hi=cfg["seeds"]
    jobs=[(s,sc) for s in range(lo,hi+1) for sc in cfg["scenarios"]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[r for block in pool.map(run,jobs) for r in block]
    old={(r["seed"],r["scenario"]):r for r in read(ROOT/"results/depth4/landing/development/runs.json")
         if r["arm"]=="long_manual" and r["method"]=="feet_posture_white"}
    for r in rows:
        if r["method"]=="soft":
            ref=old[r["seed"],r["scenario"]]
            for w,oldw in (("original","original"),("added","extended")):
                if ref[oldw]["available"]!=r[w]["available"] or abs(ref[oldw]["sse"]-r[w]["sse"])>1e-6:
                    raise AssertionError("Frozen soft-window result failed to reproduce")
    summary={s:summarize(rows,s) for s in [*cfg["scenarios"],"pooled"]}
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/"runs.json",rows)
    write_json(OUT/"summary.json",summary)
    write_json(OUT/"manifest.json",dict(**cfg,source_hashes={p:source_digest(ROOT/p) for p in (
        "configs/depth5/landing-boundary.json","badminton/depth5_landing_bound.py","scripts/depth5_landing_boundary.py",
        "scripts/depth5_landing_diagnose.py","badminton/depth4_landing.py","scripts/depth4_landing.py",
        "badminton/depth2_rally.py","badminton/rally.py")}))
    fig=Figure(figsize=(9.2,3.8),layout="constrained")
    a,b=fig.subplots(1,2)
    methods=["crop_open",*cfg["methods"]]
    labels=["Cropped","Soft ground","Hard window","Window + airborne"]
    for j,part in enumerate(("original","added")):
        vals=[summary["pooled"][m][part] for m in methods]
        axis=(a,b)[j]
        bars=axis.bar(range(4),[v["rmse_m"] for v in vals],color=["#9e674b","#557a8a","#779784","#226580"])
        axis.bar_label(bars,labels=[f'{v["available"]}/{v["planned"]}' for v in vals],fontsize=8)
        axis.set_ylim(0,max(v["rmse_m"] for v in vals)*1.25)
        axis.set_xticks(range(4),labels,rotation=15,ha="right")
        axis.set_ylabel("RMSE on available times (m)")
        axis.set_title(("Original evaluation times","Additional airborne times")[j])
    fig.savefig(OUT/"physical-coverage.png",dpi=150)


if __name__=="__main__":
    main()
