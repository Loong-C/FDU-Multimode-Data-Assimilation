"""Develop on Fuzhou, seal selection, then confirm on historically used and external matches."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth_broadcast import WristReach
from badminton.depth2_broadcast_pose import BodyContact
from badminton.rally import fit_rally
from badminton.reconstruct_rally import finite_values,from_bundle
from scripts.depth2_broadcast_features import CFG,EXTERNAL,OLD,OUT,ROOT,archive_hash,prepare,read_json,source,write_json
from scripts.depth_broadcast_score import reference_pixels,project
from scripts.stage7a_real_net import crossing,summary

LOCKED=["configs/depth2/broadcast.json","scripts/depth2_broadcast.py","scripts/depth2_broadcast_features.py",
        "badminton/depth2_broadcast_pose.py","badminton/rally.py","badminton/depth_broadcast.py",
        "scripts/depth_broadcast_features.py","scripts/depth_broadcast_score.py"]


def digests():
    return {p:archive_hash(ROOT/p) for p in LOCKED}


def historical_reach(camera,rows):
    return WristReach(camera,[dict(r,wrists=[w for w in r["wrists"] if abs(w["frame"]-r["frame"]) in (0,2)])
                              for r in rows],OLD)


def fit_job(job):
    tag,mode=job
    auto,path,_,_=source(tag)
    feat=read_json(OUT/"features"/(tag+".json"))
    assert archive_hash(path)==feat["archive_sha256"]
    t=auto["times_s"]
    rows=feat["rows"]
    out=dict(times_s=t,mode=mode,camera=auto["camera"],video_sha256=feat["video_sha256"],contacts=feat["contacts"],
             reviewed_terminal=feat["terminal"],feet_xy_m=[r["foot_xy"] or [None,None] for r in rows])
    if not auto["camera"]:
        out.update(launches=[],k_m_inv=[],contact_times_s=[],segment_status=["camera_rejected"]*len(rows),
                   frame_status=["camera_rejected"]*len(t),position_m=[[None,None,None]]*len(t),
                   contact_ray_sd_m=[],net=[dict(status="unavailable") for _ in rows[:-1]],
                   nfev=0,training_frames=[],widths=[{} for _ in rows],source_clock_supported=False,
                   terminal_time_s=None,terminal_kind="unknown",message="camera_rejected")
    else:
        bundle=dict(camera=auto["camera"],times_s=t,uv=auto["uv"],fit_mask=auto["fit_mask"],
                    contacts=feat["contacts"],source="automatic RGB centres; supplied time windows",
                    feet_xy_m=out["feet_xy_m"],terminal=feat["terminal"])
        cam,obs,mask=from_bundle(bundle)
        reach=None
        widths=[{} for _ in rows]
        if mode=="wrist_v1":
            reach=historical_reach(cam,rows)
            for label in ("refined_uv","ball_proxy_uv"):
                records=reach.ray_widths(cam,[dict(r,ball_proxy_uv=r[label]) for r in rows])
                for rec,new in zip(widths,records):
                    if new:
                        rec[label]=dict(foot_m=new["foot_m"],person_m=new["foot_and_wrist_m"])
        elif mode!="feet":
            reach=BodyContact(cam,rows,mode,CFG)
            widths=reach.widths(cam,rows)
        with threadpool_limits(limits=1):
            fit=fit_rally(cam,obs,mask,fixed_k=CFG["fit"]["fixed_drag"],max_nfev=CFG["fit"]["max_nfev"],
                          contact_evidence=reach)
            xyz,status=fit.predict(obs.times_s)
            net=[crossing(fit.launches[j],fit.k[j],dt) if fit.segment_status[j]=="ok" else dict(status="unavailable")
                 for j,dt in enumerate(np.diff(fit.contact_times_s))]
        out.update(launches=finite_values(fit.launches),k_m_inv=fit.k.tolist(),contact_times_s=fit.contact_times_s.tolist(),
                   segment_status=fit.segment_status,frame_status=status.tolist(),position_m=finite_values(xyz),
                   contact_ray_sd_m=finite_values(fit.contact_ray_sd_m),net=net,nfev=int(fit.nfev),
                   training_frames=np.flatnonzero(fit.fit_mask).tolist(),widths=widths,source_clock_supported=True,
                   terminal_kind=fit.terminal_kind,terminal_time_s=fit.terminal_time_s,message=fit.optimizer_message)
    dst=OUT/"fits"/f"{tag}-{mode}.json"
    dst.write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n",encoding="utf-8")
    print(tag,mode,out["segment_status"].count("ok"),"/",len(rows),flush=True)


def inputs_for_score(tag,feat):
    if tag in EXTERNAL:
        from scripts.stage75_real_score import reference
        n=len(source(tag)[0]["times_s"])
        r=reference(tag,n)
        uv=r["uv"]
        if tag in CFG["external_publisher_manual"]:
            from scripts.stage7c_study import manual_centres
            sparse=manual_centres(tag,n)[0]
        else:
            sparse=np.full_like(uv,np.nan)
    else:
        uv=reference_pixels(tag)
        sparse=np.full_like(uv,np.nan)
    return uv,sparse


def score(tag,modes):
    feat=read_json(OUT/"features"/(tag+".json"))
    uv,sparse=inputs_for_score(tag,feat)
    fits={m:read_json(OUT/"fits"/f"{tag}-{m}.json") for m in modes}
    clock=np.array(fits["feet"]["times_s"])
    active=(clock>=feat["contacts"][0]["time_s"]-1e-7)&(clock<=feat["terminal"]["time_s"]+1e-7)
    panel=active & np.isfinite(uv).all(1) & (np.arange(len(clock))%4==2)
    s_panel=active & np.isfinite(sparse).all(axis=1)
    error={}
    for m,f in fits.items():
        pred=project(f) if f["camera"] else np.full_like(uv,np.nan)
        error[m]=((pred-uv)**2).sum(axis=1)
    common=panel & np.logical_and.reduce([np.isfinite(e) for e in error.values()])
    base=np.asarray(fits["feet"]["position_m"],float)
    rows={}
    for m,f in fits.items():
        sse=error[m]
        ok=panel & np.isfinite(sse)
        xyz=np.asarray(f["position_m"],float)
        pd=project(f) if f["camera"] else np.full_like(uv,np.nan)
        s_ok=s_panel & np.isfinite(pd).all(axis=1)
        match=ok & np.isfinite(base).all(axis=1)
        ray=base[match]-np.array(f["camera"]["center_world_m"] if f["camera"] else [0,0,0])
        ray/=np.linalg.norm(ray,axis=1,keepdims=True)
        delta=xyz[match]-base[match]
        along=(delta*ray).sum(axis=1)
        sd=[s for s,stat in zip(f["contact_ray_sd_m"],f["segment_status"]) if s is not None and stat=="ok"]
        net=summary(f["net"])
        rows[m]=dict(panel_n=int(panel.sum()),predicted=int(ok.sum()),panel_sse=float(sse[ok].sum()),
                     common_n=int(common.sum()),common_sse=float(sse[common].sum()),sparse_n=int(s_panel.sum()),
                     sparse_predicted=int(s_ok.sum()),sparse_sse=float(np.sum((pd[s_ok]-sparse[s_ok])**2)),
                     segments=dict(Counter(f["segment_status"])),net=net,ray_sd=sd,
                     displacement_n=int(match.sum()),radial_sse=float(along@along),transverse_sse=float(np.sum((delta-along[:,None]*ray)**2)),
                     active_frames=int(active.sum()),predicted_active_frames=int((np.isfinite(xyz).all(axis=1)&active).sum()),
                     clearance_within_5cm=sum(abs(row.get("clearance_m",np.inf))<=.05 for row in f["net"]),
                     widths=f["widths"])
    return rows


def pool(cases):
    answer={}
    for m in next(iter(cases.values())):
        r=[c[m] for c in cases.values()]
        out={k:sum(a[k] for a in r) for k in ("panel_n","predicted","panel_sse","common_n","common_sse",
                "sparse_n","sparse_predicted","sparse_sse","displacement_n","radial_sse","transverse_sse",
                "active_frames","predicted_active_frames","clearance_within_5cm")}
        for key,numerator,denominator in (("rmse_px","panel_sse","predicted"),("common_rmse_px","common_sse","common_n"),
                ("sparse_rmse_px","sparse_sse","sparse_predicted"),("radial_delta_m","radial_sse","displacement_n"),
                ("transverse_delta_m","transverse_sse","displacement_n")):
            out[key]=(out[numerator]/out[denominator])**.5 if out[denominator] else None
        out["segments"]=dict(sum((Counter(a["segments"]) for a in r),Counter()))
        out["net"]=dict(sum((Counter(a["net"]["counts"]) for a in r),Counter()))
        sd=[s for a in r for s in a["ray_sd"]]
        out["ray_sd_median_m"]=float(np.median(sd)) if sd else None
        for key in ("ball_proxy_uv","refined_uv"):
            sets=[w[key] for a in r for w in a["widths"] if key in w]
            out[key]=dict(n=len(sets),empty=sum(w["person_m"]==0 for w in sets),
                          median_foot_m=float(np.median([w["foot_m"] for w in sets])) if sets else None,
                          median_person_m=float(np.median([w["person_m"] for w in sets])) if sets else None)
        answer[m]=out
    return answer


def run(tags,modes,workers,reextract):
    # The compact archived RGB features suffice to reproduce every fit.
    missing=[tag for tag in tags if not (OUT/"features"/(tag+".json")).exists()]
    if reextract or missing:
        prepare(tags if reextract else missing)
    (OUT/"fits").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        list(executor.map(fit_job,[(t,m) for t in tags for m in modes]))
    cases={tag:score(tag,modes) for tag in tags}
    return dict(cases=cases,pooled=pool(cases))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step",choices=["develop","confirm"])
    cli.add_argument("--workers",type=int,default=3)
    cli.add_argument("--reextract",action="store_true")
    args=cli.parse_args()
    sealpath=OUT/"selection.json"
    if args.step=="develop":
        methods=CFG["development_methods"]
        r=run(CFG["development"],methods,args.workers,args.reextract)
        write_json(OUT/"development.json",r)
        metrics=r["pooled"]
        base=metrics["feet"]
        eligible=[m for m in methods[2:] if metrics[m]["predicted"]>=base["predicted"]
                  and metrics[m]["rmse_px"]<=1.05*base["rmse_px"]]
        best=min(eligible,key=lambda m:(-metrics[m]["net"].get("above_net",0),metrics[m]["refined_uv"]["empty"],
                    metrics[m]["ray_sd_median_m"],methods.index(m))) if eligible else "feet"
        write_json(sealpath,dict(chosen=best,eligible=eligible,sha256=digests(),development_sha256=archive_hash(OUT/"development.json")))
        print("Selected",best)
    else:
        seal=read_json(sealpath)
        assert seal["sha256"]==digests() and seal["development_sha256"]==archive_hash(OUT/"development.json")
        methods=list(dict.fromkeys(["feet","wrist_v1",seal["chosen"]]))
        groups=("confirmation","external_reviewed","external_publisher_manual")
        reports={g:run(CFG[g],methods,args.workers,args.reextract) for g in groups}
        write_json(OUT/"confirmation.json",dict(selection_sha256=archive_hash(sealpath),groups=reports))


if __name__=="__main__":
    main()
