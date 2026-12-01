"""Cold end-to-end refits following pixel shifts, including RGB ROI remeasurement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_broadcast_pose import BodyContact
from badminton.rally import _initial_states,fit_rally
from badminton.reconstruct_rally import finite_values,from_bundle
from scripts.depth2_broadcast_features import CFG,OUT,read_json,source,write_json
from scripts.depth2_broadcast_multistart import compare
from scripts.depth2_broadcast_rgb import DEST,SPEC,extract,hashes
from scripts.depth2_broadcast_stability import stroke_mask
from scripts.stage7a_real_net import crossing


def run(job,archive_prefix=None):
    tag,region,axis,amplitude,weight,multistart=job
    auto=source(tag)[0]
    feat=read_json(OUT/"features"/(tag+".json"))
    t=np.array(auto["times_s"])
    tau=np.array([h["time_s"] for h in feat["contacts"]])
    mask=np.array(auto["fit_mask"],bool)&np.array(auto["view_mask"],bool)
    shift=np.zeros(2,dtype=int)
    shift[axis]=amplitude
    with np.load(DEST/(tag+".npz")) as stored:
        raw=stored["uv"]
        delta=stored["delta"]
        variant=np.flatnonzero((stored["offsets"]==shift).all(axis=1)).item()
        nominal=raw+weight*delta[0]
        changed=raw+shift+weight*delta[variant]
    _,short=stroke_mask(t,tau,mask,raw,feat["left_censored"])
    use=mask&np.isfinite(raw).all(1)
    if region=="short_flight":
        use &= short
    uv=nominal.copy()
    uv[use]=changed[use]
    feet=[r["foot_xy"] or [None,None] for r in feat["rows"]]
    bundle=dict(camera=auto["camera"],times_s=t,uv=uv,fit_mask=mask,contacts=feat["contacts"],terminal=feat["terminal"],
                feet_xy_m=feet,source="single RGB-refined automatic centre in native pixels")
    cam,obs,used=from_bundle(bundle)
    pose=BodyContact(cam,feat["rows"],"forearm_tip",CFG)
    branch="independent_shots"
    with threadpool_limits(limits=1):
        f=fit_rally(cam,obs,used,fixed_k=CFG["fit"]["fixed_drag"],max_nfev=CFG["fit"]["max_nfev"],contact_evidence=pose)
        members={branch:f}
        costs={"independent_shots":float(f.cost)}
        if multistart:
            states=_initial_states(cam,obs,np.zeros_like(used),feat["terminal"]["time_s"],CFG["fit"]["fixed_drag"])
            seed=SimpleNamespace(launches=states,contact_times_s=tau,k=np.full(len(tau),CFG["fit"]["fixed_drag"]))
            alternate=fit_rally(cam,obs,used,fixed_k=CFG["fit"]["fixed_drag"],max_nfev=CFG["fit"]["max_nfev"],
                                warm_start=seed,contact_evidence=pose)
            costs["feet_only_seed"]=float(alternate.cost)
            members["feet_only_seed"]=alternate
            if (alternate.segment_status.count("ok"),-alternate.cost)>(f.segment_status.count("ok"),-f.cost):
                f=alternate
                branch="feet_only_seed"
        xyz,status=f.predict(t)
    dx=np.linalg.norm(uv[use]-nominal[use],axis=1)
    directory=DEST/"multistart" if multistart else DEST
    dst=directory/"fits"/(tag+".json")
    def snapshot(model,branch_id):
        position,frame_status=model.predict(t)
        net=[crossing(model.launches[j],model.k[j],dt) if model.segment_status[j]=="ok" else dict(status="unavailable")
             for j,dt in enumerate(np.diff(model.contact_times_s))]
        return dict(camera=auto["camera"],times_s=t.tolist(),position_m=finite_values(position),frame_status=frame_status.tolist(),
                    launch_source="automatic native RGB only",launches=finite_values(model.launches),k_m_inv=model.k.tolist(),
                    segment_status=model.segment_status,contact_times_s=model.contact_times_s.tolist(),feet_xy_m=feet,
                    contacts=feat["contacts"],reviewed_terminal=feat["terminal"],terminal_time_s=model.terminal_time_s,
                    terminal_kind=model.terminal_kind,video_sha256=feat["video_sha256"],net=net,weight=weight,
                    selected_start=branch_id,training_cost=costs)
    if not amplitude:
        dst.parent.mkdir(exist_ok=True,parents=True)
        source_fit=snapshot(f,branch)
        dst.write_text(json.dumps(source_fit,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n",encoding="utf8")
    if archive_prefix is not None:
        if len(members)!=2:
            raise ValueError("The branch archive needs two independent optimization attempts")
        archive_prefix.parent.mkdir(parents=True,exist_ok=True)
        pair=[m.predict(t)[0] for m in members.values()]
        ranges=np.column_stack([np.linalg.norm(p-cam.center,axis=1) for p in pair])
        diameter=np.linalg.norm(pair[1]-pair[0],axis=1)
        bounds=finite_values(np.column_stack((np.min(ranges,axis=1),np.max(ranges,axis=1),diameter)))
        for name,member in members.items():
            kind="selected" if name==branch else "alternative"
            payload=snapshot(member,name)
            payload.update(competing_depth_ranges=bounds,challenge=dict(region=region,axis="uv"[axis],amplitude_px=amplitude),
                           selected_candidate=branch)
            path=archive_prefix.with_name(archive_prefix.name+"-"+kind+".json")
            path.write_text(json.dumps(payload,separators=(",",":"),ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    old=read_json(dst)
    base=dict(xyz=old["position_m"],contacts=np.array(old["launches"])[:,:3],status=old["segment_status"])
    target=dict(xyz=xyz,contacts=f.launches[:,:3],status=f.segment_status)
    active=(t>=tau[0]-1e-7)&(t<=feat["terminal"]["time_s"]+1e-7)
    references=np.array(old["position_m"],float)
    common=active&np.isfinite(references).all(1)&np.isfinite(xyz).all(1)
    tail={}
    if common.any():
        indices=np.flatnonzero(common)
        distances=np.linalg.norm(xyz[indices]-references[indices],axis=1)
        index=int(indices[np.argmax(distances)])
        old_clock=np.array(old["contact_times_s"])
        tail=dict(frame=index,time_s=float(t[index]),nominal_xyz_m=references[index].tolist(),
                  challenged_xyz_m=xyz[index].tolist(),nominal_stroke=int(np.searchsorted(old_clock,t[index],"right")),
                  challenged_stroke=int(np.searchsorted(f.contact_times_s,t[index],"right")),
                  nearest_nominal_time_gap_s=float(np.min(abs(old_clock-t[index]))),
                  common_over_0p5m=int(np.sum(distances>.5)),common_over_1m=int(np.sum(distances>1.)))
    return dict(tag=tag,axis="uv"[axis],region=region,amplitude_px=amplitude,weight=weight,branch=branch,training_cost=costs,
                actual_input_rms_px=float(np.sqrt(np.mean(dx**2))),actual_input_p90_px=float(np.quantile(dx,.9)),
                changed_train=int((use&f.fit_mask).sum()),worst_frame=tail,**compare(target,base,cam.center,active))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=3)
    cli.add_argument("--multistart",action="store_true")
    cli.add_argument("--tags",nargs="+",choices=SPEC["development"]+SPEC["transfer"])
    args=cli.parse_args()
    seal=read_json(DEST/"selection.json")
    assert seal["hashes"]==hashes()
    w=seal["weight"]
    tags=args.tags or SPEC["development"]+SPEC["transfer"]
    perturbed=args.tags or SPEC["development"]
    for tag in perturbed:
        path=DEST/(tag+".npz")
        with np.load(path) as cached:
            complete=len(cached["offsets"])==13
            nominal=cached["delta"][0]
        if not complete:
            extract(tag,shifted=True)
            with np.load(path) as expanded:
                np.testing.assert_array_equal(nominal,expanded["delta"][0])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        baseline=list(pool.map(run,[(tag,"global",0,0,w,args.multistart) for tag in tags]))
        jobs=[(tag,region,axis,amp,w,args.multistart) for tag in perturbed for region in ("global","short_flight")
              for axis in (0,1) for amp in (-3,-2,-1,1,2,3)]
        changes=list(pool.map(run,jobs))
    directory=DEST/"multistart" if args.multistart else DEST
    suffix=("-"+"-".join(tags)) if args.tags else ""
    write_json(directory/("finite-refits"+suffix+".json"),dict(baselines=baseline,changes=changes))
