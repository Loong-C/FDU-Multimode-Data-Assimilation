"""Cold refits under finite, coherent 1/2/3 px changes to primary RGB centres."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import Camera
from badminton.depth2_broadcast_pose import BodyContact
from badminton.rally import fit_rally
from badminton.reconstruct_rally import from_bundle
from scripts.depth2_broadcast_features import CFG,OUT,estimate_phase,read_json,source,write_json
from scripts.depth2_broadcast import historical_reach


def stroke_mask(t,tau,fitmask,uv,censored):
    # A short flight with measured centres, chosen using only supplied clocks and training visibility.
    nominations=[]
    for j in range(int(censored),len(tau)-1):
        use=(t>=tau[j])&(t<tau[j+1])
        n=np.sum(use&fitmask&np.isfinite(uv).all(1))
        if n>=3:
            nominations.append((tau[j+1]-tau[j],j))
    if not nominations:
        return None,np.zeros_like(t,bool)
    _,j=min(nominations)
    return j,(t>=tau[j])&(t<tau[j+1])


def challenge(job):
    tag,region,axis,selected=job
    original=read_json(OUT/"fits"/f"{tag}-{selected}.json")
    feat=read_json(OUT/"features"/(tag+".json"))
    auto,_,cache,_=source(tag)
    t=np.asarray(auto["times_s"])
    nominal=np.array([h["time_s"] for h in feat["contacts"]])
    active=(t>=nominal[0]-1e-7)&(t<=feat["terminal"]["time_s"]+1e-7)
    base=np.asarray(original["position_m"],float)
    mask=np.array(auto["fit_mask"],bool)&np.array(auto["view_mask"],bool)
    uv=np.array(auto["uv"],float)
    j,local=stroke_mask(t,nominal,mask,uv,feat["left_censored"])
    use=mask & np.isfinite(uv).all(1) & (np.ones(len(t),bool) if region=="global" else local)
    rows=[]
    accepted=bool(auto["camera"])
    if accepted:
        cam=Camera.from_dict(auto["camera"])
        pose=(historical_reach(cam,feat["rows"]) if selected=="wrist_v1" else
              None if selected=="feet" else BodyContact(cam,feat["rows"],selected,CFG))
        with np.load(cache/"players.npz") as data:
            players=data["feet_px"]
        frames=[r["frame"] for r in feat["rows"]]
        phase=int(np.argmin(feat["phase_costs"]))
    for amp in (1,2,3):
        for sign in (-1,1):
            changed=uv.copy()
            changed[use,axis]+=sign*amp
            out=dict(tag=tag,model=selected,region=region,axis="uv"[axis],signed_amplitude_px=sign*amp,local_stroke=j+1 if j is not None else None,
                     active_n=int(active.sum()),base_available=int((active & np.isfinite(base).all(1)).sum()),
                     changed_training_centres=int(use.sum()))
            if accepted:
                new_phase,_,_=estimate_phase(cam,frames,changed,players,mask,feat["left_censored"])
                bundle=dict(camera=auto["camera"],times_s=t,uv=changed,fit_mask=mask,contacts=feat["contacts"],
                            terminal=feat["terminal"],feet_xy_m=original["feet_xy_m"],source="finite RGB-centre perturbation")
                _,obs,fitmask=from_bundle(bundle)
                with threadpool_limits(limits=1):
                    fit=fit_rally(cam,obs,fitmask,fixed_k=CFG["fit"]["fixed_drag"],max_nfev=CFG["fit"]["max_nfev"],contact_evidence=pose)
                    xyz,_=fit.predict(t)
                available=active & np.isfinite(xyz).all(1)
                common=available & np.isfinite(base).all(1)
                ray=base[common]-cam.center
                ray/=np.linalg.norm(ray,axis=1,keepdims=True)
                delta=xyz[common]-base[common]
                along=(delta*ray).sum(axis=1)
                cross=np.linalg.norm(delta-along[:,None]*ray,axis=1)
                distance=np.linalg.norm(delta,axis=1)
                c_ok=(np.array(fit.segment_status)=="ok")&(np.array(original["segment_status"])=="ok")
                contact=np.linalg.norm(fit.launches[c_ok,:3]-np.asarray(original["launches"])[c_ok,:3],axis=1)
                target_frames=np.flatnonzero(common)
                out.update(phase_change=new_phase!=phase,available=int(available.sum()),common=int(common.sum()),
                           cost=float(fit.cost),contact_n=int(c_ok.sum()),contact_p90_m=float(np.quantile(contact,.9)) if len(contact) else None,
                           contact_max_m=float(contact.max()) if len(contact) else None,
                           xyz_rms_m=float(np.sqrt(np.mean(distance**2))) if len(distance) else None,
                           xyz_p90_m=float(np.quantile(distance,.9)) if len(distance) else None,
                           xyz_max_m=float(distance.max()) if len(distance) else None,
                           radial_rms_m=float(np.sqrt(np.mean(along**2))) if len(along) else None,
                           segment_status=fit.segment_status,conditional_p90_radial_m=float(np.quantile(abs(along),.9)) if len(along) else None,
                           max_radial_m=float(np.max(abs(along))) if len(along) else None,
                           worst_frame=int(target_frames[np.argmax(abs(along))]) if len(along) else None,
                           transverse_p90_m=float(np.quantile(cross,.9)) if len(along) else None,
                           neighbor_radial_p90_m=float(np.quantile(abs(along[~local[common]]),.9)) if region=="short_flight" and (~local[common]).any() else None)
            else:
                out.update(phase_change=None,available=0,common=0,segment_status=original["segment_status"],
                           cost=None,contact_n=0,contact_p90_m=None,contact_max_m=None,xyz_rms_m=None,xyz_p90_m=None,
                           xyz_max_m=None,radial_rms_m=None,
                           conditional_p90_radial_m=None,max_radial_m=None,worst_frame=None,transverse_p90_m=None,neighbor_radial_p90_m=None)
            rows.append(out)
    print(tag,selected,region,"uv"[axis],flush=True)
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--group",choices=("development","confirmation","external_reviewed","external_publisher_manual"),required=True)
    cli.add_argument("--model",choices=("feet","wrist_v1","forearm_tip"),default="forearm_tip")
    args=cli.parse_args()
    jobs=[(tag,r,axis,args.model) for tag in CFG[args.group] for r in ("global","short_flight") for axis in (0,1)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for batch in pool.map(challenge,jobs) for r in batch]
    suffix="" if args.model=="forearm_tip" else "-"+args.model
    write_json(OUT/("stability-"+args.group+suffix+".json"),dict(units="metres at common active source frames; signs and axes are separate challenges",rows=rows))
