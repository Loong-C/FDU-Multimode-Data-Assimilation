"""Second release: guarded ground windows, camera fallback, numerical restarts and optional net facts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_broadcast_pose import BodyContact
from badminton.depth_broadcast_passage import constrained_passages
from badminton.inverse import LOWER,UPPER
from badminton.posterior import flight_states
from badminton.rally import fit_rally
from badminton.reconstruct_rally import finite_values,from_bundle
from scripts.depth2_broadcast import digests
from scripts.depth2_broadcast_features import CFG,OUT,ROOT,archive_hash,read_json,write_json
from scripts.depth2_broadcast_recovery_data import DEST,PROTOCOL,prepare
from scripts.stage7a_real_net import crossing


def protocol_hashes():
    names=["configs/depth2/broadcast-recovery.json","scripts/depth2_broadcast_recovery.py",
           "scripts/depth2_broadcast_recovery_data.py","badminton/depth2_broadcast_camera.py",
           "badminton/depth_broadcast_passage.py"]
    return dict(digests(),**{k:archive_hash(ROOT/k) for k in names})


def ground_prefix(fit,cam,obs,mask):
    """Only accept a physical prefix if the entire original infeasibility lies beyond the floor root."""
    j=len(fit.segment_status)-1
    if fit.segment_status[j]!="infeasible" or fit.terminal_kind!="ground" or fit.terminal_time_s is None:
        return False
    s=fit.launches[j]
    if not np.all((s[:3]>=LOWER[:3]-.005)&(s[:3]<=UPPER[:3]+.005)):
        return False
    end=fit.terminal_time_s
    if abs(end-obs.terminal.time_s)>2*obs.terminal.sigma_s+.5*np.median(np.diff(obs.times_s)):
        return False
    before=fit.fit_mask & (obs.times_s>=fit.contact_times_s[j]) & (obs.times_s<=end)
    if before.sum()<3:
        return False
    xyz=flight_states(s,obs.times_s[before]-fit.contact_times_s[j],fit.k[j])[:,:3]
    if np.any(xyz[:,2]<-.005):
        return False
    try:
        cam.project(xyz)
    except ValueError:
        return False
    fit.segment_status[j]="ok"
    return True


def solve(data,key,mode,perturb=None):
    entry=data["variants"][key]
    hits=entry["contacts"]
    rows=entry["rows"]
    clock=np.asarray(data["times_s"])
    if data["camera"] is None:
        return dict(camera=None,source_clock_supported=False,position_m=[[None]*3]*len(clock),times_s=clock.tolist(),
                    contact_times_s=[],launches=[],k_m_inv=[],segment_status=["camera_rejected"]*len(hits),
                    frame_status=["camera_rejected"]*len(clock),net=[dict(status="unavailable") for _ in hits[:-1]],
                    attempts=[],terminal_kind="unknown",terminal_time_s=None,contact_ray_sd_m=[])
    uv=np.array(data["uv"],float)
    if perturb is not None:
        use,delta=perturb
        uv[use]+=delta
    feet=[r["foot_xy"] or [None,None] for r in rows]
    base=dict(times_s=clock,camera=data["camera"],uv=uv,fit_mask=data["fit_mask"],contacts=hits,terminal=data["terminal"],
              feet_xy_m=feet,source="automatic TrackNet RGB, reviewed hit clocks and event kind/time")
    cam,obs,mask=from_bundle(base)
    if obs.terminal.kind=="ground":
        mask &= clock<=obs.terminal.time_s-2*obs.terminal.sigma_s+1e-8
    reach=BodyContact(cam,rows,"forearm_tip",CFG)
    attempts=[]
    def one(name,budget,**kw):
        fit=fit_rally(cam,obs,mask,max_nfev=budget,fixed_k=.217,contact_evidence=reach,**kw)
        prefix=ground_prefix(fit,cam,obs,mask)
        attempts.append(dict(name=name,nfev=int(fit.nfev),cost=float(fit.cost),message=fit.optimizer_message,
                             ok=fit.segment_status.count("ok"),post_root_prefix=prefix))
        return fit
    def rank(f):
        return (f.segment_status.count("ok"),-f.cost)
    with threadpool_limits(limits=1):
        first=one("joint",PROTOCOL["budget"])
        fit=first
        if "optimizer_failed" in fit.segment_status:
            larger=one("extended_budget",PROTOCOL["fallback_budget"],warm_start=first)
            fixed=one("independent_initial_then_fixed_clocks",PROTOCOL["fallback_budget"],estimate_times=False)
            released=one("release_nominal_clocks",PROTOCOL["fallback_budget"],warm_start=fixed)
            # All candidates being ranked have the same variable-clock objective.
            fit=max([first,larger,released],key=rank)
        if mode=="known_returns" and len(hits)>1:
            prior=fit
            fit=one("explicit_known_returns",180,warm_start=prior,constrained_solver=constrained_passages(
                       range(len(hits)-1),[1 if r["side"]==0 else -1 for r in rows],.003))
        xyz,status=fit.predict(clock)
    net=[crossing(fit.launches[j],fit.k[j],dt) if fit.segment_status[j]=="ok" else dict(status="unavailable")
         for j,dt in enumerate(np.diff(fit.contact_times_s))]
    return dict(camera=data["camera"],times_s=clock.tolist(),position_m=finite_values(xyz),frame_status=status.tolist(),
                launches=finite_values(fit.launches),contact_times_s=fit.contact_times_s.tolist(),k_m_inv=fit.k.tolist(),
                segment_status=fit.segment_status,net=net,contact_ray_sd_m=finite_values(fit.contact_ray_sd_m),
                terminal_time_s=fit.terminal_time_s,terminal_kind=fit.terminal_kind,training_frame_ids=np.flatnonzero(fit.fit_mask).tolist(),
                attempts=attempts,cost=float(fit.cost),source_clock_supported=True)


def job(arg):
    tag,key,mode=arg
    data=read_json(DEST/"inputs"/(tag+".json"))
    fit=solve(data,key,mode)
    fit.update(tag=tag,clock_version=key,video_sha256=data["video_sha256"],mode=mode,
               reviewed_terminal=data["terminal"],contacts=data["variants"][key]["contacts"],
               feet_xy_m=[r["foot_xy"] or [None,None] for r in data["variants"][key]["rows"]])
    file=DEST/"fits"/f"{tag}-{key}-{mode}.json"
    file.write_text(json.dumps(fit,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n",encoding="utf8")
    print(tag,key,mode,dict(Counter(fit["segment_status"])),dict(Counter(n["status"] for n in fit["net"])),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("development","new_confirmation"))
    cli.add_argument("--workers",type=int,default=3)
    cli.add_argument("--reextract",action="store_true")
    args=cli.parse_args()
    sealpath=DEST/"selection.json"
    if args.phase=="new_confirmation":
        assert read_json(sealpath)["sha256"]==protocol_hashes()
    jobs=[]
    for tag in PROTOCOL[args.phase]:
        path=DEST/"inputs"/(tag+".json")
        data=prepare(tag) if args.reextract or not path.exists() else read_json(path)
        jobs.extend((tag,key,mode) for key in data["variants"] for mode in ("body","known_returns"))
    (DEST/"fits").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(job,jobs))
    if args.phase=="development":
        write_json(sealpath,dict(sha256=protocol_hashes(),methods=["body","known_returns"],
                   development=PROTOCOL[args.phase],confirmation=PROTOCOL["new_confirmation"]))


if __name__=="__main__":
    main()
