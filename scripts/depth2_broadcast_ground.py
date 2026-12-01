"""Run the disjoint first-ground-window spatial observation and matched warm control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import json

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_broadcast_ground import ground_observation,ground_solver
from badminton.depth2_broadcast_pose import BodyContact
from badminton.posterior import landing_event
from badminton.rally import fit_rally
from badminton.reconstruct_rally import finite_values,from_bundle
from badminton.video_players import _floor
from scripts.depth2_broadcast_features import CFG,OUT,ROOT,archive_hash,read_json,write_json
from scripts.depth2_broadcast_oblique import SPEC as OBLIQUE,TARGET,record
from scripts.depth2_broadcast_recovery import ground_prefix
from scripts.depth2_broadcast_recovery_score import labels,inspect_fit
from scripts.stage75_real_review import native_track
from scripts.stage7a_real_net import crossing,summary

SPEC=read_json(ROOT/"configs/depth2/broadcast-ground-pixel.json")
DEST=OUT/"ground-pixel"


def hashes():
    names=("configs/depth2/broadcast-ground-pixel.json","scripts/depth2_broadcast_ground.py","badminton/depth2_broadcast_ground.py")
    return {k:archive_hash(ROOT/k) for k in names}


def run(job):
    tag,arm=job
    oblique=tag in OBLIQUE["development"]+OBLIQUE["confirmation"]
    directory=TARGET if oblique else OUT/"recovery"
    data=read_json(directory/"inputs"/(tag+".json"))
    old=read_json(directory/"fits"/(tag+("-body.json" if oblique else "-original-body.json")))
    t=np.array(old["times_s"])
    feet=old["feet_xy_m"]
    entry=data["variants"]["original"]
    base=dict(camera=data["camera"],times_s=t,uv=data["uv"],fit_mask=data["fit_mask"],contacts=entry["contacts"],
              terminal=data["terminal"],feet_xy_m=feet,source="archived primary sensor only; disjoint ground window")
    cam,obs,training=from_bundle(base)
    anchor=ground_observation(cam,t,obs.uv,training,data["terminal"],SPEC)
    mask=training&(t<=obs.terminal.time_s-2*obs.terminal.sigma_s+1e-8)
    if anchor:
        assert not mask[anchor["frames"]].any() and all(i%4!=2 for i in anchor["frames"])
    pose=BodyContact(cam,entry["rows"],"forearm_tip",CFG)
    warm=SimpleNamespace(launches=np.array(old["launches"]),contact_times_s=np.array(old["contact_times_s"]),k=np.array(old["k_m_inv"]))
    with threadpool_limits(limits=1):
        f=fit_rally(cam,obs,mask,fixed_k=.217,max_nfev=180,contact_evidence=pose,warm_start=warm,
                    constrained_solver=ground_solver(anchor) if anchor and arm=="ground" else None)
        prefix=ground_prefix(f,cam,obs,mask)
        xyz,status=f.predict(t)
    net=[crossing(f.launches[j],f.k[j],dt) if f.segment_status[j]=="ok" else dict(status="unavailable")
         for j,dt in enumerate(np.diff(f.contact_times_s))]
    out=dict(old,position_m=finite_values(xyz),frame_status=status.tolist(),launches=finite_values(f.launches),
             k_m_inv=f.k.tolist(),contact_times_s=f.contact_times_s.tolist(),segment_status=f.segment_status,
             terminal_kind=f.terminal_kind,terminal_time_s=f.terminal_time_s,net=net,cost=float(f.cost),
             first_ground_observation=anchor,ground_observation_applied=arm=="ground" and anchor is not None,
             contact_ray_sd_m=finite_values(f.contact_ray_sd_m),training_frame_ids=np.flatnonzero(f.fit_mask).tolist(),
             attempts=old["attempts"]+[dict(name=arm,nfev=int(f.nfev),message=f.optimizer_message,
                        cost=float(f.cost),post_root_prefix=prefix,ok=f.segment_status.count("ok"))])
    path=DEST/"fits"/(tag+"-"+arm+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(out,separators=(",",":"),allow_nan=False,ensure_ascii=False)+"\n",encoding="utf8")
    uv=(native_track(ROOT/record(tag)[0]["video"],len(t)) if oblique else labels(tag,len(t))[0])
    ref,numeric=inspect_fit(out,t)
    active=(t>=entry["contacts"][0]["time_s"]-1e-7)&(t<=data["terminal"]["time_s"]+1e-7)
    panel=active&np.isfinite(uv).all(1)&(np.arange(len(t))%4==2)
    ok=panel&np.isfinite(ref).all(1)
    assert not numeric["below_floor"] and not (f.fit_mask&panel).any()
    j=int(np.argmin(abs(t-obs.terminal.time_s)))
    ground=_floor(cam,uv[j]) if np.isfinite(uv[j]).all() else None
    endxy=landing_event(f.launches[-1],f.k[-1])[1] if f.segment_status[-1]=="ok" else None
    row=dict(tag=tag,arm=arm,available=int(ok.sum()),panel_n=int(panel.sum()),sse=float(np.sum((ref[ok]-uv[ok])**2)),
             landing_error_m=float(np.linalg.norm(endxy-ground)) if ground is not None and endxy is not None else None,
             anchor=anchor,net=summary(net),numeric_audit=numeric,shot_status=f.segment_status)
    print(tag,arm,row["landing_error_m"],row["available"],flush=True)
    return row


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("development","transfer"))
    cli.add_argument("--workers",type=int,default=2)
    args=cli.parse_args()
    if args.phase=="transfer":
        assert read_json(DEST/"selection.json")["hashes"]==hashes()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(run,[(t,a) for t in SPEC[args.phase] for a in ("warm","ground")]))
    write_json(DEST/(args.phase+".json"),rows)
    if args.phase=="development":
        write_json(DEST/"selection.json",dict(hashes=hashes(),development=SPEC["development"],transfer=SPEC["transfer"]))
