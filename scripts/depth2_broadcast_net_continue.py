"""Continue the failed constrained optimizer on exactly the same inequality and pixel objective."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import json

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_broadcast_pose import BodyContact
from badminton.depth_broadcast_passage import constrained_passages
from badminton.rally import fit_rally
from badminton.reconstruct_rally import finite_values,from_bundle
from scripts.depth2_broadcast_features import CFG,OUT,ROOT,read_json,write_json
from scripts.depth2_broadcast_oblique import TARGET,record
from scripts.depth2_broadcast_recovery import ground_prefix
from scripts.depth2_broadcast_recovery_score import inspect_fit
from scripts.stage75_real_review import native_track
from scripts.stage7a_real_net import crossing,summary


def extend(tag):
    data=read_json(TARGET/"inputs"/(tag+".json"))
    old=read_json(TARGET/"fits"/(tag+"-known_returns.json"))
    entry=data["variants"]["original"]
    rows=entry["rows"]
    clock=np.array(old["times_s"])
    base=dict(camera=data["camera"],times_s=clock,uv=data["uv"],fit_mask=data["fit_mask"],contacts=entry["contacts"],
              terminal=data["terminal"],feet_xy_m=old["feet_xy_m"],source="same known-return objective and source evidence")
    cam,obs,mask=from_bundle(base)
    if obs.terminal.kind=="ground":
        mask &= clock<=obs.terminal.time_s-2*obs.terminal.sigma_s+1e-8
    pose=BodyContact(cam,rows,"forearm_tip",CFG)
    warm=SimpleNamespace(launches=np.array(old["launches"]),contact_times_s=np.array(old["contact_times_s"]),k=np.array(old["k_m_inv"]))
    with threadpool_limits(limits=1):
        f=fit_rally(cam,obs,mask,max_nfev=540,fixed_k=.217,contact_evidence=pose,warm_start=warm,
                    constrained_solver=constrained_passages(range(len(rows)-1),[1 if r["side"]==0 else -1 for r in rows],.003))
        prefix=ground_prefix(f,cam,obs,mask)
        xyz,status=f.predict(clock)
    net=[crossing(f.launches[j],f.k[j],dt) if f.segment_status[j]=="ok" else dict(status="unavailable")
         for j,dt in enumerate(np.diff(f.contact_times_s))]
    output=dict(old,launches=finite_values(f.launches),k_m_inv=f.k.tolist(),contact_times_s=f.contact_times_s.tolist(),
                terminal_kind=f.terminal_kind,terminal_time_s=f.terminal_time_s,position_m=finite_values(xyz),
                segment_status=f.segment_status,frame_status=status.tolist(),net=net,cost=float(f.cost),
                attempts=old["attempts"]+[dict(name="extended_constrained_polish",nfev=int(f.nfev),cost=float(f.cost),
                         message=f.optimizer_message,ok=f.segment_status.count("ok"),post_root_prefix=prefix)])
    dest=TARGET/"continuation"
    dest.mkdir(parents=True,exist_ok=True)
    (dest/(tag+".json")).write_text(json.dumps(output,separators=(",",":"),ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    pred,audit=inspect_fit(output,clock)
    native=native_track(ROOT/record(tag)[0]["video"],len(clock))
    active=(clock>=entry["contacts"][0]["time_s"]-1e-7)&(clock<=data["terminal"]["time_s"]+1e-7)
    panel=active&np.isfinite(native).all(1)&(np.arange(len(clock))%4==2)
    ok=panel&np.isfinite(pred).all(1)
    assert not audit["below_floor"] and not np.any(np.array(f.fit_mask)&panel)
    row=dict(tag=tag,panel_n=int(panel.sum()),valid=int(ok.sum()),rmse_px=float(np.sqrt(np.mean(np.sum((pred[ok]-native[ok])**2,axis=1)))) if ok.any() else None,
             numeric_audit=audit,net=summary(net),status=f.segment_status,attempts=output["attempts"])
    print(tag,row["valid"],row["rmse_px"],row["net"],row["attempts"][-1],flush=True)
    return row


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=2)
    args=cli.parse_args()
    cases=["test_match1_1_05_03","professional_match2_1_00_02"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(extend,cases))
    write_json(TARGET/"continuation"/"scores.json",dict(selection="Post-hoc optimization diagnosis of both V3 iteration-limit failures; same physical and pixel objectives.",rows=rows))
