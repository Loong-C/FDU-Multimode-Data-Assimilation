"""Fit the four archived broadcast rallies. Human ball coordinates enter only the scorer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth_broadcast import WristReach
from badminton.depth_broadcast_passage import constrained_passages
from badminton.rally import fit_rally
from badminton.reconstruct_rally import finite_values, from_bundle
from scripts.depth_broadcast_features import CFG, OUT, ROOT, archive_hash, read_json
from scripts.stage7a_real_net import crossing


def fit_case(job):
    tag, mode = job
    features=read_json(OUT/"features"/(tag+".json"))
    archive = ROOT/"results/stage7b/rallies"/(tag+".json")
    if archive_hash(archive) != features["stage7b_archive_sha256"]:
        raise ValueError("Stage 7B source changed")
    auto=read_json(archive)["observations"]
    rows=features["rows"]
    end=features["reviewed_terminal"] if mode!="clock_only" else auto["terminal"]
    if end.get("time_s") is not None and end["time_s"] <= features["contacts"][-1]["time_s"]:
        end=None  # An inconsistent automated end cannot cut off a supplied later hit.
    bundle=dict(camera=auto["camera"],times_s=auto["times_s"],uv=auto["uv"],fit_mask=auto["fit_mask"],
                contacts=features["contacts"],source="Stage 7B automatic RGB centres; manual hit windows",
                feet_xy_m=[r["foot_xy"] or [None,None] for r in rows],terminal=end)
    cam,obs,mask=from_bundle(bundle)
    reach=WristReach(cam,rows,CFG)
    use_wrist=mode in ("wrist_reach","wrist_and_passage","feasible_passage")
    passages=range(int(features["left_censored"]),len(rows)-1) if mode in ("known_passage","wrist_and_passage") else ()
    solver=warm=None
    if mode=="feasible_passage":
        soft=read_json(OUT/"fits"/f"{tag}-wrist_and_passage.json")
        warm=SimpleNamespace(launches=np.array(soft["launches"]),contact_times_s=np.array(soft["contact_times_s"]),
                             k=np.array(soft["k_m_inv"]))
        solver=constrained_passages(range(int(features["left_censored"]),len(rows)-1),
                                    [1 if r["side"]==0 else -1 for r in rows],CFG["net_margin_m"])
    with threadpool_limits(limits=1):
        fit=fit_rally(cam,obs,mask,drag="fixed",fixed_k=CFG["fixed_drag_m_inv"],max_nfev=CFG["max_nfev"],
                      confirmed_crossings=passages,contact_evidence=reach if use_wrist else None,
                      warm_start=warm,constrained_solver=solver)
        xyz,status=fit.predict(obs.times_s)
        net=[crossing(fit.launches[j],fit.k[j],dt) if fit.segment_status[j]=="ok" else {"status":"unavailable"}
             for j,dt in enumerate(np.diff(fit.contact_times_s))]
    result=dict(times_s=bundle["times_s"], camera=bundle["camera"], position_m=finite_values(xyz),
                frame_status=status.tolist(), segment_status=fit.segment_status, launches=finite_values(fit.launches),
                k_m_inv=fit.k.tolist(),contact_times_s=fit.contact_times_s.tolist(),
                contact_ray_sd_m=finite_values(fit.contact_ray_sd_m), segment_audit=fit.segment_audit,
                terminal_time_s=fit.terminal_time_s,terminal_kind=fit.terminal_kind,
                nfev=int(fit.nfev),message=fit.optimizer_message,net=net,
                window_depth_widths=reach.ray_widths(cam,rows),terminal_input=end,mode=mode,
                fit_frame_ids=np.flatnonzero(fit.fit_mask).tolist(),video_sha256=features["video_sha256"],
                contact_inputs=features["contacts"],automatic_feet=bundle["feet_xy_m"])
    path=OUT/"fits"/f"{tag}-{mode}.json"
    path.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n",encoding="utf-8")
    print(tag,mode,fit.nfev,fit.segment_status.count("ok"),"/",len(rows),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=2)
    cli.add_argument("--rallies",nargs="+",choices=CFG["rallies"],default=CFG["rallies"])
    cli.add_argument("--methods",nargs="+",choices=CFG["methods"],default=CFG["methods"])
    args=cli.parse_args()
    (OUT/"fits").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for mode in args.methods:
            list(pool.map(fit_case,[(tag,mode) for tag in args.rallies]))


if __name__=="__main__":
    main()
