"""Isolate image remeasurement and event-boundary weights before adding new anchors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT
from badminton.depth2_broadcast_pose import BodyContact
from badminton.observations import PIXEL_SD
from badminton.rally import fit_rally
from badminton.reconstruct import write_json
from badminton.reconstruct_rally import from_bundle, finite_values
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_broadcast_features import CFG, OUT as OLD, source
from scripts.depth2_evaluate import read, source_digest
from scripts.stage7a_real_net import crossing


CONFIG = ROOT/"configs/depth9/rgb-fit.json"
OUT = ROOT/"results/depth9/rgb"


def work(job):
    tag, name, offset_index, pattern = job
    cfg = read(CONFIG)
    auto, _, _, _ = source(tag)
    feat = read(OLD/"features"/f"{tag}.json")
    with np.load(OUT/f"{tag}.npz") as data:
        method = name.removesuffix("_boundary")
        row = list(data["method"]).index(method)
        uv = data["prediction_uv"][row, 0].copy()
        shifted = data["prediction_uv"][row, offset_index]
        offset = data["offsets_px"][offset_index].tolist()
        times = data["times_s"]
    mask = np.array(auto["fit_mask"], bool)&np.array(auto["view_mask"], bool)
    affected = mask.copy()
    if pattern == "short_translation":
        hits = np.array([h["time_s"] for h in feat["contacts"]])
        choices = [(hits[j+1]-hits[j], j) for j in range(1, len(hits)-1)
                   if np.sum(mask&(times >= hits[j])&(times < hits[j+1])) >= 3]
        _, index = min(choices)
        affected &= (times >= hits[index])&(times < hits[index+1])
    uv[affected] = shifted[affected]
    bundle = dict(camera=auto["camera"], times_s=times, uv=uv, fit_mask=mask,
        contacts=feat["contacts"], feet_xy_m=[r["foot_xy"] or [None, None] for r in feat["rows"]],
        terminal=feat["terminal"], source="Depth9 native RGB pilot; original manual events")
    camera, observed, mask = from_bundle(bundle)
    boundary = np.zeros(len(times), bool)
    if name.endswith("_boundary"):
        hit_frames = np.array([np.argmin(abs(times-h["time_s"])) for h in feat["contacts"]])
        boundary = np.min(abs(np.arange(len(times))[:, None]-hit_frames), axis=1) <= cfg["boundary_radius_frames"]
        covariance = np.broadcast_to(PIXEL_SD**2*np.eye(2) if observed.covariance_px2 is None
            else observed.covariance_px2, (len(times), 2, 2)).copy()
        covariance[boundary] *= cfg["boundary_pixel_sd_multiplier"]**2
        observed = replace(observed, covariance_px2=covariance)
    reach = BodyContact(camera, feat["rows"], "forearm_tip", CFG)
    with threadpool_limits(limits=1):
        fit = fit_rally(camera, observed, mask, fixed_k=CFG["fit"]["fixed_drag"],
                        max_nfev=CFG["fit"]["max_nfev"], contact_evidence=reach)
        position, status = fit.predict(times)
    available = np.isfinite(position).all(axis=1)
    active = (times >= feat["contacts"][0]["time_s"]-1e-7)&(times <= feat["terminal"]["time_s"]+1e-7)
    reference, _ = inputs_for_score(tag, feat)
    panel = active&(np.arange(len(times))%4 == 2)&np.isfinite(reference).all(axis=1)
    assert not np.any(panel&fit.fit_mask)
    scored = panel&available
    error = camera.project(position[scored])-reference[scored]
    net = [crossing(fit.launches[j], fit.k[j], dt) if fit.segment_status[j] == "ok" else dict(status="unavailable")
           for j, dt in enumerate(np.diff(fit.contact_times_s))]
    result = dict(tag=tag, method=name, pattern=pattern, offset_index=offset_index, offset_px=offset,
        nfev=int(fit.nfev), optimizer_message=fit.optimizer_message, segment_status=fit.segment_status,
        panel_planned=int(panel.sum()), panel_available=int(scored.sum()), heldout_sse=float(np.sum(error**2)),
        source_planned=int(active.sum()), source_available=int(np.sum(active&available)),
        boundary_weighted_training_frames=int(np.sum(boundary&fit.fit_mask)), net=net,
        times_s=times.tolist(), position_m=finite_values(position), launches=finite_values(fit.launches),
        contact_times_s=fit.contact_times_s.tolist(), k_m_inv=fit.k.tolist(), status=status.tolist(),
        scored_frames=np.flatnonzero(scored).tolist())
    print(tag, name, pattern, offset, result["panel_available"], "RMSE", np.sqrt(result["heldout_sse"]/max(1, result["panel_available"])), flush=True)
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=["nominal", "challenge"])
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    cfg = read(CONFIG)
    if args.phase == "nominal":
        jobs = [(tag, method, 0, "original") for tag in cfg["development"] for method in cfg["methods"]]
    else:
        jobs = []
        for tag in cfg["development"]:
            with np.load(OUT/f"{tag}.npz") as data:
                offsets = data["offsets_px"]
            for method in cfg["challenge_methods"]:
                for pattern in cfg["challenge_patterns"]:
                    for i, offset in enumerate(offsets):
                        if np.linalg.norm(offset) in cfg["challenge_amplitudes_px"]:
                            jobs.append((tag, method, i, pattern))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(work, jobs))
    files = ["scripts/depth9_rgb_fit.py", "configs/depth9/rgb-fit.json", "badminton/rally.py",
             "badminton/depth2_broadcast_pose.py", "results/depth9/rgb/pilot.json"]
    write_json(OUT/f"fit-{args.phase}.json", dict(config=cfg, rows=rows,
        source_hashes={s:source_digest(ROOT/s) for s in files}))


if __name__ == "__main__":
    main()
