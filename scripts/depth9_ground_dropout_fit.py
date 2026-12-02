"""Matched detector-dropout and source-deduplication comparison, with/without RGB impact."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_broadcast_ground import ground_solver
from badminton.depth2_broadcast_pose import BodyContact
from badminton.depth9_ground_dropout import hide_tail
from badminton.rally import fit_rally
from badminton.reconstruct import write_json
from badminton.reconstruct_rally import from_bundle, finite_values
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_broadcast_features import CFG, OUT as OLD, source
from scripts.depth2_evaluate import read, source_digest
from scripts.stage7a_real_net import crossing


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/depth9/ground-dropout"
CONFIG = ROOT/"configs/depth9/ground-dropout.json"


def work(job):
    duration, use_anchor = job
    config = read(CONFIG)
    tag = config["tag"]
    automatic, _, _, _ = source(tag)
    features = read(OLD/"features"/(tag+".json"))
    extracted = read(OUT/f"{tag}-dropout-{duration:.2f}-shift-0.json")
    anchor = extracted["result"]["anchor"]
    if anchor is None:
        return dict(duration_s=duration, use_anchor=use_anchor, status="rejected", reason="no_RGB_anchor")
    times = np.asarray(automatic["times_s"])
    original_mask = np.asarray(automatic["fit_mask"], bool) & np.asarray(automatic["view_mask"], bool)
    uv, mask, hidden = hide_tail(times, automatic["uv"], original_mask, features["terminal"], duration)
    mask[np.asarray(anchor["fit_frames_to_remove"], int)] = False
    assert not np.any(mask & hidden)
    assert not np.any(mask[np.asarray(anchor["fit_frames_to_remove"], int)])
    assert not np.any(mask & (np.arange(len(times))%4 == 2))
    bundle = dict(camera=automatic["camera"], times_s=times, uv=uv, fit_mask=mask,
        contacts=features["contacts"], feet_xy_m=[r["foot_xy"] or [None, None] for r in features["rows"]],
        terminal=features["terminal"], source="Depth9 real-RGB detector dropout; matched missing/deduplicated pixels")
    camera, observed, mask = from_bundle(bundle)
    body = BodyContact(camera, features["rows"], "forearm_tip", CFG)
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        fit = fit_rally(camera, observed, mask, fixed_k=CFG["fit"]["fixed_drag"],
            max_nfev=CFG["fit"]["max_nfev"], contact_evidence=body,
            constrained_solver=ground_solver(anchor) if use_anchor else None)
        positions, statuses = fit.predict(times)
    reference, _ = inputs_for_score(tag, features)
    valid = np.isfinite(positions).all(axis=1)
    active = (times >= features["contacts"][0]["time_s"]-1e-7) & (times <= features["terminal"]["time_s"]+1e-7)
    panel = active & (np.arange(len(times))%4 == 2) & np.isfinite(reference).all(axis=1)
    used = panel & valid
    assert not (panel & fit.fit_mask).any()
    projected = np.full_like(reference, np.nan)
    projected[valid] = camera.project(positions[valid])
    net = [crossing(fit.launches[j], fit.k[j], dt) if fit.segment_status[j] == "ok" else dict(status="unavailable")
        for j, dt in enumerate(np.diff(fit.contact_times_s))]
    result = dict(tag=tag, duration_s=duration, use_anchor=use_anchor, status="completed",
        source_video_sha256=features["video_sha256"], camera=automatic["camera"],
        contacts=features["contacts"], reviewed_terminal=features["terminal"],
        times_s=times.tolist(), position_m=finite_values(positions), image_prediction_px=finite_values(projected),
        launches=finite_values(fit.launches), k_m_inv=fit.k.tolist(), contact_times_s=fit.contact_times_s.tolist(),
        frame_status=statuses.tolist(), segment_status=fit.segment_status, terminal_kind=fit.terminal_kind,
        terminal_time_s=fit.terminal_time_s, nfev=int(fit.nfev), optimizer_message=fit.optimizer_message,
        optimizer_success=bool(fit.success), net=net, confirmed_return_indices=list(range(1, len(features["contacts"])-1)),
        source_available=int((valid & active).sum()), source_planned=int(active.sum()),
        heldout_available=int(used.sum()), heldout_planned=int(panel.sum()),
        heldout_sse=float(np.sum((projected[used]-reference[used])**2)), heldout_frames=np.flatnonzero(used).tolist(),
        training_frames=np.flatnonzero(fit.fit_mask).tolist(), hidden_frames=np.flatnonzero(hidden).tolist(),
        removed_reused_frames=anchor["fit_frames_to_remove"], automatic_anchor=anchor if use_anchor else None,
        elapsed_s=time.perf_counter()-start)
    path = OUT/"fits"/f"{tag}-dropout-{duration:.2f}-{'anchor' if use_anchor else 'no-anchor'}.json"
    write_json(path, result)
    print(duration, use_anchor, "frames", result["source_available"], "heldout",
        np.sqrt(result["heldout_sse"]/max(1, result["heldout_available"])), "seconds", result["elapsed_s"], flush=True)
    return dict(duration_s=duration, use_anchor=use_anchor, path=path.relative_to(ROOT).as_posix(),
        source_hash=source_digest(path), elapsed_s=result["elapsed_s"])


def main():
    config = read(CONFIG)
    (OUT/"fits").mkdir(parents=True, exist_ok=True)
    jobs = [(duration, use_anchor) for duration in config["dropout_durations_s"] for use_anchor in (False, True)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(work, jobs))
    sources = ["scripts/depth9_ground_dropout_fit.py", "badminton/depth9_ground_dropout.py",
        "configs/depth9/ground-dropout.json", "badminton/depth2_broadcast_ground.py"]
    write_json(OUT/"fit-runs.json", dict(rows=rows, source_hashes={p:source_digest(ROOT/p) for p in sources},
        input_policy="No original hidden UV reaches fitting. Both arms have identical dropout and all seed/associated-RGB frames removed. Same original manual terminal window; RGB time profile is not added as a second independent factor.",
        limitations="Detector dropout with visible RGB is distinct from physical occlusion. Same-view heldout reprojection and differences from the unperturbed reconstruction are not independent 3D accuracy."))


if __name__ == "__main__":
    main()
