"""Recover pre-impact pixel measurements from independent RGB association; no summary anchor."""
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_broadcast_pose import BodyContact
from badminton.depth9_ground_dropout import hide_tail
from badminton.observations import PIXEL_SD
from badminton.rally import fit_rally
from badminton.reconstruct import write_json
from badminton.reconstruct_rally import from_bundle, finite_values
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_broadcast_features import CFG, OUT as OLD, source
from scripts.depth2_evaluate import read, source_digest
from scripts.depth9_ground_dropout import CONFIG, OUT, ROOT


def work(job):
    duration, recover_rgb = job
    config = read(CONFIG)
    tag = config["tag"]
    automatic, _, _, _ = source(tag)
    features = read(OLD/"features"/(tag+".json"))
    extracted = read(OUT/f"{tag}-dropout-{duration:.2f}-shift-0.json")["result"]
    times = np.asarray(automatic["times_s"])
    original_mask = np.asarray(automatic["fit_mask"], bool) & np.asarray(automatic["view_mask"], bool)
    uv, mask, hidden = hide_tail(times, automatic["uv"], original_mask, features["terminal"], duration)
    # No summary source removal: each selected RGB point replaces the original
    # factor at that frame. The still-observed early seeds remain ordinary pixels.
    sd = max(PIXEL_SD, read(ROOT/config["pixel_extraction_parent"])["impact_pixel_sd_floor"])
    covariance = np.broadcast_to(np.eye(2)*PIXEL_SD**2, (len(times),2,2)).copy()
    recovered = []
    if recover_rgb:
        for point in extracted.get("selected", []):
            frame = point["frame"]
            if point["time_s"] >= features["terminal"]["time_s"]-features["terminal"]["sigma_s"]:
                continue
            assert frame%4 != 2 and automatic["view_mask"][frame]
            uv[frame] = point["uv"]
            mask[frame] = True
            covariance[frame] = np.eye(2)*sd**2
            recovered.append(frame)
    assert not np.isfinite(uv[hidden & ~np.isin(np.arange(len(times)), recovered)]).any()
    assert not (mask & (np.arange(len(times))%4 == 2)).any()
    bundle = dict(camera=automatic["camera"], times_s=times, uv=uv, fit_mask=mask,
        covariance_px2=covariance, contacts=features["contacts"],
        feet_xy_m=[r["foot_xy"] or [None,None] for r in features["rows"]],
        terminal=features["terminal"], source="Same detector-dropout original pixels, optionally replaced by pre-impact RGB; no summary factor")
    camera, observations, mask = from_bundle(bundle)
    body = BodyContact(camera, features["rows"], "forearm_tip", CFG)
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        fit = fit_rally(camera, observations, mask, fixed_k=CFG["fit"]["fixed_drag"],
            max_nfev=CFG["fit"]["max_nfev"], contact_evidence=body)
        xyz, status = fit.predict(times)
    reference, _ = inputs_for_score(tag, features)
    valid = np.isfinite(xyz).all(axis=1)
    image = np.full_like(reference, np.nan)
    image[valid] = camera.project(xyz[valid])
    active = (times >= features["contacts"][0]["time_s"]-1e-7) & (times <= features["terminal"]["time_s"]+1e-7)
    heldout = active & (np.arange(len(times))%4 == 2) & np.isfinite(reference).all(axis=1)
    used = heldout & valid
    assert not (heldout & fit.fit_mask).any()
    arm = "RGB-pixels" if recover_rgb else "original-pixels"
    row = dict(tag=tag, duration_s=duration, arm=arm, video_sha256=features["video_sha256"],
        times_s=times.tolist(), camera=automatic["camera"], contacts=features["contacts"],
        reviewed_terminal=features["terminal"], position_m=finite_values(xyz), image_prediction_px=finite_values(image),
        launches=finite_values(fit.launches), k_m_inv=fit.k.tolist(), contact_times_s=fit.contact_times_s.tolist(),
        frame_status=status.tolist(), segment_status=fit.segment_status, segment_audit=fit.segment_audit,
        terminal_kind=fit.terminal_kind, terminal_time_s=fit.terminal_time_s,
        training_frames=np.flatnonzero(fit.fit_mask).tolist(), recovered_RGB_frames=recovered,
        recovered_RGB_hidden_frames=[f for f in recovered if hidden[f]], RGB_pixel_sd=sd,
        original_hidden_frames=np.flatnonzero(hidden).tolist(), selected_measurement_uv=finite_values(uv),
        original_seed_frames=extracted["association"]["seed_frames"], automatic_anchor=None,
        source_available=int((active & valid).sum()), source_planned=int(active.sum()),
        heldout_available=int(used.sum()), heldout_planned=int(heldout.sum()), heldout_frames=np.flatnonzero(used).tolist(),
        heldout_sse=float(np.sum((image[used]-reference[used])**2)), nfev=int(fit.nfev),
        optimizer_success=bool(fit.success), optimizer_message=fit.optimizer_message, elapsed_s=time.perf_counter()-start)
    path = OUT/"pixel-fits"/f"{tag}-dropout-{duration:.2f}-{arm}.json"
    write_json(path, row)
    print(duration, arm, fit.segment_status[-1], row["source_available"], row["heldout_available"],
        np.sqrt(row["heldout_sse"]/max(1,row["heldout_available"])), flush=True)
    return dict(duration_s=duration, arm=arm, path=path.relative_to(ROOT).as_posix(), sha256=source_digest(path))


def main():
    config = read(CONFIG)
    (OUT/"pixel-fits").mkdir(parents=True, exist_ok=True)
    jobs = [(d, r) for d in config["dropout_durations_s"] for r in (False, True)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(work, jobs))
    names = ["scripts/depth9_ground_dropout_pixels.py", "configs/depth9/ground-dropout.json",
        "results/depth9/ground-dropout/extraction-summary.json"]
    write_json(OUT/"pixel-fit-runs.json", dict(rows=rows, source_hashes={p:source_digest(ROOT/p) for p in names},
        policy="Original pixels are hidden at the same cutoff in both arms. RGB arm replaces or restores one pixel factor per associated training frame strictly before manual terminal earliest. SD >=2.5 px. Still-visible seed pixels are retained. No RGB summary anchor is used; original native acceptance gate is unchanged.",
        development_iteration="Added after the strict summary-deduplication arms rejected the final flight. All prior failures retained; this is an explicit same-development-video iteration, not held-out model selection."))


if __name__ == "__main__":
    main()
