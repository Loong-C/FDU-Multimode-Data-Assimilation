"""Audit hidden-UV isolation, inspect causal RGB tracks and compare matched fit support."""
from copy import deepcopy
import json

import cv2
from matplotlib.figure import Figure
import numpy as np

from badminton.camera import Camera
from badminton.depth9_ground_dropout import associate, fit_associations, hide_tail
from badminton.reconstruct import write_json
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_broadcast_features import source, OUT as OLD
from scripts.depth2_evaluate import read, source_digest
from scripts.depth9_ground import frame_at
from scripts.depth9_ground_dropout import CONFIG, OUT, ROOT


def exact(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def audit(config, automatic, features, cache):
    times = np.asarray(automatic["times_s"])
    original = np.asarray(automatic["uv"], float)
    training = np.asarray(automatic["fit_mask"], bool) & np.asarray(automatic["view_mask"], bool)
    pixel = read(ROOT/config["pixel_extraction_parent"])
    impact = {**pixel, **read(ROOT/config["impact_parent"])}
    camera = Camera.from_dict(automatic["camera"])
    for duration in config["dropout_durations_s"]:
        uv, mask, hidden = hide_tail(times, original, training, features["terminal"], duration)
        base = associate(cache["rows"], times, uv, mask, features["contacts"][-1], features["terminal"], config)
        poisoned = original.copy()
        poisoned[hidden] = [1000000., -1000000.]
        other_uv, other_mask, _ = hide_tail(times, poisoned, training, features["terminal"], duration)
        other = associate(cache["rows"], times, other_uv, other_mask, features["contacts"][-1], features["terminal"], config)
        assert exact(base) == exact(other), "Hidden original UV leaked into association"
        seed_only = np.full_like(uv, np.nan)
        seed_only[base["seed_frames"]] = uv[base["seed_frames"]]
        third = associate(cache["rows"], times, seed_only, mask, features["contacts"][-1], features["terminal"], config)
        assert exact(base) == exact(third), "Original UV beyond the first three seeds was consulted"
        for hypothesis in base["hypotheses"]:
            for point in hypothesis["selected"]:
                assert point["frame"]%4 != 2
                row = next(r for r in cache["rows"] if r["frame"] == point["frame"])
                assert point["uv"] == row["points"][point["candidate_index"]]["uv"]
    blank = associate(cache["rows"], times, np.full_like(original, np.nan), training,
        features["contacts"][-1], features["terminal"], config)
    assert blank["status"] == "rejected"
    static_rows = [dict(frame=r["frame"], time_s=r["time_s"], points=[dict(uv=[899., 553.])]) for r in cache["rows"]]
    uv, mask, _ = hide_tail(times, original, training, features["terminal"], .48)
    static = fit_associations(associate(static_rows, times, uv, mask, features["contacts"][-1], features["terminal"], config),
        times, features["terminal"], camera, impact, config)
    assert static["anchor"] is None
    net_terminal = dict(features["terminal"], kind="net")
    actual = associate(cache["rows"], times, uv, mask, features["contacts"][-1], net_terminal, config)
    net = fit_associations(actual, times, net_terminal, camera, impact, config)
    assert net["anchor"] is None
    return dict(hidden_UV_poison_invariant=True, all_original_UV_except_seeds_removed_invariant=True,
        all_selected_points_are_actual_RGB_candidates=True, holdout_RGB_and_background_excluded=True,
        missing_seed_rejected=True, static_foreground_rejected=True, non_ground_terminal_rejected=True,
        caveat="Implementation checks and historical development negatives, not independent accuracy or false-positive-rate validation.")


def visual_track(tag, video, extracted, cache):
    selected = {p["frame"]:p for p in extracted["result"]["selected"]}
    frames = sorted(set(selected) | {316, 317})
    anchor = extracted["result"]["anchor"]
    cap = cv2.VideoCapture(str(video))
    panels = []
    try:
        for frame in frames:
            image = frame_at(cap, frame)
            row = next(r for r in cache["rows"] if r["frame"] == frame)
            if frame in selected:
                center = np.asarray(selected[frame]["uv"])
            else:
                nearby = sorted(selected, key=lambda f:abs(f-frame))[:2]
                center = np.mean([selected[f]["uv"] for f in nearby], axis=0)
            x, y = np.rint(center).astype(int)
            x0, y0 = max(0, x-55), max(0, y-55)
            patch = image[y0:y0+110, x0:x0+110].copy()
            for point in row["points"]:
                location = np.rint(np.asarray(point["uv"])-[x0, y0]).astype(int)
                if np.all(location >= 0) and np.all(location < 110):
                    cv2.circle(patch, tuple(location), 3, (0, 255, 255), 1)
            if frame in selected:
                location = tuple(np.rint(center-[x0, y0]).astype(int))
                cv2.drawMarker(patch, location, (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
            patch = cv2.resize(patch, (260, 260))
            cv2.rectangle(patch, (0, 0), (260, 44), (20, 20, 20), -1)
            cv2.putText(patch, f"{frame} / {row['time_s']:.2f}s", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
            cv2.putText(patch, "RGB match" if frame in selected else "No accepted RGB point", (5, 37),
                cv2.FONT_HERSHEY_SIMPLEX, .48, (0,255,255), 1)
            panels.append(patch)
    finally:
        cap.release()
    while len(panels)%5:
        panels.append(np.zeros_like(panels[0]))
    cv2.imwrite(str(OUT/(tag+"-dropout-track-crops.jpg")),
        np.concatenate([np.concatenate(panels[i:i+5], axis=1) for i in range(0, len(panels), 5)]))
    figure = Figure(figsize=(10,4), layout="constrained")
    left, right = figure.subplots(1,2)
    points = np.asarray([p["uv"] for p in selected.values()])
    tt = [p["time_s"] for p in selected.values()]
    left.plot(points[:,0], points[:,1], ".-", label="Causal RGB associations")
    left.scatter(*anchor["uv"], marker="*", s=130, label="Automatic impact candidate")
    left.invert_yaxis()
    left.set(xlabel="u (px)", ylabel="v (px)", title="No original UV after 12.20 s")
    left.legend(fontsize=8)
    for axis in range(2):
        right.plot(tt, points[:,axis], ".-", label="uv"[axis])
    right.axvspan(12.70, 12.82, alpha=.15, color="gray", label="Original manual terminal window")
    right.set(xlabel="Source time (s)", ylabel="Pixel position", title="2D track; no independent 3D truth")
    right.legend(fontsize=8)
    figure.savefig(OUT/"RGB-track.png", dpi=160)


def comparisons(config, automatic, features):
    tag = config["tag"]
    times = np.asarray(automatic["times_s"])
    camera = Camera.from_dict(automatic["camera"])
    reference, _ = inputs_for_score(tag, features)
    active = (times >= features["contacts"][0]["time_s"]-1e-7) & (times <= features["terminal"]["time_s"]+1e-7)
    panel = active & (np.arange(len(times))%4 == 2) & np.isfinite(reference).all(axis=1)
    final = active & (times >= features["contacts"][-1]["time_s"])
    datasets = {}
    for duration in config["dropout_durations_s"]:
        for arm in ("no-anchor", "anchor"):
            datasets[duration, arm] = read(OUT/"fits"/f"{tag}-dropout-{duration:.2f}-{arm}.json")
    all_common = panel.copy()
    for fit in datasets.values():
        all_common &= np.isfinite(np.asarray(fit["position_m"], float)).all(axis=1)
    rows = []
    for duration in config["dropout_durations_s"]:
        a, b = (datasets[duration, arm] for arm in ("no-anchor", "anchor"))
        assert a["training_frames"] == b["training_frames"]
        pair = panel & np.isfinite(np.asarray(a["position_m"], float)).all(axis=1) & np.isfinite(np.asarray(b["position_m"], float)).all(axis=1)
        for arm in ("no-anchor", "anchor"):
            fit = datasets[duration, arm]
            xyz = np.asarray(fit["position_m"], float)
            image = np.asarray(fit["image_prediction_px"], float)
            base = np.asarray(datasets[0., arm]["position_m"], float)
            shared = active & np.isfinite(xyz).all(axis=1) & np.isfinite(base).all(axis=1)
            delta = xyz[shared]-base[shared]
            rays = base[shared]-camera.center
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            radial = np.sum(delta*rays, axis=1)
            available = np.isfinite(xyz).all(axis=1)
            rows.append(dict(duration_s=duration, arm=arm, training_count=len(fit["training_frames"]),
                available=int((active & available).sum()), planned=int(active.sum()),
                final_segment_available=int((final & available).sum()), final_segment_planned=int(final.sum()),
                heldout_available=fit["heldout_available"], heldout_planned=fit["heldout_planned"],
                all_common_heldout_count=int(all_common.sum()),
                all_common_heldout_rmse_px=float(np.sqrt(np.mean(np.sum((image[all_common]-reference[all_common])**2, axis=1)))),
                pair_common_heldout_count=int(pair.sum()),
                pair_common_heldout_rmse_px=float(np.sqrt(np.mean(np.sum((image[pair]-reference[pair])**2, axis=1)))),
                final_segment_status=fit["segment_status"][-1],
                common_active_frames_vs_zero=int(shared.sum()),
                self_difference_3d_rms_m=float(np.sqrt(np.mean(np.sum(delta*delta, axis=1)))),
                self_difference_ray_rms_m=float(np.sqrt(np.mean(radial**2))),
                self_difference_transverse_rms_m=float(np.sqrt(np.mean(np.sum(delta*delta, axis=1)-radial**2))),
                terminal_time_s=fit["terminal_time_s"]))
    fig = Figure(figsize=(10,4), layout="constrained")
    left, right = fig.subplots(1,2)
    for arm in ("no-anchor", "anchor"):
        rr = [r for r in rows if r["arm"] == arm]
        left.plot([r["duration_s"] for r in rr], [r["all_common_heldout_rmse_px"] for r in rr], ".-", label=arm)
        right.plot([r["duration_s"] for r in rr], [r["final_segment_available"] for r in rr], ".-", label=arm)
    left.set(xlabel="Original detector dropout before terminal (s)", ylabel="Same-frame heldout RMSE (px)",
        title=f"Only {int(all_common.sum())} common image holdouts; no 3D truth")
    right.set(xlabel="Original detector dropout before terminal (s)", ylabel="Final-segment exported frames",
        title="Recovered image anchor does not restore final-flight coverage")
    for ax in (left,right):
        ax.legend(); ax.grid(alpha=.2)
    fig.savefig(OUT/"fit-coverage.png", dpi=160)
    return rows


def main():
    config = read(CONFIG)
    tag = config["tag"]
    automatic, _, _, video = source(tag)
    features = read(OLD/"features"/(tag+".json"))
    cache = read(OUT/(tag+"-RGB-candidates.json"))
    verification = audit(config, automatic, features, cache)
    extracted = read(OUT/f"{tag}-dropout-0.48-shift-0.json")
    visual_track(tag, video, extracted, cache)
    rows = comparisons(config, automatic, features)
    write_json(OUT/"analysis.json", dict(verification=verification, reconstruction_comparisons=rows,
        identical_training_masks_duration_s=[.12,.24,.36],
        final_segment_rejection="The unchanged native fitter requires at least three training pixels for every segment (badminton/rally.py). With strict source deduplication, every nonzero dropout fails that gate even when the RGB impact factor participates in optimization. No unsupported segment is promoted to valid output.",
        source_hashes={p:source_digest(ROOT/p) for p in ["scripts/depth9_ground_dropout_report.py",
            "results/depth9/ground-dropout/extraction-summary.json", "results/depth9/ground-dropout/fit-runs.json"]}))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
