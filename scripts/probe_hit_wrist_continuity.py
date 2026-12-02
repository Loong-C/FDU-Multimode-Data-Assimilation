"""Research-only two-sided straight-flight veto on synthetic and nine development clips.

No production policy is changed. Read existing wrist/shuttle/player caches only;
do not infer new poses, download files, or open the six new evaluation videos.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from badminton import hit_wrist as wrist
from badminton.video_rally import read_shuttle
from scripts.probe_hit_multimodal import ROOT, clips, read, reference
from scripts.probe_hit_wrist import counts
from scripts.stage7_fetch_tracknet import digest
from scripts.validate_hit_wrist import empty_pose


POLICY = dict(max_anchor_s=0.35, leg_window_s=0.18, min_leg_span_s=0.08,
              min_samples=3, max_sample_gap_s=0.121, min_speed_body_s=1.0,
              max_leg_rmse_body=0.04, max_angle_degrees=12.0,
              max_relative_speed_change=0.25, max_projection_gap_body=0.12,
              max_joint_rmse_body=0.04)


def fit_leg(t, xy, view, frame, direction, height):
    """Measure an independently observed side; never bridge a missing side."""
    visible = np.flatnonzero(np.isfinite(xy).all(axis=1) & view)
    available = visible[(visible - frame) * direction > 0]
    if not len(available):
        return None, "no_observations"
    anchor = available[-1] if direction < 0 else available[0]
    if abs(t[anchor] - t[frame]) > POLICY["max_anchor_s"]:
        return None, "anchor_too_far"
    use = available[np.abs(t[available] - t[anchor]) <= POLICY["leg_window_s"] + 1e-9]
    if len(use) < POLICY["min_samples"] or t[use[-1]] - t[use[0]] < POLICY["min_leg_span_s"] - 1e-9:
        return None, "insufficient_observed_leg"
    if np.max(np.diff(t[use])) > POLICY["max_sample_gap_s"]:
        return None, "fragmented_leg"
    if not view[min(frame, use[0]):max(frame, use[-1]) + 1].all():
        return None, "camera_cut"
    dt = t[use] - t[frame]
    design = np.column_stack((np.ones(len(dt)), dt))
    position, velocity = np.linalg.lstsq(design, xy[use], rcond=None)[0]
    residual = xy[use] - design @ np.stack((position, velocity))
    speed = np.linalg.norm(velocity)
    rmse = np.sqrt(np.mean(np.sum(residual ** 2, axis=1))) / height
    if speed < POLICY["min_speed_body_s"] * height:
        return None, "slow_or_static"
    if rmse > POLICY["max_leg_rmse_body"]:
        return None, "nonlinear_or_noisy_leg"
    return dict(frames=use, position=position, velocity=velocity, speed=speed, rmse_body=rmse), None


def continuous_flight(t, xy, view, pose, frame, side):
    """Positive evidence for an unchanged image-plane flight, not absence of a turn."""
    height = float(pose["height"][frame, side])
    if not np.isfinite(height) or height <= 0:
        return dict(reject=False, reason="missing_body_scale")
    left, left_missing = fit_leg(t, xy, view, frame, -1, height)
    right, right_missing = fit_leg(t, xy, view, frame, 1, height)
    details = dict(reject=False, left_missing=left_missing, right_missing=right_missing)
    if left is None or right is None:
        return dict(details, reason="two_sided_evidence_unavailable")
    lv, rv = left["velocity"], right["velocity"]
    angle = np.degrees(np.arccos(np.clip(lv @ rv / (left["speed"] * right["speed"]), -1, 1)))
    relative_speed_change = abs(left["speed"] - right["speed"]) / max(left["speed"], right["speed"])
    projection_gap = np.linalg.norm(left["position"] - right["position"]) / height
    use = np.concatenate((left["frames"], right["frames"]))
    design = np.column_stack((np.ones(len(use)), t[use] - t[frame]))
    fit = np.linalg.lstsq(design, xy[use], rcond=None)[0]
    joint_rmse = np.sqrt(np.mean(np.sum((xy[use] - design @ fit) ** 2, axis=1))) / height
    reject = (angle <= POLICY["max_angle_degrees"]
              and relative_speed_change <= POLICY["max_relative_speed_change"]
              and projection_gap <= POLICY["max_projection_gap_body"]
              and joint_rmse <= POLICY["max_joint_rmse_body"])
    return dict(details, reject=bool(reject), reason="continuous_straight_flight" if reject else "flight_change_or_uncertainty",
                left_frames=left["frames"].tolist(), right_frames=right["frames"].tolist(),
                angle_degrees=float(angle), relative_speed_change=float(relative_speed_change),
                projection_gap_body=float(projection_gap), joint_rmse_body=float(joint_rmse),
                leg_rmse_body=[float(left["rmse_body"]), float(right["rmse_body"])],
                speed_body_s=[float(left["speed"] / height), float(right["speed"] / height)])


def synthetic_cases():
    result = []
    for fps in (25, 30, 60):
        t = np.arange(round(2.4 * fps)) / fps
        p = empty_pose(t)
        p["quality"][:, 0, [0, 2, 4]] = 1
        p["height"][:, 0] = 100
        p["xy"][:, 0, 0] = [145, 100]
        p["xy"][:, 0, 2] = [170, 100]
        p["xy"][:, 0, 4] = np.column_stack((185 + 45 * np.exp(-((t - .8) / .065) ** 2), np.full(len(t), 100)))
        for scenario in ("straight", "straight_with_1px_noise", "reverse", "right_angle", "double_speed", "weak_speed_change_10pct", "one_leg_only", "camera_cut"):
            xy = np.column_stack((50 + 200 * t, np.full(len(t), 100.0)))
            view = np.ones(len(t), dtype=bool)
            if scenario in ("reverse", "right_angle", "double_speed", "weak_speed_change_10pct"):
                velocity = {"reverse": [-200, 0], "right_angle": [0, 200], "double_speed": [400, 0],
                            "weak_speed_change_10pct": [220, 0]}[scenario]
                after = t > .84
                xy[after] = np.array([50 + 200 * .84, 100]) + (t[after] - .84)[:, None] * velocity
            if scenario == "straight_with_1px_noise":
                xy += np.random.default_rng(7613).normal(0, 1, xy.shape)
            xy[(t >= .6 - 1e-9) & (t < 1.04 - 1e-9)] = np.nan
            if scenario == "one_leg_only":
                visible = np.flatnonzero((t < .6) & np.isfinite(xy).all(axis=1))
                xy[visible[:-1]] = np.nan
            if scenario == "camera_cut":
                view[np.argmin(abs(t - .72))] = False
            events = wrist.rescue_events(t, xy, view, p, [], network_hit_scores=np.zeros(len(t)))
            checked = [dict(frame=e["frame"], original_event=e,
                            continuity=continuous_flight(t, xy, view, p, e["frame"], 0)) for e in events]
            rejected = [r["frame"] for r in checked if r["continuity"]["reject"]]
            if scenario.startswith("straight") or scenario == "weak_speed_change_10pct":
                assert events and len(rejected) == len(events), (fps, scenario, checked)
            else:
                assert not rejected, (fps, scenario, checked)
            result.append(dict(fps=fps, scenario=scenario,
                               ambiguous_contact_counterexample=scenario == "weak_speed_change_10pct",
                               original_count=len(events),
                               rejected_frames=rejected, proposals=checked))
    return result


def cached_observations(item):
    group, tag, _, cache, expected_source = item
    pose_path = ROOT / f"data/work/hit_wrist_probe/{tag}/wrist_pose.npz"
    with np.load(pose_path, allow_pickle=False) as archive:
        pose = {key: archive[key] for key in ("times", "xy", "quality", "height")}
        metadata = json.loads(str(archive["metadata"]))
    cue_dir = item[3] if group == "fuzhou" else ROOT / f"data/work/hit_v2_probe/{tag}"
    cue_path = cue_dir / "player_swing_cues.npz"
    with np.load(cue_path, allow_pickle=False) as cue:
        view = cue["main_view"].astype(bool)
        cue_hash = sha256(np.ascontiguousarray(cue["boxes_px"], dtype=np.float32).tobytes())
        cue_hash.update(np.ascontiguousarray(view).tobytes())
    assert metadata["video_sha256"] == expected_source
    assert metadata["pose_sha256"] == wrist.MODEL_SHA256
    assert metadata["player_cues_sha256"] == digest(cue_path)
    assert metadata["input_boxes_and_view_sha256"] == cue_hash.hexdigest()
    try:
        provenance = read(cache / "shuttle.json")
        t, xy, _ = read_shuttle(cache / "shuttle.csv")
    except (PermissionError, FileNotFoundError):
        cache = ROOT / f"data/work/hit_v2_probe/{tag}/shuttle"
        provenance = read(cache / "shuttle.json")
        t, xy, _ = read_shuttle(cache / "shuttle.csv")
    assert provenance["cache_key"]["video_sha256"] == expected_source
    assert digest(cache / "shuttle.csv") == provenance["output_sha256"]["shuttle.csv"]
    np.testing.assert_allclose(t, pose["times"], atol=.001, rtol=0)
    return t, xy, view, pose, dict(source_sha256=expected_source, track_sha256=digest(cache / "shuttle.csv"),
                                   wrist_cache_sha256=digest(pose_path), player_cues_sha256=digest(cue_path))


def development():
    archived = read(ROOT / "results/hit_detection/wrist-raw-development.json")
    baseline = {tag: clip for fold in archived["folds"].values() for tag, clip in fold["clips"].items()}
    records = []
    for item in clips():
        group, tag = item[:2]
        t, xy, view, pose, provenance = cached_observations(item)
        base = [dict(frame=f, time_s=float(t[f])) for f in baseline[tag]["baseline_frames"]]
        events = wrist.rescue_events(t, xy, view, pose, base)
        assert [e["frame"] for e in events] == baseline[tag]["production_frames"], tag
        signals, sides, _, peaks = wrist.wrist_motion(t, pose)
        gaps, distances = wrist.flight_evidence(t, xy, view, pose, signals, sides, peaks)
        selected = wrist.supported_peaks(peaks, gaps, sides, distances)
        diagnostic = {int(frame): continuous_flight(t, xy, view, pose, int(frame), int(np.argmax(sides[frame])))
                      for frame in selected}
        allowed = np.array([frame for frame in selected if not diagnostic[int(frame)]["reject"]], dtype=int)
        additions = wrist.separated_additions(t, [e["frame"] for e in base], allowed, sides[allowed].max(axis=1))
        retained = sorted([e["frame"] for e in base] + additions)
        records.append(dict(group=group, tag=tag, provenance=provenance, t=t,
                            baseline_frames=baseline[tag]["baseline_frames"], original_frames=[e["frame"] for e in events],
                            filtered_frames=retained, original_additions=baseline[tag]["flight_added"], additions=additions,
                            candidates=diagnostic))
        print(tag, "added", baseline[tag]["flight_added"], "->", additions, flush=True)
    # References are consulted only after all candidate and continuity inference.
    corrections = read(ROOT / "configs/hit-events/development-reference-corrections.json")
    for record in records:
        reviewed = reference(record["group"], record["tag"], corrections)[0]
        original = reference(record["group"], record["tag"])[0]
        t = record.pop("t")
        record["scores"] = {label: {mode: {f"{ms}ms": counts(t, ref, record[mode], ms / 1000).tolist()
                                          for ms in (50, 100)}
                                    for mode in ("original_frames", "filtered_frames")}
                            for label, ref in (("reviewed", reviewed), ("original", original))}
    assert next(r for r in records if r["tag"] == "3_18_17")["additions"] == [527]
    assert next(r for r in records if r["tag"] == "fuzhou_3_02_00")["additions"] == [222]
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "data/work/hit_wrist_continuity/probe.json")
    args = parser.parse_args()
    report = dict(policy=POLICY, synthetic=synthetic_cases(),
                  limitations="This is image-plane evidence, not proof of no physical contact. Small tangential contacts or 3D motion can leave an almost continuous 2D path. One missing or unreliable side must keep the proposal. Development clips were already used in model development; no claim of independent accuracy.",
                  protocol="Research only; no network probability threshold, no production mutation, no new six-video evaluation data. Cached baseline predictions and all observations are frozen before reading references.",
                  probe_lf_sha256=sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest(),
                  wrist_module_lf_sha256=sha256(Path(wrist.__file__).read_text(encoding="utf-8").encode()).hexdigest())
    if not args.synthetic_only:
        report["development"] = development()
        report["totals"] = {label: {mode: {f"{ms}ms": np.sum([r["scores"][label][mode][f"{ms}ms"]
                                             for r in report["development"]], axis=0).tolist() for ms in (50, 100)}
                                    for mode in ("original_frames", "filtered_frames")}
                            for label in ("reviewed", "original")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report.get("totals", {}), indent=2))


if __name__ == "__main__":
    main()
