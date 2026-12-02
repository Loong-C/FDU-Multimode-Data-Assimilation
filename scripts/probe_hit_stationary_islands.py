"""Research on exposed raw development clips; never reads BFMD test or legacy.

The original six-clip frozen report is an immutable baseline. All results here
are post-exposure development results, not a replacement independent test.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from badminton import hit_multimodal as visual, hit_rally_model as rally, hit_wrist as wrist
from badminton.hit_video import _main_view_contacts
from badminton.video_rally import read_shuttle
from scripts.evaluate_hit_native import score_clip
from scripts.probe_hit_multimodal import ROOT, clips, read, reference
from scripts.probe_hit_wrist import counts
from scripts.stage7_fetch_tracknet import digest


MODEL = ROOT / "results/hit_detection/rally_hit_raw.npz"
FROZEN = ROOT / "results/hit_detection/native-v2-first-unseen-clips.json"


def velocity_leg(t, xy, indices, frame):
    if len(indices) < 3:
        return None
    dt = t[indices] - t[frame]
    design = np.column_stack((np.ones(len(indices)), dt))
    fit = np.linalg.lstsq(design, xy[indices], rcond=None)[0]
    error = np.linalg.norm(xy[indices] - design @ fit, axis=1)
    return dict(position=fit[0], velocity=fit[1], rmse=float(np.sqrt(np.mean(error ** 2))))


def stationary_islands(t, xy, view, size, *, flight_xy=None):
    """Require a short stationary island enclosed by top exit and top re-entry.

    The same camera shot must show a rapid upward exit before the island and a
    downward re-entry from the top afterwards. A low held ball or net dwell
    alone is not enough. No inferred endpoint is manufactured from a missing leg.
    """
    w, h = size
    flight_xy = xy if flight_xy is None else flight_xy
    reliable = np.flatnonzero(np.isfinite(flight_xy).all(axis=1) & view)
    seen = np.flatnonzero(np.isfinite(xy).all(axis=1) & view)
    groups = np.split(seen, np.flatnonzero(np.diff(seen) > 1) + 1)
    removed = np.zeros(len(t), dtype=bool)
    evidence = []
    for index in range(1, len(groups) - 1):
        before, island, after = groups[index - 1:index + 2]
        if min(len(before), len(island), len(after)) < 3:
            continue
        duration = t[island[-1]] - t[island[0]]
        radius = np.max(np.linalg.norm(xy[island] - np.median(xy[island], axis=0), axis=1))
        if not (.05 <= duration <= .30 and radius <= .005 * w):
            continue
        earlier, later = reliable[reliable < island[0]], reliable[reliable > island[-1]]
        if min(len(earlier), len(later)) < 3:
            continue
        lo, hi = int(earlier[-1]), int(later[0])
        if not (.08 <= t[island[0]] - t[lo] <= 1.0 and .08 <= t[hi] - t[island[-1]] <= 2.0):
            continue
        if not view[lo:hi + 1].all() or t[hi] - t[lo] > 3.0:
            continue
        incoming = earlier[t[earlier] >= t[lo] - .120001]
        outgoing = later[t[later] <= t[hi] + .120001]
        left, right = velocity_leg(t, flight_xy, incoming, lo), velocity_leg(t, flight_xy, outgoing, hi)
        if left is None or right is None:
            continue
        center = np.median(xy[island], axis=0)
        compatible_high_flight = (flight_xy[lo, 1] <= .10 * h and flight_xy[hi, 1] <= .10 * h
            and left["velocity"][1] < -.5 * h and right["velocity"][1] > .5 * h
            and max(left["rmse"], right["rmse"]) <= .02 * h
            and abs(flight_xy[lo, 0] - flight_xy[hi, 0]) <= .15 * w
            and center[1] >= .25 * h)
        if compatible_high_flight:
            removed[island] = True
            evidence.append(dict(frames=island.tolist(), before_frames=incoming.tolist(), after_frames=outgoing.tolist(),
                                 center=center.tolist(), radius_px=float(radius), duration_s=float(duration),
                                 boundary_y_px=[float(flight_xy[lo, 1]), float(flight_xy[hi, 1])],
                                 boundary_vertical_velocity_px_s=[float(left["velocity"][1]), float(right["velocity"][1])]))
    return removed, evidence


def synthetic_checks():
    """Check broad structural controls without reference-frame exceptions."""
    results = []
    for fps in (25, 30, 60):
        for scale in (.5, 1., 2.):
            local = np.arange(round(3 * fps)) / fps
            first = (local >= .2 - 1e-9) & (local <= .3 + 1e-9)
            middle = (local >= .7 - 1e-9) & (local <= .8 + 1e-9)
            last = (local >= 1.8 - 1e-9) & (local <= 1.9 + 1e-9)
            for scenario in ("false_stationary_island", "held_ball", "low_net", "legitimate_high_apex",
                             "moving_middle", "camera_cut", "missing_left", "missing_right"):
                xy = np.full((len(local), 2), np.nan)
                xy[first] = np.column_stack((np.full(sum(first), 560.), 200 - 1800 * (local[first] - .2)))
                xy[middle] = [600, 400]
                xy[last] = np.column_stack((np.full(sum(last), 540.), 10 + 1200 * (local[last] - 1.8)))
                view = np.ones(len(local), dtype=bool)
                if scenario == "held_ball":
                    xy[first, 1] = 400
                elif scenario == "low_net":
                    xy[first, 1] += 300; xy[last, 1] += 300
                elif scenario == "legitimate_high_apex":
                    xy[middle, 1] = 20
                elif scenario == "moving_middle":
                    xy[middle, 0] += 300 * (local[middle] - .7)
                elif scenario == "camera_cut":
                    view[np.argmin(abs(local - .5))] = False
                elif scenario == "missing_left":
                    xy[first] = np.nan
                elif scenario == "missing_right":
                    xy[last] = np.nan
                xy *= scale
                for origin in (0., 10000.):
                    removed, _ = stationary_islands(local + origin, xy, view, (1280 * scale, 720 * scale))
                    expected = middle if scenario == "false_stationary_island" else np.zeros(len(local), dtype=bool)
                    np.testing.assert_array_equal(removed, expected)
                results.append(dict(fps=fps, scale=scale, scenario=scenario,
                                    removed_frames=np.flatnonzero(removed).tolist(), clock_origins=[0, 10000]))
    return results


def short_gap_lifts(t, xy, view, pose, events):
    """Explore weaker arm impulses only with two observed, nearby changing flights."""
    signals, sides, _, peaks = wrist.wrist_motion(t, pose)
    gaps, distances = wrist.flight_evidence(t, xy, view, pose, signals, sides, peaks)
    seen = np.flatnonzero(np.isfinite(xy).all(axis=1) & view)
    proposals, details = [], []
    for frame in peaks:
        side = int(np.argmax(sides[frame])); height = float(pose["height"][frame, side])
        if not (.08 <= gaps[frame] < .25 and sides[frame, side] >= 1.5
                and np.isfinite(distances[frame]).all() and max(distances[frame]) <= .35):
            continue
        legs = []
        for direction in (-1, 1):
            visible = seen[(seen - frame) * direction > 0]
            if not len(visible):
                break
            anchor = visible[-1] if direction < 0 else visible[0]
            leg = visible[abs(t[visible] - t[anchor]) <= .180001]
            legs.append(velocity_leg(t, xy, leg, frame))
        if len(legs) != 2 or any(leg is None for leg in legs):
            continue
        left, right = legs
        speed = [np.linalg.norm(leg["velocity"]) for leg in legs]
        angle = np.degrees(np.arccos(np.clip(left["velocity"] @ right["velocity"] / max(np.prod(speed), 1e-9), -1, 1)))
        gap = np.linalg.norm(left["position"] - right["position"]) / height
        accepted = angle >= 60 and gap <= .5 and min(speed) >= height
        details.append(dict(frame=int(frame), impulse=float(sides[frame, side]), gap_s=float(gaps[frame]),
                            distances=distances[frame].tolist(), direction_change_degrees=float(angle),
                            contact_projection_gap_body=float(gap), accepted=bool(accepted)))
        if accepted:
            proposals.append(int(frame))
    proposals = np.asarray(proposals, dtype=int)
    added = wrist.separated_additions(t, [e["frame"] for e in events], proposals, sides[proposals].max(axis=1))
    output = list(events)
    for frame in added:
        output.append(dict(frame=frame, time_s=float(t[frame]), peak_frame=frame, peak_time_s=float(t[frame]),
                           source="research_two_sided_short_gap_lift"))
    return sorted(output, key=lambda e: e["frame"]), details, added


def observations(cache, cue_cache, pose_path, source_sha):
    meta = read(cache / "shuttle.json")
    assert meta["cache_key"]["video_sha256"] == source_sha
    for name in ("shuttle.csv", "shuttle-heatmaps.npz"):
        assert digest(cache / name) == meta["output_sha256"][name]
    t, xy, _ = read_shuttle(cache / "shuttle.csv")
    with np.load(cue_cache / "player_swing_cues.npz") as archive:
        cues = {key: archive[key] for key in archive.files}
    with np.load(pose_path) as archive:
        pose = {key: archive[key] for key in ("times", "xy", "quality", "height")}
        pmeta = json.loads(str(archive["metadata"]))
    assert pmeta["video_sha256"] == source_sha
    assert pmeta["player_cues_sha256"] == digest(cue_cache / "player_swing_cues.npz")
    np.testing.assert_allclose(t, pose["times"], atol=.001, rtol=0)
    size = cues["image_size"]
    enhanced, _, _ = visual.enhance_shuttle_from_heatmaps(t, xy, cache / "shuttle-heatmaps.npz", size,
                                                        main_view=cues["main_view"], filter_stationary=False)
    return t, xy, enhanced, cues, pose


def panels():
    old = read(ROOT / "results/hit_detection/wrist-raw-development.json")
    old_rows = {tag: row for fold in old["folds"].values() for tag, row in fold["clips"].items()}
    for item in clips():
        group, tag, _, cache, source = item
        cue = cache if group == "fuzhou" else ROOT / f"data/work/hit_v2_probe/{tag}"
        try:
            (cache / "shuttle.csv").open("rb").close()
        except (PermissionError, FileNotFoundError):
            cache = ROOT / f"data/work/hit_v2_probe/{tag}/shuttle"
        yield dict(id=tag, group=group, cache=cache, cue_cache=cue,
                   pose_path=ROOT / f"data/work/hit_wrist_probe/{tag}/wrist_pose.npz",
                   source_sha=source, expected=old_rows[tag]["production_frames"])
    for tag, row in read(FROZEN)["clips"].items():
        source = row["prediction"]["video_sha256"]
        cache = ROOT / "data/work/hit_native_v2_frozen" / source
        yield dict(id=tag, group="new_exposed", cache=cache, cue_cache=cache,
                   pose_path=cache / "wrist_pose.npz", source_sha=source,
                   expected=[e["frame"] for e in row["prediction"]["events"]], frozen=row)


def run_panel(panel, model):
    t, raw, enhanced, cues, pose = observations(panel["cache"], panel["cue_cache"], panel["pose_path"], panel["source_sha"])
    view, size = cues["main_view"].astype(bool), cues["image_size"]
    baseline = _main_view_contacts(t, raw, enhanced, size, cues, model, "visual", pose)
    actual = [e["frame"] for e in baseline]
    assert actual == panel["expected"], (panel["id"], actual, panel["expected"])
    removed, island_evidence = stationary_islands(t, enhanced, view, size, flight_xy=raw)
    clean_raw, clean_enhanced = raw.copy(), enhanced.copy()
    clean_raw[removed] = np.nan; clean_enhanced[removed] = np.nan
    cleaned = _main_view_contacts(t, clean_raw, clean_enhanced, size, cues, model, "visual", pose)
    lifted, lift_details, additions = short_gap_lifts(t, clean_raw, view, pose, cleaned)
    lifted_only, _, lift_only_additions = short_gap_lifts(t, raw, view, pose, baseline)
    modes = dict(baseline=baseline, clean=cleaned, short_lift=lifted_only, clean_and_lift=lifted)
    output = dict(id=panel["id"], group=panel["group"], source_sha256=panel["source_sha"],
                  frames={name: [e["frame"] for e in events] for name, events in modes.items()},
                  removed_frames=np.flatnonzero(removed).tolist(), island_evidence=island_evidence,
                  lift_candidates=lift_details, lift_additions=additions, lift_only_additions=lift_only_additions)
    if removed.any():
        changed = set(output["frames"]["baseline"]) ^ set(output["frames"]["clean"])
        changed.update(row["frame"] for row in lift_details)
        changed.update(e["peak_frame"] for e in baseline + cleaned if e["frame"] in changed)
        output["changed_frame_heads"] = {}
        for name, trajectory in (("baseline", enhanced), ("clean", clean_enhanced)):
            scores = {}
            for run in visual.main_view_runs(view):
                selected = sorted(frame for frame in changed if run.start <= frame < run.stop)
                if not selected:
                    continue
                heads = rally.score_track(t[run], trajectory[run], size, model)
                composite = rally.composite_scores(heads, bounce_weight=model["bounce_weight"],
                                                   live_weight=model["live_weight"], serve_boost=model["serve_boost"])
                for frame in selected:
                    local = frame - run.start
                    scores[frame] = {key: float(heads[key][local]) for key in ("p_hit", "p_live", "p_bounce")}
                    scores[frame]["composite"] = float(composite[local])
            output["changed_frame_heads"][name] = scores
    # Only now consult the held fixed evaluation references for each exposed panel.
    if panel["group"] == "new_exposed":
        template = panel["frozen"]["prediction"]
        output["scores"] = {name: score_clip(panel["frozen"]["reference"], dict(template, events=events), t)["scores"]
                            for name, events in modes.items()}
    else:
        corrections = read(ROOT / "configs/hit-events/development-reference-corrections.json")
        refs = reference(panel["group"], panel["id"], corrections)[0]
        original = reference(panel["group"], panel["id"])[0]
        output["scores"] = {name: {f"{ms}ms": dict(all_confirmed=dict(zip(("tp", "fp", "fn"),
                                                       map(int, counts(t, refs, output["frames"][name], ms / 1000)))))
                                  for ms in (50, 100)} for name in modes}
        output["original_scores"] = {name: {f"{ms}ms": counts(t, original, output["frames"][name], ms / 1000).tolist()
                                          for ms in (50, 100)} for name in modes}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", nargs="*")
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "data/work/hit_stationary_islands/probe.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    frozen_hash = digest(FROZEN)
    model = rally.load_model(MODEL, device="cpu")
    records = []
    for panel in ([] if args.synthetic_only else panels()):
        if args.clips and panel["id"] not in args.clips:
            continue
        record = run_panel(panel, model); records.append(record)
        print(record["id"], "island", record["removed_frames"], "lift", record["lift_additions"], flush=True)
    total = {mode: {f"{ms}ms": {key: sum(row["scores"][mode][f"{ms}ms"]["all_confirmed"][key] for row in records)
                               for key in ("tp", "fp", "fn")} for ms in (50, 100)}
             for mode in ("baseline", "clean", "short_lift", "clean_and_lift")}
    assert digest(FROZEN) == frozen_hash
    report = dict(protocol=__doc__, model_sha256=digest(MODEL), frozen_report_sha256=frozen_hash,
                  source_lf_sha256=sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest(),
                  production_modified=False, bfmd_test_used=False, legacy_opened=False,
                  limitations="The high-flight gate assumes a single shuttle in one unchanged camera shot; it conservatively abstains without both observed exit and re-entry. Fifteen exposed development clips and synthetic controls do not establish held-out safety. The short-gap wrist alternative adds no improvement once the island is removed and is not proposed for production here.",
                  synthetic_checks=synthetic_checks(), clips=records, totals=total)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(total, indent=2))


if __name__ == "__main__":
    main()
