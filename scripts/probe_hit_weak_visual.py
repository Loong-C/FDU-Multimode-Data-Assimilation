"""Measure shuttle-flight and independent player evidence at subthreshold native peaks.

The known 15-clip selection is pinned to the camera/clean factorial. References are
used only by scoring, after cue extraction on every candidate in each full clip.
"""

import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import torch

from badminton import hit_multimodal as multi
from badminton import hit_rally_model as rally
from badminton import hit_wrist
from badminton.video_rally import read_shuttle
from scripts import evaluate_hit_native as evaluator
from scripts.stage7_fetch_tracknet import digest


ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "results/hit_detection/camera-stationary-development-factorial.json"
CASES = ROOT / "data/work/hit_camera_adaptation/evaluate_15/cases.json"
ARCHIVE = ROOT / "results/hit_detection/weak-visual-development.json"
FLOOR = 0.03


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def compact_reference(ref):
    result = {k: ref[k] for k in ("id", "video", "video_sha256", "decoded_frames", "fps")}
    result["contacts"] = [dict(frame=c["frame"]) for c in ref["contacts"]]
    if "interval_only_contacts" in ref:
        result["interval_only_contacts"] = [
            dict(range_inclusive=c["range_inclusive"]) for c in ref["interval_only_contacts"]
        ]
    return result


def compact_case(case):
    result = dict(
        tag=case["tag"], cohort=case["cohort"], cache=case["cache"], ref=compact_reference(case["ref"])
    )
    if "original" in case:
        result["original"] = compact_reference(case["original"])
    return result


def load_cases(prior):
    if CASES.is_file():
        if digest(CASES) != prior["selection_sha256"]:
            raise ValueError("The previously exposed 15-clip selection changed")
        return read(CASES)["rows"]
    archived = read(ARCHIVE)
    cases = archived["reproduction"]["cases"]
    if (
        archived["original_case_selection_sha256"] != prior["selection_sha256"]
        or canonical_digest(cases) != archived["reproduction"]["compact_cases_sha256"]
    ):
        raise ValueError("Archived development selection changed")
    return cases


def leg(t, xy, frame, direction):
    """Fit consecutive nearby raw observations without interpolating the contact."""
    age = direction * (t - t[frame])
    candidates = np.flatnonzero((age > 0) & (age <= 0.44) & np.isfinite(xy).all(axis=1))
    if direction < 0:
        candidates = candidates[::-1]
    if len(candidates) < 3:
        return None
    rows = candidates[age[candidates] <= age[candidates[0]] + 0.18001]
    jumps = np.flatnonzero(np.diff(age[rows]) > 0.121)
    if len(jumps):
        rows = rows[: jumps[0] + 1]
    if len(rows) < 3:
        return None
    dt = t[rows] - t[frame]
    design = np.column_stack([np.ones(len(rows)), dt])
    position, velocity = np.linalg.lstsq(design, xy[rows], rcond=None)[0]
    residual = np.linalg.norm(xy[rows] - design @ np.stack([position, velocity]), axis=1)
    return dict(
        position=position.tolist(),
        velocity=velocity.tolist(),
        rms=float(np.sqrt(np.mean(residual**2))),
        age=float(age[rows[0]]),
        first=int(min(rows)),
        last=int(max(rows)),
    )


def flight_geometry(t, xy, frame, width):
    legs = [leg(t, xy, frame, sign) for sign in (-1, 1)]
    seen = np.isfinite(xy[frame]).all()
    entry = dict(legs=legs, seen=bool(seen))
    positions = {name: np.asarray(v["position"]) for name, v in zip(("in", "out"), legs) if v}
    if seen:
        positions["seen"] = xy[frame]
    if all(legs):
        a, b = [np.asarray(v["velocity"]) / width for v in legs]
        u, v = map(np.linalg.norm, (a, b))
        entry.update(
            angle=float(np.degrees(np.arccos(np.clip(a @ b / max(u * v, 1.0e-8), -1, 1)))),
            jump=float(np.linalg.norm(a - b)),
            speeds=[float(u), float(v)],
            join=float(np.linalg.norm(positions["in"] - positions["out"]) / width),
            max_age=max(v["age"] for v in legs),
            max_rms=max(v["rms"] for v in legs) / width,
        )
    return entry, positions


def hand_witness(pose, signals, frame, side, hand, positions):
    idx = [hand + 2, hand + 4]
    if pose["quality"][frame, side, idx].min() < 0.5:
        return None
    elbow, wrist = pose["xy"][frame, side, idx]
    height = pose["height"][frame, side]
    if not (np.isfinite([elbow, wrist]).all() and np.isfinite(height) and height > 8):
        return None
    extension = 1.5 * (wrist - elbow)
    if extension @ extension < 1:
        return None
    distance = {}
    for name, pos in positions.items():
        fraction = np.clip((pos - wrist) @ extension / (extension @ extension), 0, 1)
        distance[name] = float(np.linalg.norm(pos - wrist - fraction * extension) / height)
    motion = signals[frame, side, hand]
    impulse = None if not np.isfinite(motion[:3]).all() else float(motion[:3] @ [1, 0.035, 0.08])
    # In an underhand reach the wrist can continue extending after its angular-speed peak.
    apex = extension_apex(pose, frame, side, hand)
    return dict(hand=hand, distance=distance, impulse=impulse, extension_followthrough=apex)


def extension_apex(pose, frame, side, hand):
    t = pose["times"]
    indices = np.flatnonzero((t >= t[frame]) & (t <= t[frame] + 0.16001))
    joints = [hand, hand + 4]
    valid = np.isfinite(pose["height"][indices, side]) & (
        pose["quality"][indices, side][:, joints].min(axis=1) >= 0.5
    )
    gaps = np.flatnonzero(~valid)
    if len(gaps):
        indices = indices[: gaps[0]]
    if len(indices) < 3:
        return None
    shoulder, wrist = np.moveaxis(pose["xy"][indices, side][:, joints], 1, 0)
    if not np.isfinite([shoulder, wrist]).all() or wrist[0, 1] <= shoulder[0, 1]:
        return None
    reach = np.linalg.norm(wrist - shoulder, axis=1) / np.maximum(16, pose["height"][indices, side])
    for i in range(1, len(reach) - 1):
        if reach[i] >= reach[i + 1] and reach[i] > reach[i - 1] and reach[i] - reach[0] >= 0.06:
            return dict(frame=int(indices[i]), delta_height=float(reach[i] - reach[0]))
    return None


def player_witness(cues, pose, signals, frame, side, positions):
    hands = [hand_witness(pose, signals, frame, side, hand, positions) for hand in range(2)]
    row = dict(side=side, hands=[h for h in hands if h], swing=float(cues["swing_z"][frame, side]))
    box = cues["boxes_px"][frame, side]
    conf = float(cues["player_conf"][frame, side])
    if np.isfinite(box).all() and conf > 0:
        l, top, r, bottom = box
        height = bottom - top
        if height > 8:
            # Distance to the upper-body area, measured in projected player heights.
            lo, hi = np.array([l, top]), np.array([r, top + 0.72 * height])
            row["box_dist"] = {
                key: float(np.linalg.norm(pos - np.clip(pos, lo, hi)) / height)
                for key, pos in positions.items()
            }
            row["box_conf"] = conf
    return row


def describe(t, raw, width, cues, pose, signals, frame):
    flight, positions = flight_geometry(t, raw, frame, width)
    return dict(
        frame=int(frame),
        flight=flight,
        players=[player_witness(cues, pose, signals, frame, side, positions) for side in range(2)],
    )


def extract(case, prior, model):
    cache = ROOT / case["cache"]
    meta = read(cache / "shuttle.json")
    size = (meta["width"], meta["height"])
    video_sha = prior["source_sha256"]
    if meta["cache_key"]["video_sha256"] != video_sha:
        raise ValueError("Source cache mismatch")
    cues, cue_sha = multi.read_player_cue_cache(cache, video_sha)
    pose_file = cache / "wrist_pose.npz"
    with np.load(pose_file, allow_pickle=False) as z:
        pose = {key: z[key] for key in ("times", "xy", "height", "quality")}
        pose_meta = json.loads(str(z["metadata"]))
    t, raw, _ = read_shuttle(cache / "shuttle.csv")
    if not np.allclose(t, pose["times"], atol=0.001, rtol=0):
        raise ValueError("Pose clock mismatch")
    hashes = {name: digest(cache / name) for name in ("shuttle.csv", "shuttle-heatmaps.npz")}
    if (
        any(hashes[k] != meta["output_sha256"][k] for k in hashes)
        or pose_meta["video_sha256"] != video_sha
        or pose_meta["player_cues_sha256"] != cue_sha
    ):
        raise ValueError("Evidence cache identity mismatch")
    enhanced, _, _, filt = multi.enhance_shuttle_from_heatmaps(
        t, raw, cache / "shuttle-heatmaps.npz", size, main_view=cues["main_view"], return_filter_info=True
    )
    raw[np.asarray(filt["rejected_frames"], dtype=int)] = np.nan
    baseline = prior["camera"]["frames"]
    options = {k: float(model[k]) for k in ("bounce_weight", "live_weight", "serve_boost")}
    candidates = []
    for run in multi.main_view_runs(cues["main_view"]):
        local_t = t[run]
        if len(local_t) < 3:
            continue
        heads = rally.score_track(local_t, enhanced[run], size, model)
        scores = rally.composite_scores(heads, **options)
        decoded = rally.decode_events(
            local_t,
            scores,
            heads,
            score_cutoff=FLOOR,
            separation_s=0.16,
            offset_gain=float(model["offset_gain"]),
        )
        decoded = rally.align_visual_contacts(local_t, heads["clean_seen"], decoded)
        local_pose = {k: v[run] for k, v in pose.items()}
        local_cues = {k: cues[k][run] for k in ("boxes_px", "swing_z", "player_conf")}
        signals = hit_wrist.wrist_motion(local_t, local_pose)[0]
        saved = {}
        for ev in decoded:
            f, peak = ev["frame"], ev["peak_frame"]
            support = []
            for at in np.flatnonzero(abs(local_t - local_t[f]) <= 0.08001):
                if at not in saved:
                    row = describe(local_t, raw[run], size[0], local_cues, local_pose, signals, at)
                    row["frame"] += run.start
                    for player in row["players"]:
                        for hand in player["hands"]:
                            if hand["extension_followthrough"]:
                                hand["extension_followthrough"]["frame"] += run.start
                    for v in row["flight"]["legs"]:
                        if v:
                            v["first"] += run.start
                            v["last"] += run.start
                    saved[at] = row
                support.append(saved[at])
            frame = int(f + run.start)
            nearest = min(
                (abs(t[frame] - t[b]) for b in baseline if run.start <= b < run.stop), default=100.0
            )
            candidates.append(
                dict(
                    frame=frame,
                    peak=int(peak + run.start),
                    score=ev["score"],
                    heads={k: float(heads[k][peak]) for k in ("p_hit", "p_live", "p_serve", "p_bounce")},
                    camera_run=[run.start, run.stop],
                    distance_to_baseline_s=float(nearest),
                    support=support,
                )
            )
    return dict(
        baseline=baseline,
        candidates=candidates,
        camera_runs=[[s.start, s.stop] for s in multi.main_view_runs(cues["main_view"])],
        hashes=dict(**hashes, cues=cue_sha, pose=digest(pose_file), video=video_sha),
    )


def support(e, factor=1.0):
    """Independently measure each cue. factor makes all evidence checks more or less strict."""
    center = next(a for a in e["support"] if a["frame"] == e["frame"])
    flight = center["flight"]
    turn = flight.get("angle", 0) >= 100 * factor
    fits = flight.get("max_rms", 1) <= 0.015 / factor and flight.get("join", 1) <= 0.06 / factor
    power = (
        turn
        and fits
        and flight["max_age"] <= 0.12 / factor
        and flight["seen"]
        and flight["jump"] >= 0.60 * factor
    )
    occluded = (
        turn and fits and not flight["seen"] and flight["max_age"] <= 0.4 and flight["jump"] >= 0.25 * factor
    )
    close = []
    active = []
    gap = []
    for a in e["support"]:
        for player in a["players"]:
            for hand in player["hands"]:
                dist = hand["distance"]
                impulse = hand["impulse"] or 0.0
                if dist.get("seen", 99) <= 0.5 / factor:
                    close.append(a["frame"])
                    if impulse >= 3 * factor and player["swing"] >= 0.75 * factor:
                        active.append((impulse, a["frame"], player["side"], hand["hand"]))
                # Extrapolated legs constrain only the region. The independent timing cue is wrist motion.
                if (
                    occluded
                    and player["swing"] >= 0.75 * factor
                    and impulse >= 3 * factor
                    and min(dist.get("in", 99), dist.get("out", 99)) <= 1.25 / factor
                ):
                    gap.append((impulse, a["frame"], player["side"], hand["hand"]))
    best = max(gap, default=None)
    apex = None
    if best:
        _, at, side, hand = best
        body = next(a for a in e["support"] if a["frame"] == at)["players"][side]
        apex = next(h for h in body["hands"] if h["hand"] == hand)["extension_followthrough"]
    return dict(
        angle_only=bool(turn),
        proximity_only=bool(close),
        power=bool(power),
        arm=max(active, default=None),
        occluded_arm=best,
        occluded_extension=apex,
    )


PROFILES = (
    "baseline",
    "lower_threshold",
    "angle_only",
    "proximity_only",
    "power",
    "arm",
    "occluded_arm",
    "fusion_direct",
    "fusion_native",
    "fusion",
    "fusion_extension",
)


def proposed(e, profile, floor=0.15, factor=1.0):
    if e["score"] < floor or e["distance_to_baseline_s"] < 0.18 - 1.0e-9 or profile == "baseline":
        return None
    cue = support(e, factor)
    f = e["frame"]
    if profile == "lower_threshold":
        return f
    if profile in ("angle_only", "proximity_only", "power", "arm"):
        return f if cue[profile] else None
    if profile.startswith("fusion") and (cue["power"] or cue["arm"]):
        return f
    if profile == "fusion_extension" and cue["occluded_arm"]:
        return cue["occluded_extension"]["frame"] if cue["occluded_extension"] else cue["occluded_arm"][1]
    if profile in ("occluded_arm", "fusion", "fusion_native") and cue["occluded_arm"]:
        return f if profile == "fusion_native" else cue["occluded_arm"][1]
    return None


def compact(score):
    fields = ("all_confirmed", "missed_point_frames", "missed_intervals", "extra_detected_frames")
    return {tol: {k: v[k] for k in fields} for tol, v in score["scores"].items()}


def run_policy(cases, evidence, clocks, profile, floor=0.15, factor=1.0, *, details=False):
    groups = {}
    clips = {}
    for case in cases:
        tag = case["tag"]
        c = evidence["clips"][tag]
        times = clocks[tag]
        frames = set(c["baseline"])
        for ev in sorted(c["candidates"], key=lambda e: -e["score"]):
            f = proposed(ev, profile, floor, factor)
            start, stop = ev["camera_run"]
            if f is not None and all(
                abs(times[f] - times[b]) >= 0.18 - 1.0e-9 for b in frames if start <= b < stop
            ):
                frames.add(f)
        frames = sorted(frames)
        pred = dict(
            frame_index_origin=0,
            source_frames=len(times),
            fps=case["ref"]["fps"],
            events=[dict(frame=f, time_s=times[f]) for f in frames],
        )
        row = evaluator.score_clip(case["ref"], pred, times)
        groups.setdefault(case["cohort"], []).append(row)
        if "original" in case:
            groups.setdefault("nine_original", []).append(evaluator.score_clip(case["original"], pred, times))
        if details:
            clips[tag] = dict(
                frames=frames, added=sorted(set(frames) - set(c["baseline"])), scores=compact(row)
            )
    scores = {
        g: {k: v["all_confirmed"] for k, v in evaluator.aggregate(rows).items()} for g, rows in groups.items()
    }
    return dict(groups=scores, clips=clips) if details else scores


def physical_match(case):
    parts = case["ref"]["video"].replace("\\", "/").split("/")
    return "/".join(parts[parts.index("raw") + 1 : -2])


def source_folds(cases, evidence, clocks):
    result = {}
    # A baseline tie-break avoids adopting an unsupported addition in a held-out source.
    # The set of rule families was itself devised after looking at exposed errors.
    profiles = ("baseline", "power", "arm", "occluded_arm", "fusion")
    for held in sorted({physical_match(c) for c in cases}):
        train = [c for c in cases if physical_match(c) != held]
        test = [c for c in cases if physical_match(c) == held]
        rankings = {}
        for label in profiles:
            groups = run_policy(train, evidence, clocks, label)
            counts = [v["100ms"] for k, v in groups.items() if k != "nine_original"]
            rankings[label] = [-sum(v["fp"] for v in counts), sum(v["tp"] for v in counts)]
        selected = max(profiles, key=lambda p: rankings[p])
        result[held] = dict(
            selected=selected, train_rankings=rankings, heldout=run_policy(test, evidence, clocks, selected)
        )
    return result


def classify_all(cases, evidence, clocks, baseline):
    matrix = defaultdict(lambda: defaultdict(Counter))
    events = {}
    for case in cases:
        tag = case["tag"]
        times = clocks[tag]
        miss = baseline["clips"][tag]["scores"]["100ms"]["missed_point_frames"]
        extras = baseline["clips"][tag]["scores"]["100ms"]["extra_detected_frames"]
        clip = evidence["clips"][tag]
        events[tag] = []
        for ev in clip["candidates"]:
            f = ev["frame"]
            cue = support(ev)
            if f in clip["baseline"]:
                klass = "accepted_extra" if f in extras else "accepted_true"
            elif ev["distance_to_baseline_s"] < 0.18 - 1.0e-9:
                klass = "suppressed_near_accepted"
            else:
                nearest = min(
                    (abs(times[a["frame"]] - times[m]) for a in ev["support"] for m in miss), default=100.0
                )
                klass = (
                    "weak_within_100ms_of_missed_point_somewhere_in_window"
                    if nearest <= 0.100001
                    else "weak_other"
                )
            passed = [k for k, v in cue.items() if v]
            events[tag].append(
                dict(
                    frame=f,
                    peak=ev["peak"],
                    score=ev["score"],
                    heads=ev["heads"],
                    klass=klass,
                    cues=cue,
                    fusion_frame=proposed(ev, "fusion"),
                    extension_frame=proposed(ev, "fusion_extension"),
                )
            )
            if ev["score"] >= 0.15:
                for group in ("all", physical_match(case)):
                    row = matrix[group][klass]
                    row["total"] += 1
                    row.update(passed)
                    if any(k in passed for k in ("power", "arm", "occluded_arm")):
                        row["fusion"] += 1
    return matrix, events


def extension_timing_check(cases, evidence, clocks, baseline):
    """Compare original, impulse and reach-apex timing on already matched RGB strokes."""
    groups = defaultdict(list)
    for case in cases:
        tag = case["tag"]
        times = clocks[tag]
        clip = evidence["clips"][tag]
        extras = baseline["clips"][tag]["scores"]["100ms"]["extra_detected_frames"]
        refs = [c["frame"] for c in case["ref"]["contacts"]]
        for ev in clip["candidates"]:
            f = ev["frame"]
            if f not in clip["baseline"] or f in extras:
                continue
            hits = [r for r in refs if abs(times[r] - times[f]) <= 0.100001]
            if len(hits) != 1:
                continue
            active = [
                (h["impulse"], a["frame"], h["extension_followthrough"]["frame"])
                for a in ev["support"]
                for p in a["players"]
                for h in p["hands"]
                if h["extension_followthrough"]
                and (h["impulse"] or 0) >= 3
                and p["swing"] >= 0.75
                and min(h["distance"].values(), default=100.0) <= 1.25
            ]
            if active:
                _, imp, apex = max(active)
                errors = [(times[i] - times[hits[0]]) * 1000 for i in (f, imp, apex)]
                groups[physical_match(case)].append(
                    dict(tag=tag, baseline=f, impulse=imp, apex=apex, ref=hits[0], error_ms=errors)
                )
    rows = [r for group in groups.values() for r in group]

    def metrics(rows):
        a = np.abs([r["error_ms"] for r in rows])
        return dict(
            n=len(rows),
            mae_ms=a.mean(axis=0).tolist(),
            within50=(a <= 50.001).sum(axis=0).tolist(),
            within100=(a <= 100.001).sum(axis=0).tolist(),
        )

    return dict(
        order=["baseline", "impulse", "extension"],
        all=metrics(rows),
        matches={k: metrics(v) for k, v in groups.items()},
        rows=rows,
    )


def evaluate(cases, evidence, report, evidence_path, archive):
    clocks = {r["tag"]: read_shuttle(ROOT / r["cache"] / "shuttle.csv")[0] for r in cases}
    models = {
        p: run_policy(cases, evidence, clocks, p, details=p in ("baseline", "fusion", "fusion_extension"))
        for p in PROFILES
    }
    stress = {
        f"{f:g}/{k:g}": run_policy(cases, evidence, clocks, "fusion", f, k)
        for f in (0.03, 0.10, 0.15, 0.25, 0.35, 0.40)
        for k in (0.8, 1.0, 1.2)
    }
    folds = source_folds(cases, evidence, clocks)
    matrix, events = classify_all(cases, evidence, clocks, models["baseline"])
    followthrough = extension_timing_check(cases, evidence, clocks, models["baseline"])
    unclaimed = {}
    left_boundaries = {}
    for case in cases:
        tag = case["tag"]
        clip = evidence["clips"][tag]
        unclaimed[tag] = [
            dict(
                frame=v["frame"],
                peak=v["peak"],
                score=v["score"],
                heads=v["heads"],
                cues=support(v),
                fusion=proposed(v, "fusion"),
            )
            for v in clip["candidates"]
            if v["distance_to_baseline_s"] >= 0.18 - 1.0e-9
        ]
        left_boundaries[tag] = []
        for start, stop in clip["camera_runs"]:
            for v in clip["candidates"]:
                if v["frame"] not in clip["baseline"] or not (start <= v["frame"] < stop):
                    continue
                if clocks[tag][v["frame"]] - clocks[tag][start] > 0.201:
                    continue
                row = next(a for a in v["support"] if a["frame"] == v["frame"])
                arm = [
                    (h["impulse"] or 0.0, a["frame"], p["side"], h["distance"].get("seen"))
                    for a in v["support"]
                    for p in a["players"]
                    for h in p["hands"]
                ]
                left_boundaries[tag].append(
                    dict(
                        start=start,
                        frame=v["frame"],
                        score=v["score"],
                        has_incoming=row["flight"]["legs"][0] is not None,
                        max_wrist=max(arm, key=lambda h: h[0], default=None),
                    )
                )
    result = dict(
        scope="15 previously exposed clips; post-hoc development hypotheses. No untouched source was scored.",
        cases_sha256=evidence["cases_sha256"],
        model_sha256=evidence["model_sha256"],
        feature_file=(
            str(evidence_path.relative_to(ROOT)) if evidence_path.is_relative_to(ROOT) else str(evidence_path)
        ),
        feature_sha256=digest(evidence_path),
        source_lf_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        candidate_floor=evidence["floor"],
        evaluation_floor=0.15,
        rules="Only additions >=180 ms from accepted events. Direct observations refer to cleaned raw TrackNet centers. "
        "Torso-compensated pixel change and pose use RGB separately from the trajectory network.",
        profiles=models,
        stress=stress,
        source_selection_stress=folds,
        candidate_matrix_at_015=matrix,
        all_candidate_decisions=events,
        extension_on_already_matched_underhand_examples=followthrough,
        all_unclaimed_candidates=unclaimed,
        left_boundaries=left_boundaries,
    )
    save(report, result)
    if archive is not None:
        export(archive, cases, evidence, result)
    for name, model in models.items():
        groups = model["groups"] if "groups" in model else model
        print(
            name,
            [
                (g, [(v["tp"], v["fp"], v["fn"]) for v in groups[g].values()])
                for g in ("nine_training", "six_exposed_development")
            ],
        )


def export(path, cases, evidence, result):
    compact = [compact_case(c) for c in cases]
    policies = result["profiles"]
    groups = {k: v.get("groups", v) for k, v in policies.items()}
    clips = {}
    independent = []
    for case in cases:
        tag = case["tag"]
        evs = evidence["clips"][tag]
        base = policies["baseline"]["clips"][tag]
        row = dict(
            cohort=case["cohort"],
            physical_match=physical_match(case),
            source_sha256=case["ref"]["video_sha256"],
            cache_sha256=evs["hashes"],
            base=base,
            with_impulse=policies["fusion"]["clips"][tag],
            with_extension=policies["fusion_extension"]["clips"][tag],
        )
        clips[tag] = row
        decisions = {v["frame"]: v for v in result["all_candidate_decisions"][tag]}
        for ev in evs["candidates"]:
            if ev["score"] >= 0.15 and ev["distance_to_baseline_s"] >= 0.18 - 1.0e-9:
                independent.append(
                    dict(
                        clip=tag,
                        distance_to_baseline_s=ev["distance_to_baseline_s"],
                        **decisions[ev["frame"]],
                        native_evidence=ev["support"],
                    )
                )
    payload = dict(
        scope=result["scope"],
        protocol="Current camera model and stationary-island cleanup, CPU, "
        "full native main-view shots. Candidate selection and features precede reference matching. "
        "Only additions to the archived detector, same-shot exclusion within 180 ms. "
        "Frozen references and intervals scored by evaluate_hit_native.",
        model_sha256=evidence["model_sha256"],
        original_case_selection_sha256=evidence["cases_sha256"],
        factorial_sha256=evidence["prior_sha256"],
        script_lf_sha256=result["source_lf_sha256"],
        reproduction=dict(
            command="python -m scripts.probe_hit_weak_visual --archive results/hit_detection/weak-visual-development.json",
            compact_cases_sha256=canonical_digest(compact),
            cases=compact,
        ),
        rules=dict(
            floor=0.15,
            production_cutoff=evidence["production_cutoff"],
            extraction_floor=FLOOR,
            angle_only_degrees=100,
            proximity_only_height=0.5,
            power="Observed central shuttle, angle >=100 deg, velocity jump >=0.60 image widths/s, "
            "two fit endpoints <=0.06 widths apart, rms <=0.015 widths, anchors <=0.12 s.",
            arm="Raw observed center <=0.50 heights from same hand's wrist-1.5 forearm extension, "
            "same hand impulse >=3 and side-specific RGB swing z >=0.75 within 80 ms.",
            occluded_arm="Center hidden, same two-fit residual limits, angle >=100 deg, jump "
            ">=0.25 widths/s, anchors <=0.40 s; side RGB swing z >=0.75 plus hand impulse "
            ">=3 within 80 ms and at least one leg <=1.25 body heights from extension.",
            extension="After an occluded-arm impulse below shoulder, first local shoulder-to-wrist "
            "extension maximum in 160 ms, with gain >=0.06 player heights; fallback is impulse frame.",
        ),
        limitations=[
            "Three post-hoc rule families, each recovering one known error on the same physical match. "
            "Leaving match4 out of rule selection leaves no positive weak example; the selector chooses baseline.",
            "Shuttle turn and its speed come from the same TrackNet centers that feed the temporal detector. "
            "Pose and upper-body RGB change do not use the shuttle, but share image, player crop and viewpoint.",
            "The long-gap trajectories are extrapolations. The winning 139 extremum is arm extension, "
            "not a detected racket-shuttle collision. Only one new long-gap example.",
            "The accepted false events 0 and 320 remain; the confirmed close-up interval [314,316] remains missed.",
            "The nine earlier clips participated in camera-model training, and all six exposed clips were examined.",
        ],
        ablations=groups,
        clips=clips,
        candidate_matrix_at_015=result["candidate_matrix_at_015"],
        separated_weak_candidates=independent,
        boundary_events=result["left_boundaries"],
        source_selection=result["source_selection_stress"],
        threshold_stress=result["stress"],
        underhand_timing_counterexample=result["extension_on_already_matched_underhand_examples"],
        full_search_summary=dict(
            total=sum(len(c["candidates"]) for c in evidence["clips"].values()),
            separated=sum(len(v) for v in result["all_unclaimed_candidates"].values()),
            feature_sha256=result["feature_sha256"],
        ),
    )
    if len(independent) != 11:
        raise ValueError("Archived run differs from the reviewed weak-candidate selection")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "data/work/hit_weak_visual/candidates.json")
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--report", type=Path, default=ROOT / "data/work/hit_weak_visual/scoring.json")
    p.add_argument(
        "--archive", type=Path, help="Write a human-readable, self-contained development comparison"
    )
    args = p.parse_args()
    prior = read(PRIOR)
    cases = load_cases(prior)
    if len(cases) != 15 or {r["tag"] for r in cases} != set(prior["clips"]):
        raise ValueError("Expected the exact paired development clips")
    path = ROOT / prior["models"]["camera"]["path"]
    if not path.is_file():
        path = ROOT / "results/hit_detection/rally_hit_camera.npz"
    if digest(path) != prior["models"]["camera"]["sha256"]:
        raise ValueError("Camera model changed")
    if args.score_only:
        evidence = read(args.output)
        if evidence["model_sha256"] != digest(path) or evidence["prior_sha256"] != digest(PRIOR):
            raise ValueError("Cached features belong to a different detector")
        evaluate(cases, evidence, args.report, args.output, args.archive)
        return
    torch.set_num_threads(2)
    model = rally.load_model(path, device="cpu")
    result = dict(
        model_sha256=digest(path),
        cases_sha256=prior["selection_sha256"],
        prior_sha256=digest(PRIOR),
        floor=FLOOR,
        production_cutoff=float(model["score_cutoff"]),
        clips={},
    )
    for case in cases:
        tag = case["tag"]
        result["clips"][tag] = extract(case, prior["clips"][tag], model)
        print(tag, len(result["clips"][tag]["candidates"]), flush=True)
    save(args.output, result)
    evaluate(cases, result, args.report, args.output, args.archive)


if __name__ == "__main__":
    main()
