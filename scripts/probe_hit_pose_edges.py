"""Describe projected forearm proximity and wrist motion at previously opened crop edges."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from badminton import hit_multimodal as multi, hit_wrist
from badminton.event_scores import event_metrics
from badminton.video_rally import read_shuttle
from scripts.probe_hit_weak_visual import ROOT, flight_geometry, hand_witness
from scripts.stage7_fetch_tracknet import digest


def read(path):
    return json.loads(path.read_bytes())


def summarize_window(tag, clock, raw, pose, width, view, start, end, frames, extras, cohort):
    times = clock[start:end]
    per_event = []
    edge = 0.100000001
    for e in frames:
        left = clock[e] - times[0] <= edge
        right = times[-1] - clock[e] <= edge
        if not (left or right):
            continue
        row = dict(
            tag=tag,
            population=cohort,
            window=[start, end],
            frame=e,
            end="left" if left else "right",
            correct=e not in extras,
        )
        hands = []
        if view[e]:
            # Restrict all motion filters and both ball fits to this view and this window.
            run = next(r for r in multi.main_view_runs(view[start:end]) if r.start <= e - start < r.stop)
            lo, hi = start + run.start, start + run.stop
            t = clock[lo:hi]
            p = {k: v[lo:hi] for k, v in pose.items()}
            sig = hit_wrist.wrist_motion(t, p)[0]
            center = e - lo
            flight, _ = flight_geometry(t, raw[lo:hi], center, width)
            row["legs_at_event"] = [v is not None for v in flight["legs"]]
            for at in np.flatnonzero(np.abs(t - t[center]) <= 0.080001):
                _, positions = flight_geometry(t, raw[lo:hi], at, width)
                for side in (0, 1):
                    for hand in (0, 1):
                        h = hand_witness(p, sig, at, side, hand, positions)
                        if h:
                            hands.append(
                                dict(
                                    frame=int(at + lo),
                                    player=side,
                                    hand=hand,
                                    impulse=h["impulse"],
                                    distance=h["distance"],
                                )
                            )
        else:
            row["legs_at_event"] = [False, False]
        observed = [h for h in hands if "seen" in h["distance"]]
        distances = [min(h["distance"].values()) for h in hands if h["distance"]]
        row.update(
            hands_measured=len(hands),
            nearest_seen=min((h["distance"]["seen"] for h in observed), default=None),
            nearest_seen_or_extrapolated=min(distances, default=None),
            max_impulse=max((h["impulse"] for h in hands if h["impulse"] is not None), default=None),
        )
        for mode in ("seen", "seen_or_extrapolated"):
            near = []
            for h in hands:
                dist = h["distance"]
                val = dist.get("seen", np.inf) if mode == "seen" else min(dist.values(), default=np.inf)
                if val <= 0.50 and h["impulse"] is not None:
                    near.append((h["impulse"], val, h))
            if near:
                best = max(near, key=lambda v: v[0])
                row[mode + "_near_hand"] = dict(
                    impulse=best[0],
                    distance=best[1],
                    frame=best[2]["frame"],
                    player=best[2]["player"],
                    hand=best[2]["hand"],
                )
            else:
                row[mode + "_near_hand"] = None
        per_event.append(row)
    return per_event


def run():
    folder = ROOT / "results/hit_detection"
    files = dict(
        clips=folder / "promoted-frame12-training-clips.json",
        windows=folder / "promoted-frame12-camera-windows.json",
        caches=folder / "weak-visual-development.json",
    )
    native, windows, caches = (read(files[k]) for k in ("clips", "windows", "caches"))
    model = native["model_sha256"]
    assert model == "f489c3e1c0df201cdfaee6a7685da008f0f948ea13d5fc03fdf29536b5bf1d15"
    variants = windows["models"][model]["variants"]
    assert len(native["clips"]) == 15 and windows["windows"] == 102
    windows_by_tag = defaultdict(list)
    for variant in ("enhanced", "raw"):
        assert len(variants[variant]["rows"]) == 102
        for w in variants[variant]["rows"]:
            windows_by_tag[w["clip"]].append((variant, w))
    samples = []
    for case in caches["reproduction"]["cases"]:
        tag = case["tag"]
        c = native["clips"][tag]
        path = ROOT / case["cache"]
        checks = caches["clips"][tag]["cache_sha256"]
        cue, cp = multi.read_player_cue_cache(path, checks["video"])
        if (
            cp != checks["cues"]
            or digest(path / "wrist_pose.npz") != checks["pose"]
            or digest(path / "shuttle.csv") != checks["shuttle.csv"]
            or c["reference"]["video_sha256"] != checks["video"]
        ):
            raise ValueError(f"Source/cue identity mismatch for {tag}")
        with np.load(path / "wrist_pose.npz", allow_pickle=False) as f:
            pose = {k: f[k] for k in ("times", "xy", "quality", "height")}
        t, raw, _ = read_shuttle(path / "shuttle.csv")
        assert np.allclose(t, pose["times"], atol=0.001, rtol=0)
        raw[np.asarray(c["stationary_flight_filter"]["rejected_frames"], dtype=int)] = np.nan

        def describe(start, end, frames, extras, cohort):
            return summarize_window(
                tag, t, raw, pose, cue["image_size"][0], cue["main_view"], start, end, frames, extras, cohort
            )

        samples.extend(
            describe(0, len(t), c["frames"], c["scores"]["100ms"]["extra_detected_frames"], "whole")
        )
        for variant, w in windows_by_tag[tag]:
            start, end = w["window"]
            frames = [e["frame"] for e in w["events"]]
            refs = w["references"]
            assert all(start <= f < end for f in refs + frames)
            metrics = event_metrics(t[refs], t[np.array(frames, dtype=int)], 0.10)
            matched = {j for _, j in metrics["matches"]}
            split = describe(
                start, end, frames, [f for j, f in enumerate(frames) if j not in matched], "window_" + variant
            )
            counts = Counter((r["end"], r["correct"]) for r in split)
            for side in ("left", "right"):
                assert counts[side, True] == w["scores"]["100"][side + "_tp"]
                assert counts[side, False] == w["scores"]["100"][side + "_fp"]
            preceding = [ref["frame"] for ref in c["reference"]["contacts"] if ref["frame"] < start]
            for row in split:
                # Descriptive timing of previous strokes, after in-window matching has been fixed.
                row["previous_outside_reference"] = max(preceding, default=None)
                row["seconds_since_previous_outside_reference"] = (
                    float(t[row["frame"]] - t[max(preceding)]) if preceding else None
                )
            samples.extend(split)
    bins = defaultdict(lambda: Counter())
    for r in samples:
        label = f"{r['population']}/{r['end']}/{'TP' if r['correct'] else 'FP'}"
        bins[label]["events"] += 1
        for measure in ("max_impulse", "seen_near_hand", "seen_or_extrapolated_near_hand"):
            value = r[measure]
            if isinstance(value, dict):
                value = value["impulse"]
            bucket = (
                "missing"
                if value is None
                else ("<1", "1..2", "2..3", ">=3")[np.searchsorted((1, 2, 3), value, side="right")]
            )
            bins[label][f"{measure}/{bucket}"] += 1
    return dict(
        model_sha256=model,
        script_lf_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        source_artifacts={k: digest(p) for k, p in files.items()},
        totals=bins,
        samples=samples,
        protocol="All predictions within 100 ms of a true source/crop edge. Baseline frame12 published original policy. Whole clips use the archived 100 ms point+interval evaluation; 102 windows count in-window references only. A witness is any confident hand within +/-80 ms, with distance optionally limited to .50 player heights. Impulse = shoulder-relative speed + .035*acceleration + .08*forearm angular speed. Distinct bins at 1/2/3 are descriptive. The nearest point may be observed or extrapolated from >=3 in-window observations. Pose derivatives and shuttle estimates use only this contiguous main-view subset. Native cached pixel crops/full-source boxes were reused. No rule fit or production change.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "data/work/hit_pose_edges/frame12.json")
    a = p.parse_args()
    results = run()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(results["totals"]), flush=True)
