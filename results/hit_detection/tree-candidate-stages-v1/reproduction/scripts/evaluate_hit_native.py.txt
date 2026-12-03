"""Score a frozen hit detector and reference manifest on the original decoded video clock."""

import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from filelock import FileLock
from scipy.optimize import linear_sum_assignment

from badminton.event_scores import match_times
from badminton.hit_video import predict_video
from badminton.reconstruct import ROOT, write_json
from badminton.video_rally import read_shuttle
from scripts.evaluate_hit_timing import metrics, summarize
from scripts.stage7_fetch_tracknet import digest
from scripts.stage75_real import text_digest


TOLERANCES = (50, 100)
SOURCE_FILES = (
    "badminton/event_scores.py",
    "badminton/hit_arm_fusion.py",
    "badminton/hit_arm_motion.py",
    "badminton/hit_detector.py",
    "badminton/hit_flight.py",
    "badminton/hit_kinematics.py",
    "badminton/hit_multimodal.py",
    "badminton/hit_rally_model.py",
    "badminton/hit_tcn.py",
    "badminton/hit_timing.py",
    "badminton/hit_temporal_calibration.py",
    "badminton/hit_trajectory_fusion.py",
    "badminton/hit_trajectory_package.py",
    "badminton/hit_tree_package.py",
    "badminton/hit_tree_residual.py",
    "badminton/hit_video.py",
    "badminton/hit_wrist.py",
    "badminton/reconstruct.py",
    "badminton/video_players.py",
    "badminton/video_rally.py",
    "badminton/video_shuttle.py",
    "results/hit_detection/raw-timing-calibration.json",
    "scripts/evaluate_hit_native.py",
    "scripts/evaluate_hit_timing.py",
    "scripts/stage7_fetch_tracknet.py",
    "scripts/stage75_real.py",
)


def code_provenance():
    files = {name: text_digest(ROOT / name) for name in SOURCE_FILES}
    payload = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return dict(source_lf_sha256=files, code_sha256=hashlib.sha256(payload).hexdigest())


def frame_index(value, count):
    if type(value) is not int or not 0 <= value < count:
        raise ValueError(f"Invalid zero-based decoded frame {value!r} for {count} source frames")
    return value


def frame_range(row, count):
    if "range_inclusive" in row:
        lo, hi = row["range_inclusive"]
    elif "start_frame" in row:
        lo, hi = row["start_frame"], row["end_frame_exclusive"] - 1
    else:
        lo = hi = row["frame"]
    if frame_index(lo, count) > frame_index(hi, count):
        raise ValueError(f"Empty or reversed annotation {row!r}")
    return lo, hi


def reference_frames(clip):
    count = clip["decoded_frames"]
    if type(count) is not int or count < 1 or not np.isfinite(clip["fps"]) or clip["fps"] <= 0:
        raise ValueError(f"Invalid frame count or FPS for {clip['id']}")
    points = [frame_index(hit["frame"], count) for hit in clip["contacts"]]
    if points != sorted(set(points)):
        raise ValueError("Point references must be distinct and in chronological order")
    for hit in clip["contacts"]:
        lo, hi = frame_range(hit, count)
        if not lo <= hit["frame"] <= hi:
            raise ValueError("Point reference lies outside its own localization interval")
    intervals = [frame_range(hit, count) for hit in clip.get("interval_only_contacts", [])]
    ordered = sorted(intervals)
    if any(hi >= lo for (_, hi), (lo, _) in zip(ordered, ordered[1:])) or any(
        lo <= f <= hi for lo, hi in intervals for f in points
    ):
        raise ValueError("A confirmed contact is represented more than once in the reference")
    return points, intervals


def assign_intervals(intervals, times, event_times, unused, tolerance):
    """Maximize one-to-one interval matches, then minimize distance to the closed intervals."""
    if not intervals or not unused:
        return {}
    bounds = times[np.asarray(intervals, dtype=int)]
    candidates = event_times[unused]
    distance = np.maximum(0, np.maximum(bounds[:, :1] - candidates, candidates - bounds[:, 1:]))
    # Every eligible assignment together costs less than one unmatched interval.
    unmatched = 1 + (len(intervals) + 1) * tolerance
    costs = np.where(distance <= tolerance + 1e-12, distance, 2 * unmatched)
    dummy = np.full((len(intervals), len(intervals)), unmatched)
    rows, cols = linear_sum_assignment(np.column_stack((costs, dummy)))
    return {int(i): unused[int(j)] for i, j in zip(rows, cols) if j < len(unused)}


def counts(tp, fp, fn):
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        exact=fp == 0 and fn == 0,
    )


def score_clip(clip, prediction, times):
    times = np.asarray(times, dtype=float)
    n = clip["decoded_frames"]
    if (
        times.shape != (n,)
        or not np.isfinite(times).all()
        or times[0] != 0
        or np.any(np.diff(times) <= 0)
        or prediction["source_frames"] != n
        or prediction["frame_index_origin"] != 0
        or not np.isclose(prediction["fps"], clip["fps"], rtol=1e-5, atol=1e-6)
    ):
        raise ValueError(f"Decoded source clock differs from manifest for {clip['id']}")
    point_frames, intervals = reference_frames(clip)
    event_frames = [frame_index(e["frame"], n) for e in prediction["events"]]
    event_times = np.asarray([e["time_s"] for e in prediction["events"]], dtype=float)
    if event_frames != sorted(set(event_frames)) or not np.array_equal(
        event_times, times[np.asarray(event_frames, dtype=int)]
    ):
        raise ValueError("Expected distinct ordered predictions on the native source clock")
    ref_times = times[np.asarray(point_frames, dtype=int)]
    point_scores = metrics(ref_times, event_times, [])
    scores = {}
    for ms in TOLERANCES:
        key = f"{ms}ms"
        pairs = match_times(ref_times, event_times, ms / 1000)
        point_used = {j for _, j in pairs}
        point_found = {i for i, _ in pairs}
        remaining = [j for j in range(len(event_times)) if j not in point_used]
        claimed = assign_intervals(intervals, times, event_times, remaining, ms / 1000)
        extra = [event_frames[j] for j in remaining if j not in claimed.values()]
        hit, found = len(pairs), len(claimed)
        scores[key] = dict(
            tp=hit,
            fp=len(extra),
            fn=len(ref_times) - hit,
            mae_ms=point_scores[key]["mae_ms"],
            bias_ms=point_scores[key]["bias_ms"],
            point_matches=[
                dict(
                    reference_frame=point_frames[i],
                    detected_frame=event_frames[j],
                    error_ms=float((event_times[j] - ref_times[i]) * 1000),
                )
                for i, j in pairs
            ],
            missed_point_frames=[f for i, f in enumerate(point_frames) if i not in point_found],
            interval_only_found=found,
            interval_only_total=len(intervals),
            interval_only_missed=len(intervals) - found,
            interval_matches=[
                dict(range_inclusive=list(intervals[i]), detected_frame=event_frames[j])
                for i, j in sorted(claimed.items())
            ],
            missed_intervals=[list(pair) for i, pair in enumerate(intervals) if i not in claimed],
            extra_detected_frames=extra,
            all_confirmed=counts(hit + found, len(extra), len(ref_times) + len(intervals) - hit - found),
        )

    windows = {}
    for field in ("confirmed_no_contact_windows", "uncertain_contacts", "uncertain_windows", "uncertain"):
        if field not in clip:
            continue
        windows[field] = []
        for row in clip[field]:
            lo, hi = frame_range(row, n)
            inside = [f for f in event_frames if lo <= f <= hi]
            windows[field].append(
                dict(
                    reference=row,
                    detected_frames=inside,
                    false_positive_frames={
                        key: [f for f in inside if f in score["extra_detected_frames"]]
                        for key, score in scores.items()
                    },
                )
            )
    clock = dict(
        first_time_s=float(times[0]),
        last_time_s=float(times[-1]),
        little_endian_float64_seconds_sha256=hashlib.sha256(times.astype("<f8").tobytes()).hexdigest(),
    )
    return dict(
        reference=clip, prediction=prediction, native_clock=clock, scores=scores, reviewed_windows=windows
    )


def aggregate(clips):
    totals = {}
    for ms in TOLERANCES:
        key = f"{ms}ms"
        point = summarize(clips, "scores", key)
        found, total = point["interval_only_found"], point["interval_only_total"]
        totals[key] = dict(
            all_confirmed=counts(point["tp"] + found, point["fp"], point["fn"] + total - found),
            point_timing=point,
            interval_only=dict(found=found, missed=total - found, total=total),
            exact_clips=point["exact_clips"],
            total_clips=len(clips),
        )
    return totals


def read_clock(cache, prediction):
    with FileLock(str(cache / ".shuttle.lock"), timeout=600):
        csv = cache / "shuttle.csv"
        if digest(csv) != prediction["shuttle_csv_sha256"]:
            raise ValueError("Native clock cache changed after prediction")
        times, _, _ = read_shuttle(csv)
    return times


def evaluate(args):
    code = code_provenance()
    if args.expect_code_sha256 and args.expect_code_sha256 != code["code_sha256"]:
        raise ValueError("Evaluator or detector code differs from the frozen selection")
    manifest_bytes = args.manifest.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest_lf_sha = hashlib.sha256(manifest_bytes.replace(b"\r\n", b"\n")).hexdigest()
    if args.expect_manifest_sha256 not in (manifest_sha, manifest_lf_sha):
        raise ValueError("Manifest differs from its frozen SHA256")
    if digest(args.model) != args.expect_model_sha256:
        raise ValueError("Model differs from its frozen SHA256")
    residuals = {}
    for name in ("arm", "fusion", "tree"):
        path = getattr(args, name + "_model", None)
        expected = getattr(args, "expect_" + name + "_model_sha256", None)
        if (path is None) != (expected is None):
            raise ValueError(f"Supply both --{name}-model and --expect-{name}-model-sha256")
        if path is not None:
            path = Path(path)
            if digest(path) != expected:
                raise ValueError(f"{name.capitalize()} model differs from its frozen SHA256")
            residuals[name] = (path, expected)
    if "arm" in residuals and "fusion" in residuals:
        raise ValueError("Choose either an arm model or a trajectory fusion model")
    if "tree" in residuals and "fusion" not in residuals:
        raise ValueError("Event-tree evaluation requires its bound trajectory fusion model")
    if residuals and args.mode != "pose":
        raise ValueError("Learned fusion evaluation requires mode='pose'")
    manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
    clips = manifest["clips"]
    if not clips or len({c["id"] for c in clips}) != len(clips):
        raise ValueError("Manifest must contain distinct clip IDs")
    if len({c["video_sha256"] for c in clips}) != len(clips):
        raise ValueError("Manifest contains duplicate source videos")
    protected = {args.manifest.resolve(), args.model.resolve()}
    protected.update(path.resolve() for path, _ in residuals.values())
    for clip in clips:
        reference_frames(clip)
        video = ROOT / clip["video"]
        protected.add(video.resolve())
        if digest(video) != clip["video_sha256"]:
            raise ValueError(f"Source video differs from its frozen SHA256 for {clip['id']}")
        capture = cv2.VideoCapture(str(video))
        try:
            if not capture.isOpened() or not np.isclose(
                capture.get(cv2.CAP_PROP_FPS), clip["fps"], rtol=1e-5, atol=1e-6
            ):
                raise ValueError(f"Source FPS differs from the manifest for {clip['id']}")
        finally:
            capture.release()
    if args.output.suffix.lower() != ".json" or args.output.resolve() in protected:
        raise ValueError("Use a separate JSON output file")
    if any(
        args.output.resolve().is_relative_to((args.cache_root / c["video_sha256"]).resolve()) for c in clips
    ):
        raise ValueError("Evaluation output would overlap an input cache")
    git_revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    freeze = dict(
        **code,
        git_head=git_revision.stdout.strip() if git_revision.returncode == 0 else None,
        manifest=str(args.manifest),
        manifest_sha256=manifest_sha,
        manifest_lf_sha256=manifest_lf_sha,
        model=str(args.model),
        model_sha256=args.expect_model_sha256,
        mode=args.mode,
        timing="visual",
        expected_code_sha256=args.expect_code_sha256,
        expected_manifest_sha256=args.expect_manifest_sha256,
        device=args.device,
        python=platform.python_version(),
        opencv=cv2.__version__,
        libraries={name: version(name) for name in ("numpy", "scipy", "torch", "torchvision", "Pillow")},
        torch_num_threads=torch.get_num_threads(),
    )
    for name, (path, expected) in residuals.items():
        freeze[name + "_model"] = str(path)
        freeze[name + "_model_sha256"] = expected
    report = dict(
        freeze=freeze,
        clips={},
        scoring=(
            "Prioritize one-to-one point contacts. Match remaining peaks to confirmed intervals within the "
            "same closed tolerance. All-confirmed counts include missed intervals. MAE and bias use point "
            "references only. Uncertain observations are listed and grant no prediction credit."
        ),
    )
    with TemporaryDirectory() as work:
        for clip in clips:
            cache = args.cache_root / clip["video_sha256"]
            prediction = predict_video(
                ROOT / clip["video"],
                Path(work) / "hits.json",
                cache_dir=cache,
                mode=args.mode,
                model_path=args.model,
                device=args.device,
                timing="visual",
                **{name + "_model_path": path for name, (path, _) in residuals.items()},
            )
            if (
                prediction["video_sha256"] != clip["video_sha256"]
                or prediction["temporal_model_sha256"] != args.expect_model_sha256
                or prediction["mode"] != args.mode
                or prediction["timing"] != "visual"
            ):
                raise ValueError(f"Prediction provenance differs from freeze for {clip['id']}")
            for name, (_, expected) in residuals.items():
                key = {"fusion": "trajectory_fusion", "arm": "arm_fusion", "tree": "event_trees"}[name]
                binding = prediction.get(key, {})
                if (binding.get("model_sha256") != expected
                        or binding.get("base_model_sha256") != args.expect_model_sha256):
                    raise ValueError(f"{name.capitalize()} prediction provenance differs from freeze for {clip['id']}")
                if name == "tree" and binding.get("fusion_model_sha256") != residuals["fusion"][1]:
                    raise ValueError(f"Tree fusion binding differs from freeze for {clip['id']}")
            report["clips"][clip["id"]] = score_clip(clip, prediction, read_clock(cache, prediction))
    report["summary"] = aggregate(list(report["clips"].values()))
    groups = {}
    for scored in report["clips"].values():
        group = scored["reference"].get("evaluation_group", "unspecified")
        groups.setdefault(group, []).append(scored)
    report["summary_by_evaluation_group"] = {group: aggregate(rows) for group, rows in groups.items()}
    if (
        code_provenance() != code
        or args.manifest.read_bytes() != manifest_bytes
        or digest(args.model) != args.expect_model_sha256
        or any(digest(path) != expected for path, expected in residuals.values())
    ):
        raise ValueError("Frozen inputs changed during evaluation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        staged = Path(work) / "report.json"
        write_json(staged, report)
        staged.replace(args.output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--expect-manifest-sha256", required=True, help="Byte SHA256 or LF-normalized text SHA256"
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--expect-model-sha256", required=True)
    residuals = parser.add_mutually_exclusive_group()
    residuals.add_argument("--arm-model", type=Path, help="Optional arm residual; requires its expected SHA256 and --mode pose")
    residuals.add_argument("--fusion-model", type=Path, help="Optional trajectory fusion; requires its expected SHA256 and --mode pose")
    parser.add_argument("--tree-model", type=Path, help="Optional event trees; requires --fusion-model and its expected SHA256")
    parser.add_argument("--expect-arm-model-sha256")
    parser.add_argument("--expect-fusion-model-sha256")
    parser.add_argument("--expect-tree-model-sha256")
    parser.add_argument("--expect-code-sha256", help="Optional code_provenance()['code_sha256'] from the seal")
    parser.add_argument("--mode", choices=("track", "heatmap", "multimodal", "pose"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    report = evaluate(parser.parse_args())
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
