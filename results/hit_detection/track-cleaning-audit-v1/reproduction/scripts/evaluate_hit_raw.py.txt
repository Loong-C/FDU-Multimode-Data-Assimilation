"""Evaluate the public MP4 entry point on Fuzhou and independently reviewed broadcast clips."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from badminton.event_scores import event_metrics
from badminton.hit_video import DEFAULT_MODEL, predict_video
from badminton.reconstruct import ROOT, write_json
from badminton.video_rally import read_shuttle
from scripts.fetch_tracknetv3 import MATCH4, fetch_members
from scripts.prepare_stage1 import build_events
from scripts.stage7_fetch_tracknet import digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def compare_pixel_clocks(cache, reference, checksum):
    """Compare independent human centres at five lags on exactly the same visible frames."""
    if digest(reference) != checksum:
        raise ValueError(f"Unexpected source annotation for {reference}")
    _, xy, _ = read_shuttle(cache / "shuttle.csv")
    centers = np.full_like(xy, np.nan)
    with reference.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            frame = int(row["Frame"])
            if 0 <= frame < len(xy) and int(row["Visibility"]):
                centers[frame] = [float(row["X"]), float(row["Y"])]
    lags = range(-2, 3)
    indices = np.arange(2, len(xy) - 2)
    valid = np.isfinite(xy[indices]).all(axis=1)
    for lag in lags:
        valid &= np.isfinite(centers[indices + lag]).all(axis=1)
    indices = indices[valid]
    errors = {lag: float(np.median(np.linalg.norm(xy[indices] - centers[indices + lag], axis=1)))
              if len(indices) else None for lag in lags}
    return dict(reference_csv_sha256=checksum, common_frames=len(indices), median_distance_px_by_frame_lag=errors)


def evaluate(tag, video, cache, checksum, expected_frames, references, model, device, timing, windows=()):
    if digest(video) != checksum:
        raise ValueError(f"Unexpected source movie for {tag}")
    with TemporaryDirectory() as work:
        pred = predict_video(video, Path(work) / "hits.json", cache_dir=cache, device=device,
                             model_path=model, timing=timing)
    if pred["source_frames"] != expected_frames:
        raise ValueError(f"Unexpected number of decoded frames for {tag}")
    times, _, _ = read_shuttle(cache / "shuttle.csv")
    refs = times[references]
    predicted = [row["time_s"] for row in pred["events"]]
    event_frames = [row["frame"] for row in pred["events"]]
    if not np.array_equal(times[np.asarray(event_frames, dtype=int)], predicted):
        raise ValueError(f"Hit times do not correspond to original frames for {tag}")
    scores = {}
    for tolerance in (50, 100):
        m = event_metrics(refs, predicted, tolerance / 1000)
        ref_indices = {i for i, _ in m["matches"]}
        pred_indices = {j for _, j in m["matches"]}
        scores[f"{tolerance}ms"] = dict(tp=m["tp"], fp=m["fp"], fn=m["fn"], mae_ms=m["mae_ms"], bias_ms=m["bias_ms"],
                                      missed_reference_frames=[f for i, f in enumerate(references) if i not in ref_indices],
                                      extra_detected_frames=[f for j, f in enumerate(event_frames) if j not in pred_indices])
    return dict(video_sha256=checksum, frames=expected_frames, visible=pred["visible_shuttle_frames"],
                track_sha256=pred["shuttle_csv_sha256"], model_sha256=pred["temporal_model_sha256"],
                time_source=pred["time_source"], events=pred["events"], scores=scores,
                no_contact_windows=[dict(kind=w["kind"], start=w["start_frame"], stop=w["end_frame_exclusive"],
                                         detections=sum(w["start_frame"] <= f < w["end_frame_exclusive"]
                                                        for f in event_frames)) for w in windows])


def reviewed_clip(clip, cache, archive_prefix, args):
    video = ROOT / clip["video"]
    if args.fetch_review_video:
        fetch_members({f"{archive_prefix}/video/{video.name}": (video, clip["video_sha256"])})
    return evaluate(clip["id"], video, cache, clip["video_sha256"], clip["decoded_frames"],
                    [e["frame"] for e in clip["contacts"]], args.model, args.device, args.timing,
                    clip["confirmed_no_contact_windows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, type=Path)
    parser.add_argument("--expect-sha256", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--timing", choices=("peak", "visual"), default="peak")
    parser.add_argument("--fetch-review-video", action="store_true",
                        help="Fetch the independently reviewed source movies if missing")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if digest(args.model) != args.expect_sha256:
        raise ValueError("Weights differ from the frozen selection")
    raw = ROOT / "data/raw"
    cache = ROOT / "data/work/hit_detection"
    spec = read(ROOT / "configs/fuzhou2019.json")
    clips = {}
    for tag, info in spec["rallies"].items():
        source = raw / "shuttleset" / f"set{tag[0]}.csv"
        reference = build_events(spec["match"], tag, info, source, spec["fps"])
        frames = [r["frame_index"] for r in reference]
        video = raw / "tracknetv3/Professional/match4/video" / f"{tag}.mp4"
        clips[tag] = evaluate(tag, video, cache / f"fuzhou_{tag}", MATCH4[tag][0],
                              info["source_frames"], frames, args.model, args.device, args.timing)
        center_csv = raw / "tracknetv3/Professional/match4/csv" / f"{tag}_ball.csv"
        clips[tag]["pixel_clock_audit"] = compare_pixel_clocks(cache / f"fuzhou_{tag}", center_csv, MATCH4[tag][1])
    extra = read(ROOT / "configs/hit-events/extra-review.json")
    challenge = reviewed_clip(extra, cache / "review_1_02_01", "TrackNetV2/Professional/match1", args)
    supplement = read(ROOT / "configs/hit-events/extra-match.json")
    new_match = {clip["id"]: reviewed_clip(clip, cache / clip["id"], supplement["archive_prefix"], args)
                 for clip in supplement["clips"]}
    report = dict(timing=args.timing, fuzhou=clips, match1_review=challenge, tracknet_test_match1=new_match)
    filename = "raw.json" if args.timing == "peak" else "raw-visual.json"
    output_path = args.output or ROOT / "results/hit_detection" / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, report)
    for tag, clip in {**clips, extra["id"]: challenge, **new_match}.items():
        print(tag, clip["scores"]["100ms"])


if __name__ == "__main__":
    main()
