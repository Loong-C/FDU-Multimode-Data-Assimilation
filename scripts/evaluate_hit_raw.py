"""Run the public MP4 entry point on three complete Fuzhou rallies and a reviewed women's singles clip."""

import argparse
import json
from tempfile import TemporaryDirectory
from pathlib import Path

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


def evaluate(tag, video, cache, checksum, expected_frames, references, model, device, windows=()):
    if digest(video) != checksum:
        raise ValueError(f"Unexpected source movie for {tag}")
    with TemporaryDirectory() as work:
        pred = predict_video(video, Path(work) / "hits.json", cache_dir=cache, device=device, model_path=model)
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
        scores[f"{tolerance}ms"] = dict(tp=m["tp"], fp=m["fp"], fn=m["fn"], mae_ms=m["mae_ms"],
                                      missed_reference_frames=[f for i, f in enumerate(references) if i not in ref_indices],
                                      extra_detected_frames=[f for j, f in enumerate(event_frames) if j not in pred_indices])
    return dict(video_sha256=checksum, frames=expected_frames, visible=pred["visible_shuttle_frames"],
                track_sha256=pred["shuttle_csv_sha256"], model_sha256=pred["temporal_model_sha256"],
                time_source=pred["time_source"], events=pred["events"], scores=scores,
                no_contact_windows={w["kind"]: sum(w["start_frame"] <= f < w["end_frame_exclusive"]
                                                  for f in event_frames) for w in windows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, type=Path)
    parser.add_argument("--expect-sha256", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fetch-review-video", action="store_true",
                        help="Fetch the extra match1 source movie if missing")
    parser.add_argument("--output", type=Path, default=ROOT / "results/hit_detection/raw.json")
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
                              info["source_frames"], frames, args.model, args.device)
    extra = read(ROOT / "configs/hit-events/extra-review.json")
    extra_video = ROOT / extra["video"]
    if args.fetch_review_video and not extra_video.exists():
        fetch_members({"TrackNetV2/Professional/match1/video/1_02_01.mp4": (extra_video, extra["video_sha256"])})
    challenge = evaluate(extra["id"], extra_video, cache / "review_1_02_01", extra["video_sha256"],
                         extra["decoded_frames"], [e["frame"] for e in extra["contacts"]],
                         args.model, args.device, extra["confirmed_no_contact_windows"])
    report = dict(fuzhou=clips, match1_review=challenge)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    for tag, clip in list(clips.items()) + [(extra["id"], challenge)]:
        print(tag, clip["scores"]["100ms"])


if __name__ == "__main__":
    main()
