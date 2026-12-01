"""Locate racket contacts on the source clock of a local singles video."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np

from scripts.stage7_fetch_tracknet import DEFAULT_DIR, digest
from .hit_tcn import DEFAULT_MODEL, detect, load_model
from .hit_timing import DEFAULT_CALIBRATION, apply
from .video_rally import read_shuttle
from .video_shuttle import detect_shuttle


def predict_video(video, output, *, cache_dir=None, device="auto", model_path=DEFAULT_MODEL,
                  checkpoint_dir=DEFAULT_DIR, timing="visual"):
    video, output, model_path = Path(video), Path(output), Path(model_path)
    if output.suffix.lower() != ".json":
        raise ValueError("Choose a .json file for the hit predictions")
    if cache_dir is None:
        cache_dir = DEFAULT_DIR.parent.parent / "hit_detection" / digest(video)
    cache_dir = Path(cache_dir)
    if output.resolve() in {p.resolve() for p in (video, model_path, DEFAULT_CALIBRATION, cache_dir / "shuttle.json")}:
        raise ValueError("Choose an output file distinct from the input and detector metadata")

    model_sha = digest(model_path)
    calibration = None
    if timing == "visual":
        calibration = json.loads(DEFAULT_CALIBRATION.read_text(encoding="utf-8"))
        if calibration["model_sha256"] != model_sha:
            raise ValueError("The raw-video timing calibration belongs to a different contact model")
    elif timing != "peak":
        raise ValueError("Expected timing='peak' or 'visual'")
    model = load_model(model_path)
    meta = detect_shuttle(video, cache_dir, device=device, checkpoint_dir=checkpoint_dir)
    # An explicitly shared cache can be reused for another movie by a concurrent run.
    with FileLock(str(cache_dir / ".shuttle.lock"), timeout=600):
        track = cache_dir / "shuttle.csv"
        if digest(track) != meta["output_sha256"]["shuttle.csv"]:
            raise ValueError("Shuttle cache changed during inference. Use a separate cache directory.")
        times, xy, _ = read_shuttle(track)
    events = detect(times, xy, (meta["width"], meta["height"]), model=model)
    if calibration is not None:
        events = apply(times, xy, events, calibration["offset_s"])
    seen = int(np.isfinite(xy).all(axis=1).sum())
    if not seen:
        status = "no_visible_shuttle"
    elif not events:
        status = "no_hits_detected"
    else:
        status = "ok"
    report = dict(
        status=status, source=video.name, video_sha256=meta["cache_key"]["video_sha256"],
        time_source=meta["time_source"], frame_index_origin=0, fps=meta["fps"],
        source_frames=len(times), visible_shuttle_frames=seen, image_size=[meta["width"], meta["height"]],
        detector=meta["source"], shuttle_csv_sha256=meta["output_sha256"]["shuttle.csv"],
        temporal_model_sha256=model_sha, timing=timing, event_count=len(events), events=events,
    )
    if calibration is not None:
        report["timing_offset_s"] = calibration["offset_s"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        temp = Path(work) / "hits.json"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="Existing raw shuttle cache or a directory to populate")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--timing", choices=["peak", "visual"], default="visual",
                        help="Use timing calibrated on raw video (default) or the original model peaks")
    args = parser.parse_args()
    report = predict_video(args.video, args.output, cache_dir=args.cache_dir, device=args.device,
                           model_path=args.model, checkpoint_dir=args.checkpoint_dir, timing=args.timing)
    print(f"{report['status']} | {report['event_count']} hits | "
          f"{report['visible_shuttle_frames']}/{report['source_frames']} frames with shuttle | {args.output}")


if __name__ == "__main__":
    main()
