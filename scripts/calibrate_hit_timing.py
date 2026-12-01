"""Estimate a single raw-video timing offset on six specified historical clips."""

import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from badminton.event_scores import event_metrics


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/hit_detection"
MODEL_SHA256 = "530fd6b506ec2b833f07c60f3d03949e70c496689053e72bfc16eedee1582845"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def historical_clips():
    report = read(OUT / "historical.json")
    if report["model"]["weights_sha256"] != MODEL_SHA256:
        raise ValueError("Historical predictions do not use the frozen convolutional detector")
    stage75 = ROOT / "results/stage75/real"
    labels = read(stage75 / "per-rally.json")["deployment"]
    for tag in ("match1_1_01_00", "match1_1_02_00"):
        observations = read(stage75 / "observations" / f"{tag}-deployment.json")
        times = np.asarray(observations["times_s"])
        clip = report["historical"]["clips"]["deployment"][tag]
        if clip["source_sha256"] != observations["video_sha256"]:
            raise ValueError(f"Wrong observation clock for {tag}")
        yield "professional_match1", tag, clip["source_sha256"], labels[tag]["reference_hit_s"], times[clip["detected_frames"]]

    review = read(ROOT / "configs/hit-events/extra-review.json")
    review_pred = read(OUT / "raw.json")["match1_review"]
    if review_pred["model_sha256"] != MODEL_SHA256 or review_pred["video_sha256"] != review["video_sha256"]:
        raise ValueError("Wrong source clip or model in archived review predictions")
    # All 196 PTS in this particular reviewed clip were checked against this uniform clock.
    times = np.arange(review["decoded_frames"])/review["fps"]
    peaks = [e.get("peak_frame", e["frame"]) for e in review_pred["events"]]
    np.testing.assert_allclose(times[peaks], [e.get("peak_time_s", e["time_s"]) for e in review_pred["events"]],
                               rtol=0, atol=1.e-9)
    yield ("professional_match1", review["id"], review["video_sha256"],
           times[[e["frame"] for e in review["contacts"]]], times[peaks])

    tags = ("fuzhou_3_02_00", "fuzhou_3_07_05", "bangkok_1_05_02")
    clocks = defaultdict(list)
    with (ROOT / "results/stage7b/shuttle/detections.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["clip"] in tags:
                clock = clocks[row["clip"]]
                if int(row["frame"]) != len(clock):
                    raise ValueError(f"Nonconsecutive source frames in {row['clip']}")
                clock.append(float(row["t_s"]))
    reviewed = read(ROOT / "configs/stage7/real_events.json")
    bangkok = read(ROOT / "configs/stage7/video-extra-reference.json")
    for tag in tags:
        clip = report["transfer"]["clips"][tag]
        if clip["group"] != "video_review" or len(clocks[tag]) != clip["frames"]:
            raise ValueError(f"Wrong reference or clock for {tag}")
        times = np.asarray(clocks[tag])
        if tag == bangkok["rally"]:
            frames = bangkok["hit_frames"]
        else:
            frames = [f for f in reviewed[tag]["reference_hit_frames"] if f is not None]
        yield tag.split("_")[0], tag, clip["source_sha256"], times[frames], times[clip["detected_frames"]]


def calibrate():
    if sha256((OUT / "temporal_conv.npz").read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("The calibration is specific to the archived detector weights")
    per_match = defaultdict(list)
    clips = {}
    for match, tag, source_sha, reference, peaks in historical_clips():
        m = event_metrics(reference, peaks, tolerance_s=.1)
        errors = m["signed_error_s"]
        per_match[match].extend(errors)
        clips[tag] = dict(match=match, video_sha256=source_sha, reference_hits=len(reference),
                          uncorrected_peaks=len(peaks), matched_hits=len(errors), peak_minus_reference_s=errors)
    if set(per_match) != {"professional_match1", "fuzhou", "bangkok"} or any(not x for x in per_match.values()):
        raise ValueError("The fixed calibration panel requires matched events from three matches")
    medians = {k: float(np.median(v)) for k, v in per_match.items()}
    bias = float(np.median(list(medians.values())))
    return dict(model_sha256=MODEL_SHA256, tolerance_s=.1, matching="Ordered one-to-one on uncorrected peaks",
                estimator="Median of three match medians of signed (peak PTS - reference PTS), in seconds",
                matched_hits=sum(map(len, per_match.values())), match_median_signed_bias_s=medians,
                signed_bias_s=bias, offset_s=-bias, clips=clips)


if __name__ == "__main__":
    output = OUT / "raw-timing-calibration.json"
    report = calibrate()
    output.write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    print(f"{report['matched_hits']} matched hits; additive offset {report['offset_s']:.9f} s")
    print(sha256(output.read_bytes()).hexdigest(), output)
