"""Compare frozen hit detectors on the same source clips and event clocks as Stage 7.5."""

import argparse
import csv
from collections import defaultdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from badminton.event_scores import event_metrics
from badminton.reconstruct import ROOT, write_json
from scripts.stage75_real import OUT, PROTOCOL, output_file, text_digest


HISTORICAL = ROOT / "results/hit_detection/historical.json"
STAGE7B = ROOT / "results/stage7b"
TOLERANCES = {"100ms": .1, "50ms": .05}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_inputs(tag, mode, seal, bfmd):
    path = output_file(tag, mode)
    if text_digest(path) != seal[path.relative_to(ROOT).as_posix()]:
        raise ValueError(f"Stage 7.5 observation digest mismatch: {path}")
    obs = read(path)
    times = np.asarray(obs["times_s"], dtype=float)
    uv = np.asarray(obs["uv"], dtype=float)
    fit = np.asarray(obs["fit_mask"], dtype=bool)
    view = np.asarray(obs["view_mask"], dtype=bool)
    expected = view & (np.arange(len(times)) % 4 != 2) if mode == "holdout" else view
    if not np.array_equal(fit, expected) or np.isfinite(uv[~fit]).any():
        raise ValueError(f"Inconsistent mask in {tag}/{mode}")
    if obs["camera"]:
        size = obs["camera"]["image_size"]
    else:
        info = bfmd[tag]
        if info["sha256"] != obs["video_sha256"]:
            raise ValueError(f"Video identity mismatch for {tag}")
        size = [info["width"], info["height"]]
    return times, uv, size, obs["video_sha256"]


def scores(reference, predictions, terminal, complete):
    reports = {}
    for name, tolerance in TOLERANCES.items():
        metric = event_metrics(reference, predictions, tolerance)
        matched = {j for _, j in metric["matches"]}
        extra = [t for j, t in enumerate(predictions) if j not in matched]
        # Stage 7.5 phase annotation uses a fixed 100 ms buffer at the serve and end.
        before = int(sum(t < reference[0] - .100000000001 for t in extra)) if complete else None
        after = int(sum(t > terminal + .100000000001 for t in extra))
        tp, fp, fn = (metric[key] for key in ("tp", "fp", "fn"))
        reports[name] = dict(
            tp=tp, fp=fp, fn=fn, precision=metric["precision"], recall=metric["recall"],
            f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None, timing_mae_ms=metric["mae_ms"],
            fp_before_serve=before, fp_after_terminal=after, fp_other=fp-(before or 0)-after,
        )
    return reports


def aggregate(clips):
    methods = clips[0]["scores"]
    result = {}
    for method in methods:
        by_tolerance = {}
        for tolerance in TOLERANCES:
            items = [clip["scores"][method][tolerance] for clip in clips]
            tp, fp, fn = (sum(s[k] for s in items) for k in ("tp", "fp", "fn"))
            before = [s["fp_before_serve"] for s in items if s["fp_before_serve"] is not None]
            exact = [s["fp"] == s["fn"] == 0 for s in items]
            captured = [ok for ok, clip in zip(exact, clips) if clip["source_complete"]]
            by_tolerance[tolerance] = dict(
                tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                timing_mae_ms=sum((s["timing_mae_ms"] or 0)*s["tp"] for s in items)/tp if tp else None,
                mean_absolute_count_error=sum(abs(s["fp"]-s["fn"]) for s in items)/len(items),
                fp_before_serve=sum(before) if before else None, clips_with_observed_serve=len(before),
                fp_after_terminal=sum(s["fp_after_terminal"] for s in items), fp_other=sum(s["fp_other"] for s in items),
                clips=len(items), clips_with_every_timed_hit_and_no_extra=sum(exact),
                complete_clips=len(captured), complete_clips_with_every_hit_and_no_extra=sum(captured),
            )
        result[method] = by_tolerance
    return result


def historical(detector):
    protocol = read(PROTOCOL)
    seal = read(OUT / "seal.json")["sha256"]
    reference = read(OUT / "per-rally.json")
    bfmd = read(ROOT / "results/stage7c/reference/alignment.json")["clips"]
    clips, groups = {}, {}
    for mode in protocol["modes"]:
        clips[mode] = {}
        for tag, info in protocol["rallies"].items():
            times, uv, size, source_hash = frozen_inputs(tag, mode, seal, bfmd)
            events = detector(times, uv, size) if detector else None
            ref = reference[mode][tag]
            if len(times) != ref["source_frames"] or info["group"] != ref["group"]:
                raise ValueError(f"Wrong reference panel for {tag}/{mode}")
            truth = ref["reference_hit_s"]
            end, complete = ref["reference_terminal"]["time_s"], ref["source_complete"]
            methods = {}
            for label, arm in (("stage7", "stage7"), ("stage75", "audio")):
                path = output_file(tag, mode, arm)
                if text_digest(path) != seal[path.relative_to(ROOT).as_posix()]:
                    raise ValueError(f"Stage 7.5 prediction digest mismatch: {path}")
                measures = scores(truth, read(path)["selected_event_times_s"], end, complete)
                old = ref["methods"][arm]["events"]
                if any(measures["100ms"][k] != old[k] for k in ("tp", "fp", "fn")) or measures["50ms"]["tp"] != old["tp_50ms"]:
                    raise ValueError(f"Archived baseline mismatch for {tag}/{mode}/{arm}")
                methods[label] = measures
            clip = dict(group=info["group"], source_sha256=source_hash, frames=len(times),
                        visible_frames=int(np.isfinite(uv).all(axis=1).sum()), reference_hits=len(truth),
                        source_complete=complete, source_splices=ref["source_splices"], scores=methods)
            if events is not None:
                methods["temporal"] = scores(truth, [e["time_s"] for e in events], end, complete)
                clip["detected_frames"] = [int(e["frame"]) for e in events]
            clips[mode][tag] = clip
        groups[mode] = {
            group: aggregate([clip for clip in clips[mode].values() if clip["group"] == group])
            for group in ("independent", "diagnostic")
        }
    return dict(groups=groups, clips=clips)


def transfer(detector):
    """All four additional labeled clips, raw unmasked all-frame inference."""
    labels = read(ROOT / "configs/stage7/real_events.json")
    extra = read(ROOT / "configs/stage7/video-extra-reference.json")
    tags = ["fuzhou_3_02_00", "fuzhou_3_07_05", "bangkok_1_02_00", extra["rally"]]
    rows = defaultdict(list)
    with (STAGE7B / "shuttle/detections.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["clip"] in tags:
                rows[row["clip"]].append(row)
    clips = {}
    provenance = read(STAGE7B / "shuttle/validation.json")["rallies"]
    for tag in tags:
        info = extra if tag == extra["rally"] else labels[tag]
        series = rows[tag]
        if [int(r["frame"]) for r in series] != list(range(info["frames"])):
            raise ValueError(f"Missing or reordered raw detector rows for {tag}")
        size = read(STAGE7B / "camera" / f"{tag}.json")["camera"]["image_size"]
        times = np.array([float(r["t_s"]) for r in series])
        xy = np.array([[float(r[k]) if r[k] else np.nan for k in ("u_px", "v_px")] for r in series])
        events = detector(times, xy, size)
        complete = not tag.startswith("fuzhou")
        if tag == extra["rally"]:
            frames, end, group = info["hit_frames"], info["terminal_frame"], "video_review"
        elif complete:
            frames, end, group = info["contact_frames"], info["terminal"]["frame"], "assisted_clock"
        else:
            frames = [f for f in info["reference_hit_frames"] if f is not None]
            end, group = info["terminal"]["frame"], "video_review"
        truth = np.array(frames) / info["fps"]
        clips[tag] = dict(group=group, frames=len(series), visible_frames=int(np.isfinite(xy).all(axis=1).sum()),
                          reference_hits=len(frames), source_complete=complete, source_sha256=provenance[tag]["video_sha256"],
                          detected_frames=[int(e["frame"]) for e in events],
                          scores={"temporal": scores(truth, [e["time_s"] for e in events], end/info["fps"], complete)})
    return dict(clips=clips, groups={name: aggregate([c for c in clips.values() if c["group"] == name])
                                     for name in ("video_review", "assisted_clock")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true", help="Reproduce archived scores without loading a new model.")
    parser.add_argument("--output", type=Path, help="JSON report. The default full report is results/hit_detection/historical.json.")
    args = parser.parse_args()
    detector, hashes = None, None
    if not args.baseline_only:
        from badminton import hit_detector, hit_tcn
        model_path = hit_tcn.DEFAULT_MODEL
        model_hash = sha256(model_path.read_bytes()).hexdigest()
        if model_hash != read(model_path.with_suffix(".validation.json"))["model_sha256"]:
            raise ValueError("Weights differ from the model selected on validation.")
        model = hit_tcn.load_model()
        hashes = dict(method="temporal convolution", weights_sha256=model_hash,
                      detector_lf_sha256=text_digest(Path(hit_tcn.__file__)),
                      features_lf_sha256=text_digest(Path(hit_detector.__file__)))
        detector = partial(hit_tcn.detect, model=model)
    report = dict(model=hashes, protocol=dict(
        matching="Ordered one-to-one on the entire source clock, maximizing count then minimizing absolute error. Timing MAE covers matched events only. Mean absolute count error and exact-event counts are per clip.",
        inputs="Use sealed Stage 7.5 unfilled automatic TrackNetV3 points, main-view mask and decoded observation times. Holdout also removes coordinates at source index % 4 == 2. Reference events and missed detections stay in the denominator.",
        historical="Two clips in the historical independent group are from one match. Four other clips are historical diagnostics. The second independent clip begins mid-rally and has two edits with untimed returns. Counts score the 18 observable times there.",
        transfer="Four further clips use all raw unfilled TrackNetV3 frames from Stage 7B. Fuzhou's two serves are left-censored and excluded from reference times. Bangkok 1_05_02 has independent video review, with provisional terminal timing; Bangkok 1_02_00 uses model-assisted times reviewed by a human and is scored separately.",
        phases="Pre-serve and post-terminal false positives are unmatched predictions strictly more than 100 ms before an observed serve or after the reviewed end. Other includes in-rally extras and indeterminate boundaries in truncated clips.",
    ), historical=historical(detector))
    if detector:
        report["transfer"] = transfer(detector)
    output = args.output or (None if args.baseline_only else HISTORICAL)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, report)
    for mode, groups in report["historical"]["groups"].items():
        for group, methods in groups.items():
            print(mode, group, {method: (s["100ms"]["tp"], s["100ms"]["fp"], s["100ms"]["fn"]) for method, s in methods.items()})


if __name__ == "__main__":
    main()
