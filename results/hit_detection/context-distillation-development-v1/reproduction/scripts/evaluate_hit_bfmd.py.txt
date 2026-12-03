"""Score a frozen event detector on continuous BFMD match tracks without rally gates."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from badminton.event_scores import match_times
from badminton.hit_tcn import DEFAULT_MODEL, detect, load_model
from badminton import hit_rally_model
from scripts.hit_training_data import iter_matches
from scripts.stage7_fetch_tracknet import digest


def score_rally(ref, pred, fps, tolerance_s):
    ref = np.asarray(ref, dtype=int)
    pred = np.asarray(pred, dtype=int)
    matched = match_times(ref / fps, pred / fps, tolerance_s)
    fp = len(pred) - len(matched)
    fn = len(ref) - len(matched)
    seen_first = any(i == 0 for i, _ in matched)
    return dict(tp=len(matched), fp=fp, fn=fn, exact_rallies=int(fp == 0 and fn == 0),
                rallies=1, first_hits=int(len(ref) > 0), first_hits_found=int(seen_first),
                abs_error_frames=sum(abs(int(pred[j] - ref[i])) for i, j in matched))


def summarize(rows, fps):
    keys = ("tp", "fp", "fn", "exact_rallies", "rallies", "first_hits", "first_hits_found", "abs_error_frames")
    total = {key: sum(row[key] for row in rows) for key in keys}
    tp, fp, fn = total["tp"], total["fp"], total["fn"]
    total["precision"] = tp / (tp + fp) if tp + fp else None
    total["recall"] = tp / (tp + fn) if tp + fn else None
    total["f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    total["mae_ms"] = total["abs_error_frames"] * 1000 / (fps * tp) if tp else None
    return total


def load_detector(path, device="cpu"):
    with np.load(path, allow_pickle=False) as archive:
        native = int(archive["version"]) in hit_rally_model.SUPPORTED_MODEL_VERSIONS
    if native:
        return hit_rally_model.load_model(path, device=device), hit_rally_model.detect, "RallyHitNet"
    return load_model(path), detect, "ContactTCN"


def score_match(match, model, detector=detect):
    fps = match["fps"]
    offset = match["source_start_frame"]
    xy = match["xy_px"]
    visible = np.isfinite(xy).all(axis=1)
    times = (np.arange(len(xy), dtype=float) + offset) / fps
    events = detector(times, xy, match["image_size"], model=model)
    frames = np.asarray([event["frame"] + offset for event in events], dtype=int)
    # The human windows are first consulted after inference on the entire stream.
    per_rally = []
    annotated = np.zeros(len(times), dtype=bool)
    for rally in match["rallies"]:
        start, stop = rally["source_start_frame"], rally["source_end_frame_exclusive"]
        section = slice(start - offset, stop - offset)
        if not (0 <= section.start < section.stop <= len(times)) or annotated[section].any():
            raise ValueError(f"Rally outside source clock or overlapping: {rally['id']}")
        annotated[section] = True
        pred = frames[(frames >= start) & (frames < stop)]
        ref = rally["source_hit_frames"]
        if any(f < start or f >= stop for f in ref):
            raise ValueError("Reference contact outside its rally")
        scores = {f"{ms}ms": score_rally(ref, pred, fps, ms / 1000) for ms in (50, 100)}
        per_rally.append(dict(id=rally["id"], scores=scores))
    references = np.concatenate([r["source_hit_frames"] for r in match["rallies"]])
    return dict(match=match["match"], fps=fps, source_frames=len(times),
                annotated_frames=int(annotated.sum()), visible_frames=int(visible.sum()),
                visible_frames_outside=int(visible[~annotated].sum()),
                detections_inside=int(annotated[frames - offset].sum()),
                detections_outside=int((~annotated[frames - offset]).sum()),
                global_with_outside={f"{ms}ms": score_rally(references, frames, fps, ms / 1000)
                                     for ms in (50, 100)},
                metrics={k: summarize([r["scores"][k] for r in per_rally], fps) for k in ("50ms", "100ms")},
                per_rally=per_rally)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--expect-sha256", required=True, help="SHA-256 recorded before opening the blind set")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    model_sha = digest(args.model)
    if model_sha != args.expect_sha256:
        raise ValueError(f"Model differs from frozen digest: {model_sha}")
    torch.set_num_threads(args.threads)
    model, detector, family = load_detector(args.model, args.device)
    matches = [score_match(m, model, detector=detector) for m in iter_matches(args.split)]
    clocks = {m["fps"] for m in matches}
    if len(clocks) != 1:
        raise ValueError("Expected at least one match and a common BFMD annotation rate")
    fps = clocks.pop()
    if digest(args.model) != model_sha:
        raise ValueError("Frozen model changed during evaluation")
    report = dict(model_sha256=model_sha, contact_model_family=family, split=args.split,
                  protocol="Run once per continuous publisher track. One-to-one matching inside each annotated "
                           "rally. Report all detections outside annotated rallies separately, without assuming "
                           "those frames have exhaustive hit labels. Supplemental global matching counts all "
                           "predictions against all known references and includes outside-window detections. "
                           "Global exact_rallies counts complete matches, not individual rallies. "
                           "Timing uses the BFMD departure-frame convention without visual calibration.",
                  overall={k: summarize([m["metrics"][k] for m in matches], fps) for k in ("50ms", "100ms")},
                  global_with_outside={k: summarize([m["global_with_outside"][k] for m in matches], fps)
                                       for k in ("50ms", "100ms")},
                  matches=matches)
    if family == "RallyHitNet":
        report.update(temporal_model_version=model["version"], norm_scope=model["norm_scope"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
