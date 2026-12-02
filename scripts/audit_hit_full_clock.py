"""Audit RallyHitNet validation on full source clocks against human-window inference.

Manual rally windows and events are consulted only by the scoring function after
continuous inference. The cropped comparison is a diagnostic for training and
validation context differences. This command deliberately accepts development
splits only.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from badminton import hit_rally_model as model_api
from badminton.event_scores import match_times
from scripts.evaluate_hit_bfmd import score_rally, summarize
from scripts.hit_training_data import iter_matches
from scripts.train_hit_rally import iter_rich_rallies


def score_predictions(match, events):
    fps = match["fps"]
    frames = np.asarray([event["frame"] for event in events], dtype=int)
    annotated = np.zeros(len(match["xy_px"]), dtype=bool)
    rally_results = []
    first_contacts = []
    errors = {"missed_first": [], "missed_middle": [], "missed_last": [],
              "extra_before_first": [], "extra_between": [], "extra_after_last": []}
    for rally in match["rallies"]:
        start = rally["source_start_frame"]
        stop = rally["source_end_frame_exclusive"]
        annotated[start:stop] = True
        pred = frames[(frames >= start) & (frames < stop)]
        ref = rally["source_hit_frames"]
        scores = {f"{ms}ms": score_rally(ref, pred, fps, ms / 1000) for ms in (50, 100)}
        if len(ref):
            nearest = int(frames[np.argmin(np.abs(frames - ref[0]))]) if len(frames) else None
            inside_nearest = int(pred[np.argmin(np.abs(pred - ref[0]))]) if len(pred) else None
            first_contacts.append(dict(id=rally["id"], reference_frame=int(ref[0]),
                                       reference_frames_after_start=int(ref[0] - start),
                                       nearest_prediction_frame=nearest,
                                       nearest_error_frames=nearest - int(ref[0]) if nearest is not None else None,
                                       inside_error_frames=inside_nearest - int(ref[0]) if inside_nearest is not None else None))
        matched = match_times(ref / fps, pred / fps, .1)
        matched_ref = {i for i, _ in matched}
        matched_pred = {j for _, j in matched}
        for i, frame in enumerate(ref):
            if i not in matched_ref:
                key = "missed_first" if i == 0 else "missed_last" if i == len(ref) - 1 else "missed_middle"
                errors[key].append(dict(rally=rally["id"], frame=int(frame)))
        for j, frame in enumerate(pred):
            if j not in matched_pred:
                key = "extra_before_first" if len(ref) and frame < ref[0] else (
                    "extra_after_last" if len(ref) and frame > ref[-1] else "extra_between")
                errors[key].append(dict(rally=rally["id"], frame=int(frame)))
        rally_results.append(dict(id=rally["id"], scores=scores))
    outside = frames[~annotated[frames]]
    all_refs = np.concatenate([rally["source_hit_frames"] for rally in match["rallies"]])
    visible = np.isfinite(match["xy_px"]).all(axis=1)
    return dict(
        metrics={f"{ms}ms": summarize([row["scores"][f"{ms}ms"] for row in rally_results], fps)
                 for ms in (50, 100)},
        detections_outside=outside.tolist(),
        outside_distance_to_reference_frames=[int(np.min(np.abs(all_refs - frame))) for frame in outside],
        global_metrics_with_outside={f"{ms}ms": score_rally(all_refs, frames, fps, ms / 1000)
                                     for ms in (50, 100)},
        visible_outside=int(visible[~annotated].sum()),
        errors_100ms=errors,
        error_counts_100ms={key: len(rows) for key, rows in errors.items()},
        first_contacts=first_contacts,
        per_rally=rally_results,
    )


def audit_match(match, model):
    xy = match["xy_px"]
    fps = match["fps"]
    clock = np.arange(len(xy), dtype=float) / fps
    started = time.perf_counter()
    full_events = model_api.detect(clock, xy, match["image_size"], model=model)
    full_seconds = time.perf_counter() - started
    # Diagnostic comparator reproduces the context supplied by training validation.
    cropped_events = []
    started = time.perf_counter()
    for rally in match["rallies"]:
        lo = rally["source_start_frame"]
        hi = rally["source_end_frame_exclusive"]
        cropped = model_api.detect(np.arange(hi - lo, dtype=float) / fps, xy[lo:hi],
                                   match["image_size"], model=model)
        cropped_events.extend(dict(event, frame=event["frame"] + lo) for event in cropped)
    crop_seconds = time.perf_counter() - started
    full = score_predictions(match, full_events)
    cropped = score_predictions(match, cropped_events)
    return dict(match=match["match"], frames=len(clock), fps=fps,
                full_seconds=full_seconds, cropped_seconds=crop_seconds,
                full=full, cropped=cropped)


def probe_origins(model, split):
    original_encoder = model_api.encode_inputs

    def relative_encoder(times, features, norm):
        clock = np.asarray(times, dtype=float)
        return original_encoder(clock - clock[0], features, norm)

    records = []
    variants = ("native", "shifted", "shifted_relative_encoding", "padded")
    scores = {name: [] for name in variants}
    for record in iter_rich_rallies(split):
        clock = record["times_s"]
        xy = record["xy_px"]
        prediction_frames = {}
        for name in variants:
            model_api.encode_inputs = relative_encoder if name == "shifted_relative_encoding" else original_encoder
            test_clock = clock
            test_xy = xy
            frame_offset = 0
            if name.startswith("shifted"):
                test_clock = clock + 10000.
            if name == "padded":
                frame_offset = 15
                test_clock = np.arange(len(xy) + 18, dtype=float) / record["fps"]
                test_xy = np.pad(xy, ((15, 3), (0, 0)), constant_values=np.nan)
            events = model_api.detect(test_clock, test_xy, record["image_size"], model=model)
            frames = np.array([event["frame"] - frame_offset for event in events], dtype=int)
            prediction_frames[name] = frames.tolist()
            refs = np.rint(record["hits_s"] * record["fps"]).astype(int)
            scores[name].append(score_rally(refs, frames, record["fps"], .1))
        model_api.encode_inputs = original_encoder
        feature_args = dict(pre_serve_window_s=float(model.get("pre_serve_window_s", model_api.kin.PRE_SERVE_WINDOW_S)))
        raw, eligible, _ = model_api.kin.kinematic_features(clock, xy, record["image_size"], **feature_args)
        shifted_raw, shifted_eligible, _ = model_api.kin.kinematic_features(
            clock + 10000., xy, record["image_size"], **feature_args)
        finite = np.isfinite(raw) & np.isfinite(shifted_raw)
        delta = np.abs(raw[finite] - shifted_raw[finite])
        records.append(dict(id=record["id"], frames=prediction_frames,
                            changed={name: prediction_frames[name] != prediction_frames["native"]
                                     for name in variants[1:]},
                            feature_max_delta=float(delta.max()) if len(delta) else 0.,
                            feature_values_changed=int((delta > 1e-5).sum()),
                            feature_mask_changes=int(np.count_nonzero(np.isfinite(raw) != np.isfinite(shifted_raw))),
                            eligible_changes=int(np.count_nonzero(eligible != shifted_eligible))))
    model_api.encode_inputs = original_encoder
    return dict(metrics_100ms={name: summarize(rows, 30.) for name, rows in scores.items()},
                changed_rallies={name: sum(row["changed"][name] for row in records) for name in variants[1:]},
                records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=model_api.DEFAULT_MODEL)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("data/work/hit_v2_audit/full-clock.json"))
    parser.add_argument("--probe-origins", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = model_api.load_model(args.model, device=args.device)
    if args.probe_origins:
        report = probe_origins(model, args.split)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key != "records"}, indent=2), flush=True)
        return
    matches = []
    for match in iter_matches(args.split):
        row = audit_match(match, model)
        matches.append(row)
        print(json.dumps({key: value for key, value in row.items() if key not in ("full", "cropped")}), flush=True)
        print(json.dumps({kind: row[kind]["metrics"] for kind in ("full", "cropped")}), flush=True)
    overall = {kind: {f"{ms}ms": summarize([row[kind]["metrics"][f"{ms}ms"] for row in matches], 30.)
                      for ms in (50, 100)} for kind in ("full", "cropped")}
    report = dict(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  split=args.split, device=args.device, overall=overall, matches=matches)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(overall, indent=2), flush=True)


if __name__ == "__main__":
    main()
