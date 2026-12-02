"""Diagnose and fit a development-only serve classifier on complete BFMD clocks.

Candidate windows come from automatically cleaned trajectory macro-segments.
Human rally boundaries enter supervision and evaluation only. No test or legacy
match is loaded by this experiment.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

from badminton import hit_rally_model as rhm
from scripts.audit_hit_full_clock import score_predictions
from scripts.evaluate_hit_bfmd import summarize
from scripts.hit_training_data import iter_matches
from scripts.stage7_fetch_tracknet import digest


def automatic_features(match, model, directory, cache_key):
    clock = np.arange(len(match["xy_px"]), dtype=float) / match["fps"]
    path = directory / (match["match"] + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if str(data["cache_key"]) == cache_key:
                return clock, {key: data[key] for key in data.files if key != "cache_key"}
    predictions = rhm.score_track(clock, match["xy_px"], match["image_size"], model)
    scores = rhm.composite_scores(predictions, **{key: float(model[key]) for key in
                                                 ("bounce_weight", "live_weight", "serve_boost")})
    features, eligible, _ = rhm.kin.kinematic_features(
        clock, match["xy_px"], match["image_size"],
        pre_serve_window_s=float(model.get("pre_serve_window_s", rhm.kin.PRE_SERVE_WINDOW_S)))
    rows = np.flatnonzero(eligible)
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    candidate_frames, candidate_groups, candidate_features = [], [], []
    for number, run in enumerate(runs):
        seen = run[predictions["clean_seen"][run]]
        if len(run) < 3 or not len(seen):
            continue
        selected = run[clock[run] <= clock[seen[0]] + .70]
        context = np.column_stack([predictions[key][selected] for key in
                                   ("p_hit", "p_serve", "p_bounce", "p_live", "offset_s")])
        values = np.column_stack((features[selected], context, scores[selected],
                                  clock[selected] - clock[seen[0]], clock[selected] - clock[run[0]]))
        candidate_frames.extend(selected.tolist())
        candidate_groups.extend([number] * len(selected))
        candidate_features.append(values)
    data = dict(**predictions, scores=scores, candidate_frames=np.array(candidate_frames, dtype=int),
                candidate_groups=np.array(candidate_groups, dtype=int),
                candidate_features=np.concatenate(candidate_features))
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, cache_key=cache_key, **data)
    return clock, data


def baseline_events(clock, data, model):
    return rhm.decode_events(clock, data["scores"], data, **{key: float(model[key]) for key in
                             ("score_cutoff", "separation_s", "offset_gain")})


def serve_diagnostics(match, clock, data, events, cutoff):
    scored = score_predictions(match, events)
    missing = {row["rally"] for row in scored["errors_100ms"]["missed_first"]}
    all_peaks = rhm.decode_events(clock, data["scores"], data, score_cutoff=1e-6,
                                 separation_s=0., offset_gain=0.)
    peaks = np.array([row["frame"] for row in all_peaks], dtype=int)
    predicted = np.array([row["frame"] for row in events], dtype=int)
    results = []
    for rally in match["rallies"]:
        if rally["id"] not in missing:
            continue
        frame = int(rally["source_hit_frames"][0])
        nearby = np.flatnonzero(np.abs(clock - clock[frame]) <= .10000001)
        candidates = peaks[np.abs(clock[peaks] - clock[frame]) <= .10000001]
        nearest = int(predicted[np.argmin(np.abs(predicted - frame))])
        peak_score = float(data["scores"][candidates].max()) if len(candidates) else 0.
        if abs(nearest - frame) <= 3:
            reason = "prediction_outside_rally_boundary"
        elif not data["eligible"][nearby].any():
            reason = "no_eligible_frame"
        elif not len(candidates):
            reason = "no_local_peak_within_100ms"
        elif peak_score < cutoff:
            reason = "local_peak_below_cutoff"
        else:
            reason = "peak_suppressed_or_shifted"
        seen = np.flatnonzero(data["clean_seen"] & (clock >= clock[frame]))
        results.append(dict(id=rally["id"], frame=frame, reason=reason,
                            nearest_error_frames=nearest - frame,
                            max_hit_probability=float(data["p_hit"][nearby].max()),
                            max_serve_probability=float(data["p_serve"][nearby].max()),
                            best_local_peak_score=peak_score,
                            next_visible_delay_frames=int(seen[0] - frame) if len(seen) else None,
                            dedicated_candidate_coverage=bool(np.any(np.abs(data["candidate_frames"] - frame) <= 3))))
    return scored, results


def apply_serve_classifier(clock, data, events, probabilities, threshold, radius, replace):
    frames = [event["frame"] for event in events]
    changes = []
    candidate_frames = data["candidate_frames"]
    for group in np.unique(data["candidate_groups"]):
        rows = np.flatnonzero(data["candidate_groups"] == group)
        best = int(rows[np.argmax(probabilities[rows])])
        if probabilities[best] < threshold:
            continue
        frame = int(candidate_frames[best])
        near = [old for old in frames if abs(clock[old] - clock[frame]) <= radius]
        if near:
            if not replace:
                continue
            closest = min(near, key=lambda old: abs(clock[old] - clock[frame]))
            frames.remove(closest)
            changes.append(dict(kind="replace", old=closest, new=frame, score=float(probabilities[best])))
        else:
            changes.append(dict(kind="add", new=frame, score=float(probabilities[best])))
        frames.append(frame)
    return [dict(frame=int(frame), time_s=float(clock[frame]), score=1.) for frame in sorted(set(frames))], changes


def summarize_matches(rows):
    result = {}
    for tolerance in ("50ms", "100ms"):
        inside = summarize([row["metrics"][tolerance] for row in rows], 30.)
        counts = {key: sum(row["global_metrics_with_outside"][tolerance][key] for row in rows)
                  for key in ("tp", "fp", "fn")}
        counts["f1"] = 2 * counts["tp"] / (2 * counts["tp"] + counts["fp"] + counts["fn"])
        result[tolerance] = dict(rally=inside, global_counts=counts)
    result["outside_detections"] = sum(len(row["detections_outside"]) for row in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/work/hit_raw_adaptation/rally_hit_raw.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/work/hit_serve_probe"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = rhm.load_model(args.model, device=args.device)
    cache_key = (digest(args.model) + digest(Path(rhm.__file__))
                 + digest(Path(rhm.kin.__file__)) + digest(Path(__file__)))
    train_x, train_y = [], []
    training_matches = []
    for match in iter_matches("train"):
        clock, data = automatic_features(match, model, args.output_dir / "cache", cache_key)
        # Labels are introduced only after all candidate features are fixed.
        serves = np.array([r["source_hit_frames"][0] for r in match["rallies"] if len(r["source_hit_frames"])])
        distances = np.abs(data["candidate_frames"][:, None] - serves[None, :]).min(axis=1)
        train_x.append(data["candidate_features"])
        train_y.append(distances <= 1)
        training_matches.append(match["match"])
        print("Prepared train", match["match"], len(distances), int((distances <= 1).sum()), flush=True)
    classifier = HistGradientBoostingClassifier(max_iter=140, max_leaf_nodes=15, min_samples_leaf=25,
                                                learning_rate=.05, l2_regularization=10.,
                                                early_stopping=False, random_state=7613)
    labels = np.concatenate(train_y)
    classifier.fit(np.concatenate(train_x), labels, sample_weight=np.where(labels, 8., 1.))
    validation, baseline_rows, diagnosis = [], [], []
    for match in iter_matches("validation"):
        clock, data = automatic_features(match, model, args.output_dir / "cache", cache_key)
        events = baseline_events(clock, data, model)
        baseline, failures = serve_diagnostics(match, clock, data, events, float(model["score_cutoff"]))
        baseline_rows.append(baseline)
        diagnosis.extend(failures)
        probabilities = classifier.predict_proba(data["candidate_features"])[:, 1]
        validation.append((match, clock, data, events, probabilities))
    baseline = summarize_matches(baseline_rows)
    print("Baseline", json.dumps(baseline), flush=True)
    print("Failures", json.dumps(dict(Counter(row["reason"] for row in diagnosis))), flush=True)
    policies = []
    best = None
    best_predictions = None
    for threshold in (.25, .4, .55, .7, .85):
        for radius in (.15, .25, .35):
            for replace in (False, True):
                rows, changes = [], {}
                for match, clock, data, events, probabilities in validation:
                    updated, modifications = apply_serve_classifier(
                        clock, data, events, probabilities, threshold, radius, replace)
                    rows.append(score_predictions(match, updated))
                    changes[match["match"]] = modifications
                metrics = summarize_matches(rows)
                objective = .55 * metrics["100ms"]["global_counts"]["f1"] + .45 * metrics["50ms"]["global_counts"]["f1"]
                policy = dict(threshold=threshold, radius_s=radius, replace=replace, objective=objective, metrics=metrics)
                policies.append(policy)
                if best is None or objective > best["objective"]:
                    best, best_predictions = policy, changes
    report = dict(model_sha256=digest(args.model), training_matches=training_matches,
                  training_candidates=int(len(labels)), training_positive_frames=int(labels.sum()),
                  candidate_rule="Every eligible macro-segment onset through first cleaned visible shuttle plus 0.70 s",
                  baseline=baseline, diagnosis=diagnosis, reason_counts=dict(Counter(row["reason"] for row in diagnosis)),
                  best_policy=best, best_changes=best_predictions, policies=policies)
    path = args.output_dir / "serve-classifier.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Best", json.dumps(best), flush=True)
    print("Report", path, flush=True)


if __name__ == "__main__":
    main()
