"""Explore training-only side supervision and soft alternating contact decoding.

Development-only experiment. Manual contact times define training side targets
and evaluation matches, never inference features. Test and legacy stay closed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier

from badminton import hit_kinematics as kin
from badminton import hit_rally_model as rhm
from badminton.event_scores import event_metrics
from scripts.hit_training_data import iter_matches
from scripts.train_hit_rally import iter_rich_rallies


def side_targets(record):
    frames = np.searchsorted(record["times_s"], record["hits_s"])
    xy = np.asarray(record["xy_px"])
    valid = np.flatnonzero(np.isfinite(xy).all(axis=1))
    height = np.interp(frames, valid, xy[valid, 1])
    parity = np.arange(len(frames)) % 2
    if len(frames) > 1 and np.median(height[parity == 0]) > np.median(height[parity == 1]):
        parity = 1 - parity
    return frames, parity


def side_features(record):
    times = record["times_s"]
    features, _, clean = kin.kinematic_features(times, record["xy_px"], record["image_size"])
    valid = np.flatnonzero(np.isfinite(clean).all(axis=1))
    columns = [features]
    for offset in (-0.9, -0.6, -0.35, -0.15, 0, 0.15, 0.35, 0.6, 0.9):
        requested = times + offset
        nearest = np.searchsorted(times[valid], requested).clip(0, len(valid) - 1)
        error = np.abs(times[valid[nearest]] - requested)
        samples = np.column_stack([np.interp(requested, times[valid], clean[valid, axis])
                                   for axis in (0, 1)]) / record["image_size"]
        samples[error > 0.25] = np.nan
        columns.append(samples)
    return np.concatenate(columns, axis=1)


def decode(times, scores, preds, side_prob, penalty, cutoff=0.5, minimum=0.1, method="edge"):
    eligible = np.flatnonzero(preds["eligible"])
    splits = np.flatnonzero((np.diff(eligible) > 1) | (np.diff(times[eligible]) > kin.MACRO_GAP_S)) + 1
    selected = []
    for run in np.split(eligible, splits):
        if len(run) < 3:
            continue
        smoothed = scores[run].copy()
        smoothed[1:-1] += 1e-4 * (smoothed[:-2] + smoothed[2:])
        peaks = run[find_peaks(np.r_[-1.0, smoothed, -1.0])[0] - 1]
        peaks = peaks[scores[peaks] >= minimum]
        probabilities = np.clip(scores[peaks], 1e-5, 1 - 1e-5)
        weights = np.log(probabilities / (1 - probabilities)) - np.log(cutoff / (1 - cutoff))
        if method == "state":
            side = np.clip(side_prob[peaks], 0.05, 0.95)
            emissions = weights[:, None] + penalty * np.log(2*np.column_stack([1-side, side]))
            values = emissions.copy()
            previous = np.full((len(peaks), 2), -1, dtype=int)
            for j, peak in enumerate(peaks):
                earlier = np.flatnonzero(times[peak] - times[peaks[:j]] >= 0.25 - 1e-9)
                if not len(earlier):
                    continue
                for state in (0, 1):
                    local = values[earlier, 1-state]
                    best = int(np.argmax(local))
                    if local[best] > 0:
                        previous[j, state] = earlier[best]
                        values[j, state] += local[best]
            if not values.size or values.max() <= 0:
                continue
            index, state = np.unravel_index(np.argmax(values), values.shape)
            path = []
            while index >= 0:
                path.append(int(peaks[index]))
                index = int(previous[index, state])
                state = 1 - state
            selected.extend(reversed(path))
            continue
        values = weights.copy()
        previous = np.full(len(peaks), -1, dtype=int)
        for j, peak in enumerate(peaks):
            earlier = np.flatnonzero(times[peak] - times[peaks[:j]] >= 0.25 - 1e-9)
            if not len(earlier):
                continue
            p = side_prob[peak]
            q = side_prob[peaks[earlier]]
            same = p * q + (1 - p) * (1 - q)
            local = values[earlier] - penalty * same
            best = int(np.argmax(local))
            if local[best] > 0:
                previous[j] = earlier[best]
                values[j] += local[best]
        if not len(values) or values.max() <= 0:
            continue
        index = int(np.argmax(values))
        path = []
        while index >= 0:
            path.append(int(peaks[index]))
            index = int(previous[index])
        selected.extend(reversed(path))
    return times[selected]


def metrics(rows, policy):
    per_match = {}
    first_hits = 0
    exact = 0
    outside_predictions = 0
    for record, preds, scores, side in rows:
        if policy is None:
            events = rhm.decode_events(record["times_s"], scores, preds, score_cutoff=0.5,
                                       separation_s=0.25, offset_gain=0)
            times = [e["time_s"] for e in events]
        else:
            times = decode(record["times_s"], scores, preds, side, **policy)
        for tol in (0.05, 0.1):
            result = event_metrics(record["hits_s"], times, tol)
            values = per_match.setdefault((record["match"], tol), np.zeros(3, dtype=int))
            values += [result["tp"], result["fp"], result["fn"]]
        if "rallies" in record:
            covered = np.zeros(len(times), dtype=bool)
            groups = []
            times = np.asarray(times)
            for rally in record["rallies"]:
                mask = (times >= rally["source_start_frame"]/record["fps"]) & (times < rally["source_end_frame_exclusive"]/record["fps"])
                covered |= mask
                groups.append((rally["source_hit_frames"]/record["fps"], times[mask]))
            outside_predictions += int((~covered).sum())
        else:
            groups = [(record["hits_s"], times)]
        for reference, detected in groups:
            result = event_metrics(reference, detected, 0.1)
            exact += int(result["fp"] == 0 and result["fn"] == 0)
            first_hits += int(any(i == 0 for i, _ in result["matches"]))
    result = dict(policy=policy, first_hits=first_hits, exact=exact, outside_predictions=outside_predictions)
    for tol in (0.05, 0.1):
        values = [v for (match, tolerance), v in per_match.items() if tolerance == tol]
        result[str(tol)] = dict(tp=int(sum(v[0] for v in values)), fp=int(sum(v[1] for v in values)),
                               fn=int(sum(v[2] for v in values)),
                               macro_f1=float(np.mean([2*v[0]/(2*v[0]+v[1]+v[2]) for v in values])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/work/hit_sequence_probe.json"))
    parser.add_argument("--full-source", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    train = list(iter_rich_rallies("train"))
    train_x, train_y = [], []
    for record in train:
        features = side_features(record)
        frames, labels = side_targets(record)
        train_x.append(features[frames])
        train_y.append(labels)
    classifier = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=23,
                                               learning_rate=0.06, l2_regularization=5, random_state=7613)
    classifier.fit(np.concatenate(train_x), np.concatenate(train_y))
    model = rhm.load_model(device="cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    correct = consistent = total = 0
    for record in iter_rich_rallies("validation"):
        features = side_features(record)
        side = classifier.predict_proba(features)[:, 1]
        frames, labels = side_targets(record)
        local_correct = int(((side[frames] > 0.5) == labels).sum())
        correct += local_correct
        consistent += max(local_correct, len(labels)-local_correct)
        total += len(labels)
        preds = rhm.score_track(record["times_s"], record["xy_px"], record["image_size"], model)
        scores = rhm.composite_scores(preds, bounce_weight=float(model["bounce_weight"]),
                                      live_weight=float(model["live_weight"]), serve_boost=float(model["serve_boost"]))
        rows.append((record, preds, scores, side))
    baseline = metrics(rows, None)
    print(json.dumps(dict(baseline=baseline, side_accuracy=correct/total, parity_consistency=consistent/total)), flush=True)
    experiments = []
    for method in ("edge", "state"):
        for penalty in (0.3, 0.6, 1, 1.5):
            for cutoff in (0.35, 0.4, 0.45, 0.5):
                result = metrics(rows, dict(penalty=penalty, cutoff=cutoff, method=method))
                experiments.append(result)
                print(json.dumps(result), flush=True)
    experiments.sort(key=lambda item: 0.55*item["0.1"]["macro_f1"] + 0.45*item["0.05"]["macro_f1"], reverse=True)
    full_source = []
    if args.full_source:
        full_rows = []
        for record in iter_matches("validation"):
            record["times_s"] = np.arange(len(record["xy_px"]))/record["fps"]
            record["hits_s"] = np.concatenate([r["source_hit_frames"] for r in record["rallies"]])/record["fps"]
            features = side_features(record)
            side = classifier.predict_proba(features)[:, 1]
            preds = rhm.score_track(record["times_s"], record["xy_px"], record["image_size"], model)
            scores = rhm.composite_scores(preds, bounce_weight=float(model["bounce_weight"]),
                                          live_weight=float(model["live_weight"]), serve_boost=float(model["serve_boost"]))
            full_rows.append((record, preds, scores, side))
        for policy in (None, experiments[0]["policy"], dict(penalty=0.6, cutoff=0.45, method="edge")):
            result = metrics(full_rows, policy)
            full_source.append(result)
            print(json.dumps(dict(full_source=result)), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(baseline=baseline, side_pseudo_label_accuracy=correct/total,
                                          parity_consistency=consistent/total,
                                          full_source=full_source,
                                          training_side_targets="Alternating hit order with median image-y parity orientation",
                                          validation_only=True, experiments=experiments), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
