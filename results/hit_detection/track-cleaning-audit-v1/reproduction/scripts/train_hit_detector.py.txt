"""Fit the camera-track contact detector using only training and validation matches."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from badminton import hit_detector as detector
from badminton.event_scores import event_metrics
from scripts.hit_training_data import iter_rallies


SEED = 7613
STRESS_SEED = 90671
CUTOFFS = (.16, .24, .32, .40, .48, .56, .64, .72, .80)
SEPARATIONS = (.20, .27, .34)


def perturb_track(record, rng):
    """Augmentation changes measurement quality only and leaves the source clock intact."""
    xy = np.asarray(record["xy_px"], float).copy()
    t = np.asarray(record["times_s"])
    size = np.asarray(record["image_size"], float)
    xy += rng.normal(0, rng.uniform(.0005, .002), xy.shape) * size
    xy[rng.random(len(t)) < rng.uniform(.03, .16)] = np.nan
    visible = np.flatnonzero(np.isfinite(xy).all(axis=1))
    glitch = visible[rng.random(len(visible)) < .012]
    xy[glitch] += rng.normal(0, .05, (len(glitch), 2))*size
    for i in rng.choice(len(xy), size=int(.25*(t[-1]-t[0])), replace=False):
        xy[i:np.searchsorted(t, t[i]+rng.uniform(.075, .22))] = np.nan
    return xy


def prepare_fit(record, xy):
    t = np.asarray(record["times_s"])
    x, available = detector.temporal_features(t, xy, record["image_size"])
    hits = np.asarray(record["hits_s"])
    distances = (np.min(np.abs(t[:, None]-hits), axis=1)
                 if len(hits) else np.full(len(t), np.inf))
    positive = distances <= .055
    weight = np.where(positive, 3.5, np.where(distances <= .12, .4, 1.))
    return x[available], positive[available], weight[available]


def export_model(estimator):
    # Private sklearn node fields are confined to training. Assert equivalence
    # against the public predict_proba on every validation rally below.
    trees = [stage[0].nodes for stage in estimator._predictors]
    roots = np.cumsum([0]+[len(tree) for tree in trees[:-1]]).astype(np.int32)
    left, right = [], []
    for root, tree in zip(roots, trees):
        leaf = tree["is_leaf"].astype(bool)
        own_index = np.arange(len(tree))
        left.extend(root + np.where(leaf, own_index, tree["left"]))
        right.extend(root + np.where(leaf, own_index, tree["right"]))
    nodes = np.concatenate(trees)
    return dict(version=detector.MODEL_VERSION, feature_count=detector.FEATURE_COUNT,
                intercept=float(estimator._baseline_prediction.item()), roots=roots,
                depth=int(nodes["depth"].max()), feature=nodes["feature_idx"].astype(np.uint8),
                threshold=nodes["num_threshold"], nan_left=nodes["missing_go_to_left"].astype(bool),
                value=nodes["value"], left=np.array(left, np.int32), right=np.array(right, np.int32))


def match_count(reference, predictions, tolerance=.10):
    """Greedy earliest feasible assignment gives maximum cardinality on sorted clocks."""
    i = j = count = 0
    while i < len(reference) and j < len(predictions):
        delta = predictions[j]-reference[i]
        if delta < -tolerance-1.e-12:
            j += 1
        elif delta > tolerance+1.e-12:
            i += 1
        else:
            i += 1
            j += 1
            count += 1
    return count


def validation_policies(records):
    rows = []
    for separation in SEPARATIONS:
        ranked = []
        for record, scores in records:
            peaks = detector.ranked_peaks(record["times_s"], scores, separation)
            ranked.append((record, scores, np.asarray(sorted(peaks), int)))
        for cutoff in CUTOFFS:
            matches = {}
            for record, scores, peaks in ranked:
                times = np.asarray(record["times_s"])[peaks[scores[peaks] >= cutoff]]
                reference = record["hits_s"]
                totals = matches.setdefault(record["match"], np.zeros(3, int))
                totals += (match_count(reference, times), len(times), len(reference))
            tp, pred, ref = np.sum(list(matches.values()), axis=0).tolist()
            macro = np.mean([2*correct/(p+r) for correct, p, r in matches.values() if p+r])
            rows.append(dict(separation_s=separation, score_cutoff=cutoff, tp=tp, fp=pred-tp,
                             fn=ref-tp, f1=2*tp/max(pred+ref, 1), macro_match_f1=float(macro)))
    return rows


def selected_metrics(data, model):
    metrics = {}
    for record, scores in data:
        peaks = detector.ranked_peaks(record["times_s"], scores, model["separation_s"])
        times = [record["times_s"][i] for i in sorted(peaks) if scores[i] >= model["score_cutoff"]]
        for tolerance in (.05, .10):
            key = (record["match"], tolerance)
            entry = metrics.setdefault(key, dict(tp=0, fp=0, fn=0, errors=[]))
            m = event_metrics(record["hits_s"], times, tolerance)
            for field in ("tp", "fp", "fn"):
                entry[field] += m[field]
            entry["errors"].extend(m["signed_error_s"])
    output = []
    for (match, tolerance), entry in sorted(metrics.items()):
        err = entry.pop("errors")
        tp, fp, fn = (entry[k] for k in ("tp", "fp", "fn"))
        output.append(dict(match=match, tolerance_s=tolerance, **entry,
                           precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                           f1=2*tp/max(1, 2*tp+fp+fn),
                           mae_ms=float(1000*np.mean(np.abs(err))) if err else None))
    return output


def fit(sets, dev):
    x, y, w = (np.concatenate(values) for values in zip(*sets))
    estimator = HistGradientBoostingClassifier(max_iter=125, max_leaf_nodes=23, max_depth=6,
                                               min_samples_leaf=36, learning_rate=.075,
                                               l2_regularization=2., early_stopping=False,
                                               random_state=SEED)
    estimator.fit(x, y, sample_weight=w)
    model = export_model(estimator)
    scored = []
    for record, features, eligible in dev:
        scores = detector.frame_scores(features, eligible, model)
        if np.any(eligible):
            np.testing.assert_allclose(scores[eligible], estimator.predict_proba(features[eligible])[:, 1],
                                       rtol=1.e-10, atol=1.e-12)
        scored.append((record, scores))
    return model, scored


def train(output, raw_root):
    rng = np.random.default_rng(SEED)
    train_records = list(iter_rallies(split="train", raw_root=raw_root))
    dev_records = list(iter_rallies(split="validation", raw_root=raw_root))
    splits = {}
    for name, records in (("train", train_records), ("validation", dev_records)):
        if not records:
            raise ValueError(f"Empty {name} split")
        match_sizes = {}
        for record in records:
            counter = match_sizes.setdefault(record["match"], dict(rallies=0, frames=0, hits=0))
            counter["rallies"] += 1
            counter["frames"] += len(record["times_s"])
            counter["hits"] += len(record["hits_s"])
        splits[name] = match_sizes
    if set(splits["train"]) & set(splits["validation"]):
        raise ValueError("Match overlap between fit and validation")
    native, perturbed = [], []
    for record in train_records:
        native.append(prepare_fit(record, record["xy_px"]))
        perturbed.append(prepare_fit(record, perturb_track(record, rng)))
    # Use the same pre-generated stress cases for every model and operating point.
    # Stress F1 measures sensitivity to controlled degradation, not new matches.
    stress_rng = np.random.default_rng(STRESS_SEED)
    dev = []
    for use_stress in (False, True):
        for record in dev_records:
            xy = perturb_track(record, stress_rng) if use_stress else record["xy_px"]
            dev.append((record, *detector.temporal_features(record["times_s"], xy, record["image_size"])))
    report = dict(seed=SEED, stress_seed=STRESS_SEED, sklearn_version=sklearn_version, splits=splits, variants={},
                  selection="Highest mean per-match 100 ms F1 across original and separately seeded "
                            "corrupted validation tracks, then original macro F1, then higher cutoff")
    best = None
    for name, sets in (("native", native), ("native_plus_perturbed", native+perturbed)):
        print(f"Fitting {name} on {sum(len(x) for x, _, _ in sets)} supported frames", flush=True)
        model, scores = fit(sets, dev)
        original = scores[:len(dev_records)]
        stressed = scores[len(dev_records):]
        policies = validation_policies(original)
        for row, stress in zip(policies, validation_policies(stressed)):
            row["stress_macro_match_f1"] = stress["macro_match_f1"]
            row["stress_f1"] = stress["f1"]
            row["mean_macro_f1"] = (row["macro_match_f1"]+stress["macro_match_f1"])/2
        def objective(row):
            return row["mean_macro_f1"], row["macro_match_f1"], row["score_cutoff"]
        selected = max(policies, key=objective)
        model.update(score_cutoff=selected["score_cutoff"], separation_s=selected["separation_s"])
        report["variants"][name] = dict(best_validation=selected, validation_grid=policies,
                                        per_match=selected_metrics(original, model),
                                        per_match_stress=selected_metrics(stressed, model))
        print(name, selected, flush=True)
        if best is None or objective(selected) > best[0]:
            best = objective(selected), name, model
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **best[2])
    report["selected"] = best[1]
    report["model_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    report_path = output.with_suffix(".validation.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(output, report["model_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=detector.DEFAULT_MODEL)
    parser.add_argument("--raw-root", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        train(args.output, args.raw_root)
