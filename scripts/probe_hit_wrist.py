"""Developer probe for full-clip, native-frame wrist and elbow motion on reviewed singles videos."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from badminton.event_scores import event_metrics
from badminton import hit_rally_model as rally, hit_wrist as wrist
from badminton.hit_multimodal import _load_heatmaps, enhance_shuttle_from_heatmaps
from badminton.video_rally import read_shuttle
from scripts.probe_hit_multimodal import MODEL, ROOT, clips, read, reference
from scripts.stage7_fetch_tracknet import digest


OUT = ROOT / "data/work/hit_wrist_probe"


def extract(item):
    group, tag, movie, cache, expected = item
    cue_dir = cache if group == "fuzhou" else ROOT / f"data/work/hit_v2_probe/{tag}"
    if digest(movie) != expected or read(cue_dir / "player_swing_cues.json")["video_sha256"] != expected:
        raise ValueError(f"Video and player detections must match for {tag}")
    with np.load(cue_dir / "player_swing_cues.npz") as cue:
        return wrist.extract_wrist_pose(
            movie,
            cue,
            cache_dir=OUT / tag,
            player_cues_sha256=digest(cue_dir / "player_swing_cues.npz"),
            expected_video_sha256=expected,
        )


def image_support(t, xy, view, heat_file, size, pose, signals, sides, peaks):
    # Measure the low-confidence image response near each wrist before opening any labels.
    heats = _load_heatmaps(heat_file)
    scale = np.array([heats.shape[2], heats.shape[1]]) / size
    gaps, distances = wrist.flight_evidence(t, xy, view, pose, signals, sides, peaks)
    features = np.column_stack((distances, np.full((len(t), 2), np.nan)))
    for f in peaks:
        side = np.argmax(sides[f])
        detail = signals[f, side]
        hand = np.argmax(np.nan_to_num(detail[:, 0] + 0.035 * detail[:, 1] + 0.08 * detail[:, 2], nan=-1))
        position = pose["xy"][f, side, 4 + hand]
        h = pose["height"][f, side]
        if not np.isfinite(h):
            continue
        radius = 0.40 * h
        box_lo = np.maximum(0, np.floor((position - radius) * scale).astype(int))
        box_hi = np.minimum(
            np.array([heats.shape[2], heats.shape[1]]), np.ceil((position + radius) * scale).astype(int) + 1
        )
        x0, y0 = box_lo
        x1, y1 = box_hi
        if x0 < x1 and y0 < y1:
            patch = heats[f, y0:y1, x0:x1]
            yy, xx = np.mgrid[y0:y1, x0:x1]
            mask = ((xx + 0.5) / scale[0] - position[0]) ** 2 + (
                (yy + 0.5) / scale[1] - position[1]
            ) ** 2 <= radius**2
            local = float(np.max(patch, where=mask, initial=0))
            features[f, 2:] = (local, local / max(0.01, float(np.max(heats[f]))))
    return gaps, features


def shuttle_observations(item, model, pose, signals, sides, peaks):
    group, tag, _, cache, source_sha = item
    try:
        provenance = read(cache / "shuttle.json")
        track, xy, _ = read_shuttle(cache / "shuttle.csv")
    except (PermissionError, FileNotFoundError):
        cache = ROOT / f"data/work/hit_v2_probe/{tag}/shuttle"
        provenance = read(cache / "shuttle.json")
        track, xy, _ = read_shuttle(cache / "shuttle.csv")
    if provenance["cache_key"]["video_sha256"] != source_sha:
        raise ValueError(f"Unexpected shuttle cache for {tag}")
    for file in ("shuttle.csv", "shuttle-heatmaps.npz"):
        if digest(cache / file) != provenance["output_sha256"][file]:
            raise ValueError(f"Unexpected {file} for {tag}")
    cue_dir = item[3] if group == "fuzhou" else ROOT / f"data/work/hit_v2_probe/{tag}"
    with np.load(cue_dir / "player_swing_cues.npz") as cues:
        size = cues["image_size"]
        enhanced, _, _ = enhance_shuttle_from_heatmaps(
            track, xy, cache / "shuttle-heatmaps.npz", size, main_view=cues["main_view"]
        )
        view = cues["main_view"]
    baseline = rally.detect(track, enhanced, size, model=model, timing="visual")
    baseline_frames = np.array([e["frame"] for e in baseline], dtype=int)
    predictions = rally.score_track(track, enhanced, size, model)
    gap, evidence = image_support(
        track, xy, view, cache / "shuttle-heatmaps.npz", size, pose, signals, sides, peaks
    )
    if not np.allclose(pose["times"], track, atol=0.001, rtol=0):
        raise ValueError(f"Pose and shuttle source clocks differ for {tag}")
    production = wrist.rescue_events(track, xy, view, pose, baseline, network_hit_scores=predictions["p_hit"])
    return gap, baseline_frames, predictions, evidence, [e["frame"] for e in production]


def counts(times, ref_frames, det_frames, tol):
    m = event_metrics(times[np.asarray(ref_frames, dtype=int)], times[np.asarray(det_frames, dtype=int)], tol)
    return np.array([m[k] for k in ("tp", "fp", "fn")], dtype=int)


def candidates(clip, params):
    gap, impulse, dominance = params
    peaks = clip["peaks"]
    score = clip["sides"][peaks]
    return peaks[
        (clip["gap"][peaks] >= gap)
        & (score.max(axis=1) >= impulse)
        & (score.max(axis=1) >= dominance * np.maximum(0.5, score.min(axis=1)))
    ]


def wrist_features(clip):
    t = clip["t"]
    rows = []
    for f in clip["peaks"]:
        side = np.argmax(clip["sides"][f])
        arm = clip["joints"][f, side]
        hand_score = np.nan_to_num(arm[:, 0] + 0.035 * arm[:, 1] + 0.08 * arm[:, 2], nan=-1)
        hand = int(np.argmax(hand_score))
        features = [*arm[hand], hand_score.max(), hand_score.min(), *sorted(clip["sides"][f]), clip["gap"][f]]
        # Differences between the hitting and opposing sides are often clearer in
        # change-of-pose windows than at the exact contact, particularly at 25 fps.
        win = np.flatnonzero(abs(t - t[f]) <= 0.08)
        features.extend(np.mean(clip["sides"][win], axis=0)[[side, 1 - side]])
        # Estimate how strongly the current side disagrees with its preceding and
        # following accepted stroke sides. Never consult known hitter annotations.
        for direction in (-1, 1):
            neighbors = clip["base"][direction * (t[clip["base"]] - t[f]) > 0.20]
            if not len(neighbors):
                features.extend((np.nan, np.nan))
                continue
            other = neighbors[-1 if direction == -1 else 0]
            ov = clip["sides"][np.abs(t - t[other]) <= 0.08].max(axis=0)
            contrast = (ov[1 - side] - ov[side]) / (0.5 + ov.sum())
            features.extend((abs(t[f] - t[other]), contrast))
        # The live head and other network outputs are continuous evidence. A high
        # background probability must not suppress image-only impacts by itself.
        heads = clip["heads"]
        features.extend(float(heads[k][f]) for k in ("p_hit", "p_bounce", "p_live"))
        features.extend(float(np.max(heads[k][win])) for k in ("p_hit", "p_bounce", "p_live"))
        features.append(float(heads["clean_seen"][f]))
        features.extend(clip["evidence"][f])
        rows.append(features)
    return np.asarray(rows)


def add_to_baseline(c, selected, priority):
    additions = wrist.separated_additions(c["t"], c["base"], selected, priority)
    return sorted([*c["base"], *additions]), additions


def fit_classifier(training):
    features, targets, weights = [], [], []
    for c in training:
        peaks = c["peaks"]
        pairs = event_metrics(c["t"][c["refs"]], c["t"][peaks], 0.1)["matches"]
        y = np.zeros(len(peaks), dtype=int)
        y[[j for _, j in pairs]] = 1
        x = wrist_features(c)
        features.append(x)
        targets.append(y)
        weights.append(1 + 2 * (c["gap"][peaks] >= 0.25))
    estimator = HistGradientBoostingClassifier(
        max_iter=80, max_leaf_nodes=5, min_samples_leaf=12, l2_regularization=2, random_state=7613
    )
    estimator.fit(np.concatenate(features), np.concatenate(targets), sample_weight=np.concatenate(weights))
    return estimator


def learned_fold(training, heldout):
    # Out-of-match scores on the outer training group calibrate the threshold.
    probs = {}
    for match in {c["match"] for c in training}:
        inner_train = [c for c in training if c["match"] != match]
        inner_model = fit_classifier(inner_train)
        for c in training:
            if c["match"] == match:
                probs[id(c)] = inner_model.predict_proba(wrist_features(c))[:, 1]
    final_model = fit_classifier(training)
    for c in heldout:
        probs[id(c)] = final_model.predict_proba(wrist_features(c))[:, 1]
    # Pick the threshold using only training matches, scoring the same fixed panel
    # of every observable contact inside a >=250 ms raw tracking gap. Score any
    # remaining threshold after separation from the baseline on the held-out match.
    options = []
    for threshold in (0.25, 0.4, 0.55, 0.7, 0.85):
        counts_all = np.zeros(3, dtype=int)
        for c in training:
            peaks = c["peaks"]
            selected = peaks[(c["gap"][peaks] >= 0.25) & (probs[id(c)] >= threshold)]
            ref = c["refs"][c["gap"][c["refs"]] >= 0.25]
            counts_all += counts(c["t"], ref, selected, 0.1)
        tp, fp, fn = counts_all
        options.append((2 * tp / max(1, 2 * tp + fp + fn), -fp, threshold))
    _, _, threshold = max(options)
    return threshold, probs


def flight_candidates(c, config=(0.25, 3.0, 0.5)):
    gap, impulse, max_distance = config
    return wrist.supported_peaks(
        c["peaks"],
        c["gap"],
        c["sides"],
        c["evidence"][:, :2],
        min_gap_s=gap,
        min_impulse=impulse,
        max_distance=max_distance,
    )


def proxy_policy(training, grid, proposals):
    options = []
    for config in grid:
        tally = np.zeros(3, dtype=int)
        for c in training:
            ref = c["refs"][c["gap"][c["refs"]] >= 0.25]
            tally += counts(c["t"], ref, proposals(c, config), 0.10)
        tp, fp, fn = tally
        options.append((2 * tp / max(2 * tp + fp + fn, 1), -fp, config))
    return max(options)


def cross_validate(clips_by_tag):
    from itertools import product

    settings = list(product((0.25, 0.35, 0.50), (2.0, 3.0, 4.0, 5.0, 6.0), (1.5, 2.0, 3.0)))
    result = {}
    for heldout in sorted({c["match"] for c in clips_by_tag.values()}):
        training = [c for c in clips_by_tag.values() if c["match"] != heldout]
        testing = [c for c in clips_by_tag.values() if c["match"] == heldout]
        prob_threshold, probs = learned_fold(training, testing)
        # With only two residual missed events, train a proxy on ALL wrist-supported
        # occluded contacts, including contacts already found by the frozen baseline.
        # Hold the reference population fixed across the gap-duration threshold grid.
        best = proxy_policy(training, settings, candidates)
        geometry_grid = product((0.25, 0.35, 0.50), (2.0, 3.0, 4.0), (0.30, 0.50, 0.75))
        geometric_policy = proxy_policy(training, geometry_grid, flight_candidates)
        clips_out = {}
        for tag, c in clips_by_tag.items():
            if c["match"] != heldout:
                continue
            selected = candidates(c, best[2])
            # Preserve existing model decisions. A wrist candidate must be separated
            # by at least 0.20 s from every other accepted event.
            retained, extra = add_to_baseline(c, selected, c["sides"][selected].max(axis=1))
            peak_prob = probs[id(c)]
            mask = (c["gap"][c["peaks"]] >= 0.25) & (peak_prob >= prob_threshold)
            learned, learned_extra = add_to_baseline(c, c["peaks"][mask], peak_prob[mask])
            # Independently test a geometric rescue when a confident incoming or
            # outgoing flight projects to within half a body length of the racket.
            # Report this exploratory policy alongside the held-out learned estimate.
            pp = c["peaks"]
            geom = flight_candidates(c)
            supported, geo_extra = add_to_baseline(c, geom, c["sides"][geom].max(axis=1))
            if supported != c["production_frames"]:
                raise ValueError(f"Probe and production disagree for {tag}")
            folded = flight_candidates(c, geometric_policy[2])
            nested, fold_extra = add_to_baseline(c, folded, c["sides"][folded].max(axis=1))
            ablations = {}
            impulse_only = pp[(c["gap"][pp] >= .25) & (c["sides"][pp].max(axis=1) >= 3)]
            for name, pool in (
                ("without_flight_support", impulse_only),
                ("without_impulse_cutoff", flight_candidates(c, (.25, 0., .50))),
                ("with_hard_live_gate", geom[c["heads"]["p_live"][geom] >= .50]),
            ):
                ablations[name], _ = add_to_baseline(c, pool, c["sides"][pool].max(axis=1))
            rows, original_scores = {}, {}
            for name, fr in (
                ("baseline", c["base"]),
                ("wrist_rules", retained),
                ("learned", learned),
                ("flight_supported", supported),
                ("flight_heldout", nested),
                ("wrist_pool", c["peaks"]),
                *ablations.items(),
            ):
                rows[name] = {
                    f"{tol}ms": counts(c["t"], c["refs"], fr, tol / 1000).tolist() for tol in (50, 100)
                }
                original_scores[name] = {
                    f"{tol}ms": counts(c["t"], c["original_refs"], fr, tol / 1000).tolist()
                    for tol in (50, 100)
                }
            clips_out[tag] = dict(
                rule_added=extra,
                learned_added=learned_extra,
                flight_added=geo_extra,
                heldout_flight_added=fold_extra,
                scores=rows,
                original_scores=original_scores,
                input=c["input"],
                baseline_frames=c["base"].tolist(),
                production_frames=c["production_frames"],
                pool_count=len(c["peaks"]),
                wrist_gaps=[
                    dict(
                        frame=int(f),
                        impulse=round(float(c["sides"][f].max()), 3),
                        gap=round(float(c["gap"][f]), 3),
                        learned=round(float(p), 3),
                        image=[round(float(a), 3) if np.isfinite(a) else None for a in c["evidence"][f]],
                    )
                    for f, p in zip(pp, peak_prob)
                    if c["gap"][f] >= 0.25
                ],
            )
        result[heldout] = dict(
            chosen_gap_s_impulse_dominance=best[2],
            training_proxy_f1=best[0],
            learned_probability_threshold=prob_threshold,
            chosen_flight_gap_s_impulse_distance=geometric_policy[2],
            clips=clips_out,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", nargs="+", help="Development clip IDs; defaults to all nine")
    parser.add_argument(
        "--evaluate", action="store_true", help="Run the complete three-match leave-one-out evaluation"
    )
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.evaluate and args.clips:
        parser.error("--evaluate uses all nine clips and all three matches")
    records, cv_records = {}, {}
    if args.evaluate:
        torch.set_num_threads(2)
        model = rally.load_model(args.model)
    for item in clips():
        group, tag = item[:2]
        if args.clips and tag not in args.clips:
            continue
        pose = extract(item)
        signals, per_side, score, peaks = wrist.wrist_motion(pose["times"], pose)
        times = pose["times"]
        result = dict(
            coverage_by_side=np.mean(np.isfinite(signals[:, :, :, 0]).any(axis=2), axis=0).tolist(),
            frames=len(times),
            candidate_frames=peaks.tolist(),
            candidate_scores=score[peaks].tolist(),
        )
        for f in {"3_18_17": [519, 526], "fuzhou_3_02_00": [223]}.get(tag, []):
            win = np.flatnonzero(abs(times - times[f]) <= 0.10)
            near = [int(i) for i in peaks if i in win]
            result.setdefault("previously_missed_or_adjacent", {})[str(f)] = dict(
                near_peaks=near,
                side_impulses=per_side[win].round(2).tolist(),
                joint_quality=pose["quality"][f].round(2).tolist(),
                wrist_features=np.where(np.isfinite(signals[f]), signals[f].round(2), None).tolist(),
            )
        print(
            tag,
            "coverage",
            result["coverage_by_side"],
            "peaks",
            len(peaks),
            result.get("previously_missed_or_adjacent", {}),
            flush=True,
        )
        result["match"] = item[2].parent.parent.relative_to(ROOT / "data/raw").as_posix()
        records[tag] = result
        if args.evaluate:
            gap, baseline, heads, evidence, production = shuttle_observations(
                item, model, pose, signals, per_side, peaks
            )
            cv_records[tag] = dict(
                match=result["match"],
                t=times,
                gap=gap,
                sides=per_side,
                peaks=peaks,
                base=baseline,
                heads=heads,
                joints=signals,
                evidence=evidence,
                production_frames=production,
                input=pose["metadata"],
            )
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.evaluate:
        suffix = "-".join(sorted(records)) if args.clips else "all"
        (OUT / f"signals-{suffix}.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    if args.evaluate:
        corrected = read(ROOT / "configs/hit-events/development-reference-corrections.json")
        # Adjudicated reference points are opened after all pixel and baseline inference.
        for group, tag, *_ in clips():
            cv_records[tag]["refs"] = np.asarray(reference(group, tag, corrected)[0], dtype=int)
            cv_records[tag]["original_refs"] = np.asarray(reference(group, tag)[0], dtype=int)
        result = dict(
            pose_sha256=wrist.MODEL_SHA256,
            model_sha256=digest(args.model),
            wrist_module_lf_sha256=sha256(
                Path(wrist.__file__).read_text(encoding="utf-8").encode()
            ).hexdigest(),
            probe_lf_sha256=sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest(),
            step_frames=1,
            policy="Native pose and decoded timestamps. Only the wrist rescue policy is held out by source match. These development videos have been inspected and used in raw adaptation, so this is not an independent end-to-end benchmark.",
            folds=cross_validate(cv_records),
        )
        (OUT / f"leave-match-out-{digest(args.model)[:12]}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
