"""Test local contact timing on nine reviewed development clips with frozen detection counts."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

from badminton.event_scores import event_metrics
from badminton.hit_kinematics import clean_shuttle_track
from badminton.hit_wrist import flight_evidence, wrist_motion
from badminton.reconstruct import write_json
from badminton.video_rally import read_shuttle
from scripts.probe_hit_multimodal import ROOT, clips, read, reference
from scripts.probe_hit_wrist import extract
from scripts.stage7_fetch_tracknet import digest
from scripts.stage75_real import text_digest


def flight_turn(t, xy, view, anchor, candidates):
    """Fit two flight velocities sharing a contact position on each proposed native frame."""
    idx = np.flatnonzero((abs(t - t[anchor]) <= 0.24) & np.isfinite(xy).all(axis=1))
    scores = np.zeros(len(candidates))
    if len(idx) < 6 or not view[min(anchor, idx[0]) : max(anchor, idx[-1]) + 1].all():
        return scores
    for i, frame in enumerate(candidates):
        dt = t[idx] - t[frame]
        if min(sum(dt < 0), sum(dt > 0)) < 2:
            continue
        # The same observed coordinates contribute at every possible contact time.
        # One residual-reweighted fit reduces the effect of transient tracker jumps.
        design = np.column_stack((np.ones(len(dt)), np.minimum(0, dt), np.maximum(0, dt)))
        fit = np.linalg.lstsq(design, xy[idx], rcond=None)[0]
        error = np.linalg.norm(xy[idx] - design @ fit, axis=1)
        weight = np.sqrt(1 / np.maximum(1, error / 0.008))
        fit = np.linalg.lstsq(weight[:, None] * design, weight[:, None] * xy[idx], rcond=None)[0]
        error = np.linalg.norm(xy[idx] - design @ fit, axis=1)
        rmse = np.sqrt(np.mean(np.minimum(error, 0.03) ** 2))
        scores[i] = np.exp(-rmse / 0.010)
    return scores


def racket_proximity(xy, pose, signals, candidates):
    """Compare visible shuttle centers with each high-confidence forearm extension."""
    wrists = pose["xy"][candidates, :, 4:6]
    elbows = pose["xy"][candidates, :, 2:4]
    extension = 1.5 * (wrists - elbows)
    to_ball = xy[candidates, None, None, :] - wrists
    frac = np.clip(np.sum(to_ball * extension, axis=-1) / np.maximum(1, np.sum(extension**2, axis=-1)), 0, 1)
    distance = (
        np.linalg.norm(to_ball - frac[..., None] * extension, axis=-1) / pose["height"][candidates, :, None]
    )
    q = np.minimum(pose["quality"][candidates, :, 2:4], pose["quality"][candidates, :, 4:6])
    proximity = np.where((q >= 0.5) & np.isfinite(distance), 1 / (1 + 5 * distance), 0)
    arm = signals[candidates]
    motion = np.nan_to_num(arm[..., 0] + 0.035 * arm[..., 1] + 0.08 * arm[..., 2], nan=0)
    # Use the same player's hand throughout a contact window. The candidate's
    # reference hitter and neighboring known shot sides are never provided here.
    if proximity.max() > 0.15:
        hand = np.unravel_index(np.argmax((proximity * (1 + motion / (2 + motion))).max(axis=0)), (2, 2))
    else:
        hand = np.unravel_index(np.argmax(motion.max(axis=0)), (2, 2))
    motion = motion[:, hand[0], hand[1]]
    return proximity[:, hand[0], hand[1]], motion / (2 + motion)


def observations(item, baseline):
    group, tag, _, cache, checksum = item
    pose = extract(item)
    try:
        provenance = read(cache / "shuttle.json")
        t, xy, _ = read_shuttle(cache / "shuttle.csv")
    except (PermissionError, FileNotFoundError):
        cache = ROOT / f"data/work/hit_v2_probe/{tag}/shuttle"
        provenance = read(cache / "shuttle.json")
        t, xy, _ = read_shuttle(cache / "shuttle.csv")
    if (
        provenance["cache_key"]["video_sha256"] != checksum
        or digest(cache / "shuttle.csv") != provenance["output_sha256"]["shuttle.csv"]
    ):
        raise ValueError(f"Unexpected source track for {tag}")
    if not np.allclose(t, pose["times"], rtol=0, atol=0.001):
        raise ValueError(f"Unexpected wrist clock for {tag}")
    cue_cache = item[3] if group == "fuzhou" else ROOT / f"data/work/hit_v2_probe/{tag}"
    with np.load(cue_cache / "player_swing_cues.npz") as cue:
        view = cue["main_view"].astype(bool)
        size = cue["image_size"]
    xy, _ = clean_shuttle_track(t, xy, size)
    signals, sides, _, _ = wrist_motion(t, pose)
    windows = []
    frames = np.asarray(baseline, dtype=int)
    for i, anchor in enumerate(frames):
        within = abs(t - t[anchor]) <= 0.0800001
        if i:
            within &= t > 0.5 * (t[anchor] + t[frames[i - 1]])
        if i + 1 < len(frames):
            within &= t < 0.5 * (t[anchor] + t[frames[i + 1]])
        window = [f for f in np.flatnonzero(within) if view[min(anchor, f) : max(anchor, f) + 1].all()]
        windows.append(np.asarray(window or [anchor], dtype=int))
    _, legs = flight_evidence(t, xy, view, pose, signals, sides, np.unique(np.concatenate(windows)))
    flank = 1 / (1 + 5 * np.nan_to_num(legs, nan=np.inf).min(axis=1))
    evidence = []
    for anchor, window in zip(frames, windows):
        direct, wrist = racket_proximity(xy, pose, signals, window)
        turn = flight_turn(t, xy / size[0], view, anchor, window)
        flight = flank[window]
        index = np.flatnonzero(window == anchor)[0]

        def agreement(first, second):
            # Require both cues at the anchor and candidate and reward only the
            # smaller of their improvements over the original frame.
            if min(first[index], second[index]) <= 0:
                return np.zeros(len(window))
            return np.where(
                (first > 0) & (second > 0), np.minimum(first - first[index], second - second[index]), 0.0
            )

        evidence.append(
            dict(
                window=window,
                wrist=wrist,
                direct=direct,
                turn=turn,
                flight=flight,
                wrist_direct=wrist * direct,
                wrist_flight=wrist * flight,
                turn_direct=0.5 * (turn + direct),
                turn_wrist=0.5 * (turn + wrist),
                agree_turn_direct=agreement(turn, direct),
                agree_turn_wrist=agreement(turn, wrist),
                agree_wrist_direct=agreement(wrist, direct),
            )
        )
    return dict(t=t, base=frames, evidence=evidence, track_sha256=provenance["output_sha256"]["shuttle.csv"])


def shift(c, profile):
    feature, limit, gain = profile
    if feature == "unchanged":
        return c["base"]
    moved = []
    for anchor, evidence in zip(c["base"], c["evidence"]):
        window = evidence["window"]
        delta = abs(c["t"][window] - c["t"][anchor])
        score = np.where(delta <= limit + 1e-7, evidence[feature], -np.inf)
        # Prefer the original time in ties and the closest frame on a plateau.
        j = int(np.argmax(score - 1e-7 * delta))
        original_score = score[window == anchor][0]
        observed = feature.startswith("agree_") or original_score > 0
        moved.append(int(window[j]) if observed and score[j] > original_score + gain else int(anchor))
    result = np.asarray(moved)
    if len(result) != len(c["base"]) or np.any(np.diff(result) <= 0):
        raise ValueError("Local alignment changed the detected shot sequence")
    return result


def summary(c, frames, key="refs"):
    results = {}
    for ms in (50, 100):
        m = event_metrics(c["t"][c[key]], c["t"][frames], ms / 1000)
        results[f"{ms}ms"] = {k: m[k] for k in ("tp", "fp", "fn", "mae_ms", "bias_ms")}
    return results


def score_count(t, refs, frames, tolerance):
    # Earliest feasible match yields the same maximum cardinality for ordered
    # point times with a shared closed radius. Reporting uses the project matcher.
    i = j = count = 0
    a, b = t[refs], t[frames]
    while i < len(a) and j < len(b):
        delta = b[j] - a[i]
        if delta < -tolerance - 1e-12:
            j += 1
        elif delta > tolerance + 1e-12:
            i += 1
        else:
            i += 1
            j += 1
            count += 1
    return count


def run(baseline_path):
    baseline = read(baseline_path)
    records = {}
    for item in clips():
        group, tag, movie, *_ = item
        match = movie.parent.parent.relative_to(ROOT / "data/raw").as_posix()
        stored = baseline["folds"][match]["clips"][tag]
        if stored["input"]["video_sha256"] != item[-1]:
            raise ValueError(f"Wrong frozen source for {tag}")
        c = observations(item, stored["production_frames"])
        records[tag] = dict(c, match=match, group=group)
    adjudication = read(ROOT / "configs/hit-events/development-reference-corrections.json")
    for tag, c in records.items():
        c["refs"] = np.asarray(reference(c["group"], tag, adjudication)[0])
        c["original"] = np.asarray(reference(c["group"], tag)[0])
    features = list(next(iter(records.values()))["evidence"][0].keys())[1:]
    identity = ("unchanged", 0.0, 0.0)
    grid = [identity, *product(features, (0.04, 0.08), (0.0, 0.04, 0.10, 0.20, 0.30))]
    selection = {}
    for config in grid:
        selection[config] = {}
        for tag, c in records.items():
            frames = shift(c, config)
            selection[config][tag] = np.array(
                [
                    score_count(c["t"], c["refs"], frames, 0.100),
                    score_count(c["t"], c["refs"], frames, 0.050),
                    -np.sum(np.abs(c["base"] - frames)),
                    -np.sum(c["base"] != frames),
                ]
            )

    def rank(config, tags):
        return tuple(np.sum([selection[config][tag] for tag in tags], axis=0))

    folds = {}
    pooled = {}
    family_heldout = {f: np.zeros(2, dtype=int) for f in features}
    best_all = max(grid, key=lambda config: rank(config, records))
    for match in sorted({c["match"] for c in records.values()}):
        train = [tag for tag, c in records.items() if c["match"] != match]
        test = [tag for tag, c in records.items() if c["match"] == match]
        chosen = max(grid, key=lambda config: rank(config, train))
        folds[match] = dict(selection=chosen, train_objective=rank(chosen, train)[:2])
        for f in features:
            options = [p for p in grid if p == identity or p[0] == f]
            best = max(options, key=lambda config: rank(config, train))
            family_heldout[f] += rank(best, test)[:2]
        for tag in test:
            c = records[tag]
            methods = {}
            for name, profile in (
                ("baseline", identity),
                ("match_held_out", chosen),
                ("pooled_development", best_all),
            ):
                frames = shift(c, profile)
                methods[name] = dict(
                    scores=summary(c, frames),
                    original_scores=summary(c, frames, "original"),
                    frames=frames.tolist(),
                    changes=[[int(a), int(b)] for a, b in zip(c["base"], frames) if a != b],
                )
                actual = [methods[name]["scores"][key]["tp"] for key in ("100ms", "50ms")]
                if actual != selection[profile][tag][:2].tolist():
                    raise ValueError("Screening and final native-time matching disagree")
            pooled[tag] = dict(match=match, track_sha256=c["track_sha256"], methods=methods)
    options = [
        {
            "feature": config[0],
            "limit_s": config[1],
            "min_gain": config[2],
            "development_tp_100_50": list(map(int, rank(config, records)[:2])),
        }
        for config in grid
    ]
    for fold in folds.values():
        fold["train_objective"] = list(map(int, fold["train_objective"]))
    totals = {}
    for name in ("baseline", "match_held_out", "pooled_development"):
        totals[name] = {}
        for field in ("scores", "original_scores"):
            totals[name][field] = {}
            for key in ("50ms", "100ms"):
                rows = [c["methods"][name][field][key] for c in pooled.values()]
                totals[name][field][key] = {metric: sum(r[metric] for r in rows) for metric in ("tp", "fp", "fn")}
    return dict(
        baseline_report_sha256=digest(baseline_path),
        baseline_model_sha256=baseline["model_sha256"],
        probe_lf_sha256=text_digest(Path(__file__)),
        folds=folds,
        pooled_selection=best_all,
        totals=totals,
        per_feature_held_out_tp_100_50={f: v.tolist() for f, v in family_heldout.items()},
        policy="Each physical match held out from timing-rule choice. The baseline and adjudicated development labels have seen these nine clips. Pooled selection is an optimistic development comparison.",
        options=options,
        clips=pooled,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, default=ROOT / "results/hit_detection/wrist-raw-development.json"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data/work/hit_wrist_probe/local-timing.json")
    args = parser.parse_args()
    result = run(args.baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(result["folds"], result["pooled_selection"])
