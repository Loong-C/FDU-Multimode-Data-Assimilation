"""Development-only player geometry and alternating-side diagnostics.

Published boxes are cropped using manual rally intervals. Their presence,
boundaries and rally keys never enter hit/live/serve features. Missing or
ambiguous geometry gives side probability 0.5. Full-source evaluation still
has this upstream observation limitation and is not an independent raw-video
benchmark.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

from badminton import hit_kinematics as kin
from badminton import hit_rally_model as rhm
from scripts.hit_training_data import iter_matches
from scripts.probe_hit_sequence import metrics, side_features, side_targets
from scripts.train_hit_rally import iter_rich_rallies


ROOT = Path(__file__).resolve().parents[1]


def player_boxes(record, source):
    file = ROOT / source["path"]
    content = file.read_bytes()
    if sha256(content).hexdigest() != source["sha256"]:
        raise ValueError(f"Player metadata changed for {record['match']}")
    data = json.loads(content)
    if not data["_frame_indexing"].startswith("0-based decode order"):
        raise ValueError("Unknown player frame convention")
    boxes = np.full((len(record["xy_px"]), 2, 4), np.nan)
    size = np.tile(record["image_size"], 2) / 100
    for annotation in data["annotations"]:
        for track in annotation["result"]:
            labels = track["value"]["labels"]
            side = 0 if "Top_Player" in labels else 1
            for row in track["value"]["sequence"]:
                frame = int(row["frame"])
                if row["enabled"] and frame < len(boxes):
                    boxes[frame, side] = np.array([row["x"], row["y"], row["width"], row["height"]]) * size
    return boxes


def geometry_side(record, boxes):
    times = record["times_s"]
    clean, _ = kin.clean_shuttle_track(times, record["xy_px"], record["image_size"])
    observed = np.flatnonzero(np.isfinite(clean).all(axis=1))
    neutral = np.full(len(times), 0.5)
    if len(observed) < 2:
        return neutral, neutral.copy()
    next_index = np.searchsorted(times[observed], times).clip(0, len(observed)-1)
    previous_index = (next_index - 1).clip(0)
    before, after = observed[previous_index], observed[next_index]
    short_gap = (times[after] - times[before] <= 0.35) & (times >= times[observed[0]]) & (times <= times[observed[-1]])
    exact = np.isfinite(clean).all(axis=1)
    points = np.column_stack([np.interp(times, times[observed], clean[observed, axis]) for axis in (0, 1)])
    points[~(short_gap | exact)] = np.nan
    height = boxes[:, :, 3]
    shoulder_x = boxes[:, :, 0] + 0.5*boxes[:, :, 2]
    shoulder_y = boxes[:, :, 1] + 0.20*height
    dx = (points[:, None, 0] - shoulder_x) / (0.55*height)
    dy = (points[:, None, 1] - shoulder_y) / (0.75*height)
    distance = dx*dx + dy*dy
    logit = 0.5*(distance[:, 0] - distance[:, 1])
    plausible = np.isfinite(distance).all(axis=1) & (np.min(distance, axis=1) <= 6)
    reliable = plausible & (np.abs(logit) >= 1.4)
    geometry = neutral.copy()
    geometry[reliable] = 1 / (1+np.exp(-np.clip(logit[reliable], -4, 4)))

    # Outgoing vertical displacement only contributes when it agrees with reach.
    future = np.searchsorted(times, times+0.35).clip(0, len(times)-1)
    displacement = (points[future, 1]-points[:, 1]) / record["image_size"][1]
    direction = -np.tanh(displacement / 0.08)
    agreement = reliable & (direction*(geometry-0.5) > 0.15)
    directional = geometry.copy()
    combined = logit[agreement] + 0.8*direction[agreement]
    directional[agreement] = 1/(1+np.exp(-np.clip(combined, -5, 5)))
    return geometry, directional


def side_diagnostics(record, probabilities, previous=None):
    confident_count = agrees = compared = total = 0
    consistent = confident_consistent = adjacent_correct = adjacent_total = 0
    for rally in record["rallies"]:
        frames = rally["source_hit_frames"]
        values = probabilities[frames]
        confidence = np.abs(values-0.5) >= 0.25
        prediction = values > 0.5
        parity = np.arange(len(frames)) % 2
        local = (prediction == parity)
        consistent += max(int(local.sum()), int((~local).sum()))
        confident_consistent += max(int(local[confidence].sum()), int((~local[confidence]).sum()))
        confident_count += int(confidence.sum())
        total += len(frames)
        pair_ok = confidence[:-1] & confidence[1:]
        adjacent_correct += int(((prediction[:-1] != prediction[1:]) & pair_ok).sum())
        adjacent_total += int(pair_ok.sum())
        if previous is not None:
            comparable = confidence & (np.abs(previous[frames]-0.5) >= 0.25)
            agrees += int(((previous[frames] > 0.5) == prediction)[comparable].sum())
            compared += int(comparable.sum())
    return dict(events=total, confident_events=confident_count,
                parity_consistency_allowing_rally_flip=consistent/max(total, 1),
                confident_parity_consistency=confident_consistent/max(confident_count, 1),
                confident_adjacent_pairs=adjacent_total,
                confident_adjacent_alternation=adjacent_correct/max(adjacent_total, 1),
                agreement_with_confident_track=agrees/max(compared, 1), comparable_track_events=compared)


def full_record(record):
    record["times_s"] = np.arange(len(record["xy_px"]))/record["fps"]
    record["hits_s"] = np.concatenate([r["source_hit_frames"] for r in record["rallies"]])/record["fps"]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/work/hit_player_side_probe.json"))
    args = parser.parse_args()
    code_paths = ("badminton/hit_rally_model.py", "badminton/hit_kinematics.py",
                  "scripts/probe_hit_sequence.py", "scripts/probe_hit_player_side.py")
    code_hashes = {path: sha256((ROOT/path).read_text(encoding="utf-8").encode()).hexdigest()
                   for path in code_paths}
    torch.set_num_threads(4)
    manifest = json.loads((ROOT / "data/work/bfmd_visual_dev_manifest.json").read_text(encoding="utf-8"))
    train_x, train_y = [], []
    for record in iter_rich_rallies("train"):
        features = side_features(record)
        frames, targets = side_targets(record)
        train_x.append(features[frames])
        train_y.append(targets)
    classifier = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=23,
                                               learning_rate=0.06, l2_regularization=5, random_state=7613)
    classifier.fit(np.concatenate(train_x), np.concatenate(train_y))
    diagnostics = {}
    for record in iter_matches("train"):
        record = full_record(record)
        boxes = player_boxes(record, manifest["matches"][record["match"]]["files"]["player_bbox"])
        geometry, _ = geometry_side(record, boxes)
        diagnostics[record["match"]] = dict(geometry=side_diagnostics(record, geometry))
    model = rhm.load_model(device="cuda" if torch.cuda.is_available() else "cpu")
    groups = {name: [] for name in ("track", "geometry", "directional", "fused")}
    for record in iter_matches("validation"):
        record = full_record(record)
        boxes = player_boxes(record, manifest["matches"][record["match"]]["files"]["player_bbox"])
        geometry, directional = geometry_side(record, boxes)
        track = classifier.predict_proba(side_features(record))[:, 1]
        track_logit = np.log(np.clip(track, 0.01, 0.99)/np.clip(1-track, 0.01, 0.99))
        geometry_logit = np.log(geometry/(1-geometry))
        fused = 1/(1+np.exp(-np.clip(track_logit+0.75*geometry_logit, -6, 6)))
        probabilities = dict(track=track, geometry=geometry, directional=directional, fused=fused)
        diagnostics[record["match"]] = {name: side_diagnostics(record, values, track)
                                         for name, values in probabilities.items()}
        preds = rhm.score_track(record["times_s"], record["xy_px"], record["image_size"], model)
        scores = rhm.composite_scores(preds, bounce_weight=float(model["bounce_weight"]),
                                      live_weight=float(model["live_weight"]), serve_boost=float(model["serve_boost"]))
        for name, values in probabilities.items():
            groups[name].append((record, preds, scores, values))
        print(json.dumps({record["match"]: diagnostics[record["match"]]}), flush=True)
    baseline = metrics(groups["track"], None)
    print(json.dumps(dict(baseline=baseline)), flush=True)
    experiments = []
    for name, rows in groups.items():
        for weight in (0.3, 0.6, 1.0):
            for cutoff in (0.45, 0.5):
                result = metrics(rows, dict(penalty=weight, cutoff=cutoff, method="state"))
                result["side_source"] = name
                experiments.append(result)
                print(json.dumps(result), flush=True)
    experiments.sort(key=lambda result: 0.55*result["0.1"]["macro_f1"]+0.45*result["0.05"]["macro_f1"], reverse=True)
    report = dict(model_sha256=sha256(rhm.DEFAULT_MODEL.read_bytes()).hexdigest(),
                  code_lf_sha256=code_hashes,
                  limitation="Development diagnostic using publisher rally-cropped player boxes. No manual window or bbox availability enters hit/live/serve scores.",
                  diagnostics=diagnostics, baseline=baseline, experiments=experiments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
