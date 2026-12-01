"""Train and select a small temporal convolutional model on the frozen BFMD development split."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from badminton import hit_tcn as tcn
from scripts.hit_training_data import iter_rallies
from scripts.train_hit_detector import SEED, STRESS_SEED, perturb_track, selected_metrics, validation_policies


def training_arrays(records):
    rng = np.random.default_rng(SEED)
    sets = []
    for record in records:
        for xy in (record["xy_px"], perturb_track(record, rng)):
            for run, _, grid, raw, _, eligible in tcn.segments(record["times_s"], xy, record["image_size"]):
                times = grid + record["times_s"][run[0]]
                hits = record["hits_s"]
                d = np.abs(times[:, None] - hits).min(axis=1) if len(hits) else np.full(len(grid), np.inf)
                # A narrow pulse rewards a peak on the annotated frame. Uncertain neighboring
                # frames receive a softer target instead of another maximal positive label.
                y = np.exp(-.5 * (d / .038)**2).astype(np.float32)
                sets.append((raw, y, eligible.astype(np.float32)))
    observed = np.concatenate([x[m.astype(bool)] for x, _, m in sets])
    low, center, high = np.nanpercentile(observed, (10, 50, 90), axis=0).astype(np.float32)
    norm = dict(center=center, scale=np.maximum(high-low, .015))
    normalized = [(torch.from_numpy(tcn.normalized(raw, norm)), torch.from_numpy(y), torch.from_numpy(m))
                  for raw, y, m in sets]
    return normalized, norm


def train_epoch(network, sets, rng, optimizer, device):
    network.train()
    # Sort small random pools by length to limit padding without using target times.
    order = rng.permutation(len(sets)).tolist()
    batches = []
    for start in range(0, len(order), 128):
        pool = sorted(order[start:start+128], key=lambda i: len(sets[i][0]))
        batches.extend(pool[k:k+16] for k in range(0, len(pool), 16))
    rng.shuffle(batches)
    for batch in batches:
        features, targets, eligible = zip(*(sets[i] for i in batch))
        x, y, weights = [pad_sequence(part, batch_first=True).to(device) for part in (features, targets, eligible)]
        lengths = torch.tensor([len(item) for item in targets], device=device)
        support = torch.arange(y.shape[1], device=device)[None, :] < lengths[:, None]
        scores = network(x.transpose(1, 2), support[:, None, :])
        loss = F.binary_cross_entropy_with_logits(scores, y, pos_weight=y.new_tensor(3.5), reduction="none")
        loss = (loss * weights).sum() / weights.sum().clamp_min(1.)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 5.)
        optimizer.step()


def validate(data, model):
    model["network"].eval()
    sets = [[(r, tcn.score_segments(r["times_s"], runs, model)) for r, runs in group] for group in data]
    native, stress = (validation_policies(scored) for scored in sets)
    for row, stress_row in zip(native, stress):
        row["stress_macro_match_f1"] = stress_row["macro_match_f1"]
        row["stress_f1"] = stress_row["f1"]
        row["mean_macro_f1"] = (row["macro_match_f1"] + stress_row["macro_match_f1"]) / 2
    policy = max(native, key=objective)
    return policy, sets


def objective(row):
    return row["mean_macro_f1"], row["macro_match_f1"], row["score_cutoff"]


def train(output, device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    train_records, dev_records = (list(iter_rallies(split)) for split in ("train", "validation"))
    rng = np.random.default_rng(STRESS_SEED)
    dev_sets = [
        [(r, list(tcn.segments(r["times_s"], perturb_track(r, rng) if stress else r["xy_px"], r["image_size"])))
         for r in dev_records] for stress in (False, True)
    ]
    sets, norm = training_arrays(train_records)
    network = tcn.ContactTCN().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.005)
    model = dict(**norm, network=network)
    training_rng = np.random.default_rng(SEED)
    output.parent.mkdir(parents=True, exist_ok=True)
    review = dict(seed=SEED, stress_seed=STRESS_SEED, device=str(device), torch_version=str(torch.__version__),
                  train_matches=sorted({r["match"] for r in train_records}), train_rallies=len(train_records),
                  validation_matches=sorted({r["match"] for r in dev_records}), validation_rallies=len(dev_records),
                  selection="Checkpoints at epochs 6, 12, 18. Maximize the average native/stress per-match 100 ms F1, then native macro F1, then higher cutoff, as for the tree model.",
                  checkpoints={})
    best = None
    for epoch in range(1, 19):
        train_epoch(network, sets, training_rng, optimizer, device)
        if epoch in (6, 12, 18):
            policy, scored = validate(dev_sets, model)
            print(epoch, policy, flush=True)
            review["checkpoints"][epoch] = policy
            if best is None or objective(policy) > best:
                best = objective(policy)
                model.update({key: policy[key] for key in ("score_cutoff", "separation_s")})
                review.update(selected_epoch=epoch,
                              per_match=selected_metrics(scored[0], model), per_match_stress=selected_metrics(scored[1], model))
                np.savez_compressed(output, version=1, feature_count=tcn.hit_detector.FEATURE_COUNT, **norm,
                                    score_cutoff=policy["score_cutoff"], separation_s=policy["separation_s"],
                                    **{"param_"+key: value.detach().cpu().numpy() for key, value in network.state_dict().items()})
    review["model_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".validation.json").write_text(json.dumps(review, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Selected", review["selected_epoch"], review["model_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=tcn.DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    train(args.output, torch.device(args.device))
