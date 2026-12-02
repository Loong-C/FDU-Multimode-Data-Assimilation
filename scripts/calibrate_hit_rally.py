"""Calibrate serve decoding using only the two BFMD development matches."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from badminton import hit_rally_model as rhm
from badminton.event_scores import event_metrics
from scripts.train_hit_detector import STRESS_SEED, perturb_track
from scripts.train_hit_rally import (
    augment_raw_domain,
    iter_rich_rallies,
    pad_missing_context,
    score_validation_groups,
)


def evaluate(scored, model, policy):
    totals = {}
    first_found = 0
    exact = {50: 0, 100: 0}
    for rec, preds in scored:
        scores = rhm.composite_scores(
            preds, bounce_weight=float(model["bounce_weight"]),
            live_weight=float(model["live_weight"]), serve_boost=float(model["serve_boost"]),
        )
        events = rhm.decode_events(rec["times_s"], scores, preds, **policy)
        times = [e["time_s"] for e in events]
        for ms in (50, 100):
            metrics = event_metrics(rec["hits_s"], times, ms / 1000)
            counts = totals.setdefault((rec["match"], ms), np.zeros(3, dtype=int))
            counts += [metrics["tp"], metrics["fp"], metrics["fn"]]
            exact[ms] += int(metrics["fp"] == metrics["fn"] == 0)
            if ms == 100:
                first_found += int(any(i == 0 for i, _ in metrics["matches"]))
    rows = [dict(match=match, tolerance_ms=ms, tp=int(c[0]), fp=int(c[1]), fn=int(c[2]),
                 f1=float(2 * c[0] / max(1, 2 * c[0] + c[1] + c[2])))
            for (match, ms), c in sorted(totals.items())]
    return dict(per_match=rows, first_hits_found=first_found, rallies=len(scored),
                exact_rallies_100ms=exact[100], exact_rallies_50ms=exact[50],
                macro_f1_100ms=float(np.mean([r["f1"] for r in rows if r["tolerance_ms"] == 100])),
                macro_f1_50ms=float(np.mean([r["f1"] for r in rows if r["tolerance_ms"] == 50])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=rhm.DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=Path("data/work/hit_v2_probe/serve_calibration.json"))
    parser.add_argument("--context-padding", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = rhm.load_model(args.model, device="cuda" if torch.cuda.is_available() else "cpu")
    records = list(iter_rich_rallies("validation"))
    if args.context_padding:
        before_s = float(model.get("pre_serve_window_s", 0.5)) + 0.25
        records = [pad_missing_context(record, before_s=before_s) for record in records]
    stress_rng = np.random.default_rng(STRESS_SEED)
    raw_rng = np.random.default_rng(STRESS_SEED + 77)
    groups = [records, [dict(r, xy_px=perturb_track(r, stress_rng)) for r in records],
              [augment_raw_domain(r, raw_rng) for r in records]]
    scored = score_validation_groups(groups, model)
    print("Scored native, stress and raw-domain validation groups", flush=True)
    base_policy = {key: float(model[key]) for key in ("score_cutoff", "separation_s", "offset_gain")}
    trials = []
    policies = [base_policy]
    policies.extend(dict(base_policy, serve_cutoff=cutoff, serve_probability_min=probability)
                    for cutoff, probability in product((.10, .20, .30, .35, .40, .45), (.05, .15, .30, .50)))
    for i, policy in enumerate(policies):
        metrics = [evaluate(group, model, policy) for group in scored]
        objective = float(np.mean([.55 * m["macro_f1_100ms"] + .45 * m["macro_f1_50ms"] for m in metrics]))
        trial = dict(policy=policy, objective=objective, native=metrics[0], stress=metrics[1], raw_domain=metrics[2])
        trials.append(trial)
        print(i, policy, "objective", round(objective, 5), "first", metrics[0]["first_hits_found"], flush=True)
    best = max(trials, key=lambda row: row["objective"])
    report = dict(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  selection_split="validation", context_padding=args.context_padding,
                  baseline=trials[0], selected=best, trials=trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(best, indent=2), flush=True)


if __name__ == "__main__":
    main()
