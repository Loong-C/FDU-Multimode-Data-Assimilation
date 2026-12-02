"""Predefined finer decoder grid on the two original BFMD validation sources."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from badminton import hit_rally_model as rally
from scripts import train_hit_rally as train
from scripts.probe_hit_mixed_norm import KEYS, ROOT, camera_windows, full_clock, native_clips
from scripts.stage7_fetch_tracknet import digest
from scripts.train_hit_detector import STRESS_SEED, match_count, perturb_track

WEIGHTS = {
    "frame6": (
        "rally_hit_promoted_frame.npz",
        "e47cc193db24db4fe33c5e75f96bd01ba600ad3236e46dac8eead45e69ca8038",
    ),
    "frame12": (
        "rally_hit_promoted_frame12.npz",
        "f489c3e1c0df201cdfaee6a7685da008f0f948ea13d5fc03fdf29536b5bf1d15",
    ),
}
CUTOFFS = np.arange(350, 651, 5) / 1000.0
AUX = tuple(product((0.4, 0.6), (0.22, 0.35), (0.25,), (0.0, 0.7), (0.22, 0.25)))
OBJECTIVE = "0.55*mean(group macro-match F1@100ms)+0.45*mean(group macro-match F1@50ms)"


def head_rows(model):
    dev = [
        train.pad_missing_context(r, before_s=model["pre_serve_window_s"] + 0.25)
        for r in train.iter_rich_rallies("validation")
    ]
    rng = np.random.default_rng(STRESS_SEED)
    raw_rng = np.random.default_rng(STRESS_SEED + 77)
    groups = [
        dev,
        [dict(r, xy_px=perturb_track(r, rng)) for r in dev],
        [train.augment_raw_domain(r, raw_rng) for r in dev],
    ]
    return train.score_validation_groups(groups, model)


def counts(t, ref, h, score, sep, offset):
    """Exactly decode once per distinct surviving peak set on this one rally."""

    def decode(cut):
        return rally.decode_events(t, score, h, score_cutoff=float(cut), separation_s=sep, offset_gain=offset)

    floor = decode(CUTOFFS[0])
    peak_scores = np.array([e["score"] for e in floor])
    levels = np.searchsorted(np.sort(peak_scores), CUTOFFS, side="left")
    out = np.zeros((len(CUTOFFS), 4), dtype=np.int64)
    for level, first in zip(*np.unique(levels, return_index=True)):
        ev = floor if first == 0 else decode(CUTOFFS[first])
        # Score-ordered NMS cannot gain a higher-scoring surviving peak by dropping lower scores.
        # Recompute offset alignment whenever the surviving peak set changes.
        expected = [e["peak_frame"] for e in floor if e["score"] >= CUTOFFS[first]]
        if [e["peak_frame"] for e in ev] != expected:
            raise AssertionError("NMS changed nonmonotonically across score cutoffs")
        times = np.array([e["time_s"] for e in ev], dtype=float)
        out[levels == level] = [
            match_count(ref, times, 0.10),
            match_count(ref, times, 0.05),
            len(times),
            len(ref),
        ]
    return out


def select(model, original):
    groups = head_rows(model)
    names = sorted({r["match"] for r, _ in groups[0]})
    if len(names) != 2 or len(groups[0]) != 140:
        raise ValueError("Expected the original two-match validation groups")
    all_rows = []
    best_key = None
    best = None
    for bw, lw, sb, offset, sep in AUX:
        totals = np.zeros((3, 2, len(CUTOFFS), 4), dtype=np.int64)
        for j, rows in enumerate(groups):
            for rec, h in rows:
                score = rally.composite_scores(h, bounce_weight=bw, live_weight=lw, serve_boost=sb)
                totals[j, names.index(rec["match"])] += counts(
                    rec["times_s"], rec["hits_s"], h, score, sep, offset
                )
        denom = np.maximum(1, totals[:, :, :, 2] + totals[:, :, :, 3])
        f100 = (2 * totals[:, :, :, 0] / denom).mean(1)
        f50 = (2 * totals[:, :, :, 1] / denom).mean(1)
        for i, cut in enumerate(CUTOFFS):
            policy = dict(
                score_cutoff=float(cut),
                separation_s=sep,
                bounce_weight=bw,
                live_weight=lw,
                serve_boost=sb,
                offset_gain=offset,
            )
            obj = float(0.55 * f100[:, i].mean() + 0.45 * f50[:, i].mean())
            key = (obj, float(f100[0, i]), float(f50[0, i]), float(cut))
            row = dict(
                policy=policy,
                objective=obj,
                native_stress_raw_f1_100=f100[:, i].tolist(),
                native_stress_raw_f1_50=f50[:, i].tolist(),
            )
            if best_key is None or key > best_key:
                best_key, best = key, row
            all_rows.append(row)
    stored = next(row for row in all_rows if row["policy"] == original)
    # A direct pass with the unchanged official decoder and matching function,
    # independent of plateau caching, confirms both original and selected rows.
    for row in (stored, best):
        pol = row["policy"]
        counts_direct = np.zeros((3, 2, 4))
        for j, g in enumerate(groups):
            for rec, h in g:
                ss = rally.composite_scores(
                    h, **{k: pol[k] for k in ("bounce_weight", "live_weight", "serve_boost")}
                )
                det = rally.decode_events(
                    rec["times_s"],
                    ss,
                    h,
                    **{k: pol[k] for k in ("score_cutoff", "separation_s", "offset_gain")},
                )
                pt = np.array([e["time_s"] for e in det])
                ref = rec["hits_s"]
                counts_direct[j, names.index(rec["match"])] += [
                    match_count(ref, pt, 0.10),
                    match_count(ref, pt, 0.05),
                    len(pt),
                    len(ref),
                ]
        for k, tol in enumerate((100, 50)):
            actual = (2 * counts_direct[:, :, k] / (counts_direct[:, :, 2] + counts_direct[:, :, 3])).mean(1)
            assert np.allclose(actual, row[f"native_stress_raw_f1_{tol}"], atol=1.0e-12, rtol=0)
    return dict(
        matches=names,
        rallies_per_group=[len(g) for g in groups],
        objective_formula=OBJECTIVE,
        tie_order=["objective", "native_100ms", "native_50ms", "higher_cutoff", "first_aux_in_fixed_order"],
        cutoffs=CUTOFFS.tolist(),
        aux_order=[list(a) for a in AUX],
        original=stored,
        selected=best,
        evaluated=len(all_rows),
        rows=all_rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=WEIGHTS, required=True)
    p.add_argument("--stage", choices=("select", "native", "windows", "full"), required=True)
    p.add_argument("--output-dir", type=Path, default=ROOT / "data/work/hit_decoder_fine")
    args = p.parse_args()
    fn, expected = WEIGHTS[args.model]
    path = ROOT / "results/hit_detection" / fn
    if digest(path) != expected:
        raise ValueError("Checkpoint identity mismatch")
    torch.set_num_threads(2)
    model = rally.load_model(path)
    original = {k: float(model[k]) for k in KEYS}
    folder = args.output_dir / args.model
    folder.mkdir(parents=True, exist_ok=True)
    frozen = folder / "policy.json"
    info = dict(
        model_sha256=expected,
        norm_scope=model["norm_scope"],
        stage=args.stage,
        scope="Opened training clips and existing two-match validation. No independent validation claim.",
        script_lf_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    )
    if args.stage == "select":
        out = frozen
        info.update(select(model, original))
        print(args.model, info["original"], info["selected"], flush=True)
    else:
        policy = json.loads(frozen.read_bytes())
        assert policy["model_sha256"] == expected and policy["original"]["policy"] == original
        policies = {"original": original, "validation_fine": policy["selected"]["policy"]}
        out = folder / (args.stage + ".json")
        info.update(
            frozen_policy_sha256=digest(frozen),
            policies=policies,
            results={"native": native_clips, "windows": camera_windows, "full": full_clock}[args.stage](
                model, policies
            ),
        )
        print(args.model, args.stage, policies, flush=True)
    out.write_text(json.dumps(info, separators=(",", ":"), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
