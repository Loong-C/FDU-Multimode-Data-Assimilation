"""Train a 2-seed RallyHitNet ensemble on the 5 BFMD training matches and select policy on the 2 validation matches.

Uses manual hit, serve, bounce, and net_hit annotations from BFMD shot_type.json
strictly as training targets, plus native, standard-stress, and physics-faithful
raw-video domain augmentations (ceiling clipping, contact motion-blur dropouts,
pre-serve occlusion/preparation, and 25 Hz frame-rate resampling).
"""

import argparse
import copy
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from badminton import hit_kinematics as kin
from badminton import hit_rally_model as rhm
from badminton.event_scores import event_metrics
from scripts.hit_training_data import FPS, IMAGE_SIZE, RAW, _entries, _read, _track
from scripts.train_hit_detector import SEED, STRESS_SEED, match_count, perturb_track


ENSEMBLE_SEEDS = (SEED, SEED + 10000)


def pad_missing_context(record, before_s=0.75, after_s=0.25):
    """Supply absent background context without exposing annotated rally edges."""
    times = np.asarray(record["times_s"], dtype=float)
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 1.0 / FPS
    before = int(round(before_s / dt))
    after = int(round(after_s / dt))
    shift = before * dt
    clock = np.concatenate((times[0] + np.arange(before) * dt, times + shift,
                            times[-1] + shift + np.arange(1, after + 1) * dt))
    xy = np.pad(record["xy_px"], ((before, after), (0, 0)), constant_values=np.nan)
    return dict(record, times_s=clock, xy_px=xy, hits_s=record["hits_s"] + shift,
                bounces_s=record["bounces_s"] + shift)


def _rich_labels(source):
    windows = set()
    hits = set()
    bounces = set()
    for ann in source["annotations"]:
        for row in ann["result"]:
            if row.get("origin") != "manual":
                continue
            labels = row["value"]["timelinelabels"]
            for iv in row["value"]["ranges"]:
                s, e = iv["start"], iv["end"]
                if "Rally" in labels:
                    windows.add((s, e))
                if "hit" in labels:
                    hits.add(s)
                if "bounce" in labels or "net_hit" in labels:
                    bounces.add((s + e) // 2)
    return sorted(windows), np.array(sorted(hits), dtype=int), np.array(sorted(bounces), dtype=int)


def iter_rich_rallies(split, raw_root=RAW):
    """Yield rallies with hits_s and bounces_s (bounces used only for training targets)."""
    for tag, entry in _entries(split):
        windows, hits, bounces = _rich_labels(_read(raw_root, tag, "shot_type", entry))
        frames, valid, centers = _track(_read(raw_root, tag, "shuttle", entry))
        length = max(windows[-1][1], int(frames.max()) + 1)
        xy = np.full((length, 2), np.nan)
        xy[frames[valid]] = centers[valid]
        for num, (lo, hi) in enumerate(windows):
            h_sub = hits[(lo <= hits) & (hits < hi)]
            b_sub = bounces[(lo <= bounces) & (bounces < hi)]
            yield dict(
                id=f"{tag}/{num:03d}",
                match=tag,
                split=split,
                fps=FPS,
                image_size=IMAGE_SIZE,
                times_s=np.arange(hi - lo, dtype=float) / FPS,
                xy_px=xy[lo:hi].copy(),
                hits_s=(h_sub - lo) / FPS,
                bounces_s=(b_sub - lo) / FPS,
            )


def augment_raw_domain(record, rng, *, allow_25fps=True,
                       max_serve_delay_s=0.26, long_serve_delay_probability=0.0):
    """Simulate raw-MP4 TrackNetV3 artifacts: ceiling clipping, smash/occlusion gaps,
    delayed serve visibility, held-in-hand stationary serve prefix, and 25 fps clocks.
    """
    if not 0.0 <= long_serve_delay_probability <= 1.0:
        raise ValueError("Long serve delay probability must lie in [0, 1]")
    if long_serve_delay_probability > 0 and (not np.isfinite(max_serve_delay_s) or max_serve_delay_s <= .30):
        raise ValueError("Long serve delays require a finite maximum above 0.30 seconds")
    t = np.asarray(record["times_s"], dtype=float).copy()
    xy = np.asarray(record["xy_px"], dtype=float).copy()
    w, h = record["image_size"]
    hits_s = np.asarray(record["hits_s"], dtype=float).copy()
    bounces_s = np.asarray(record["bounces_s"], dtype=float).copy()

    if allow_25fps and rng.random() < 0.38 and t[-1] > 0.5:
        t_new = np.arange(0.0, t[-1] - 1e-9, 1.0 / 25.0)
        vis = np.isfinite(xy).all(axis=1)
        xy_new = np.full((len(t_new), 2), np.nan)
        if vis.sum() >= 3:
            idx_near = np.searchsorted(t, t_new).clip(0, len(t) - 1)
            idx_prev = (idx_near - 1).clip(0, len(t) - 1)
            both_vis = vis[idx_prev] & vis[idx_near] & ((t[idx_near] - t[idx_prev]) <= 0.05)
            alpha = np.where(both_vis, (t_new - t[idx_prev]) / np.maximum(t[idx_near] - t[idx_prev], 1e-6), 0.0)
            interp = xy[idx_prev] + alpha[:, None] * (xy[idx_near] - xy[idx_prev])
            one_vis = vis[idx_near] & (np.abs(t[idx_near] - t_new) <= 0.022)
            xy_new = np.where(both_vis[:, None], interp, np.where(one_vis[:, None], xy[idx_near], np.nan))
        t, xy = t_new, xy_new

    xy += rng.normal(0.0, rng.uniform(1.0, 3.2), xy.shape)

    if rng.random() < 0.45:
        y_ceil = rng.uniform(0.06, 0.24) * h
        xy[xy[:, 1] < y_ceil] = np.nan

    for hs in hits_s[1:]:
        if rng.random() < 0.32:
            pre = rng.uniform(0.0, 0.045)
            post = rng.uniform(0.06, 0.22)
            xy[(t >= hs - pre) & (t <= hs + post)] = np.nan

    if len(hits_s) > 0:
        r_choice = rng.random()
        if r_choice < 0.38:
            # Delayed serve visibility (shuttle hidden in hand until 2..8 frames after impact)
            delay = rng.uniform(0.05, 0.26)
            if long_serve_delay_probability > 0:
                # Reuse this draw so every later augmentation receives the same
                # RNG state as the short-delay protocol.
                quantile = (delay - .05) / .21
                if quantile <= long_serve_delay_probability:
                    delay = .30 + (max_serve_delay_s - .30) * quantile / long_serve_delay_probability
                else:
                    delay = .05 + .21 * (quantile - long_serve_delay_probability) / (1.0 - long_serve_delay_probability)
            xy[t < hits_s[0] + delay] = np.nan
        elif r_choice < 0.65:
            # Visible stationary held shuttle for 0.4..1.2s right before serve launch (like Fuzhou 2_02_05!)
            dt = float(np.median(np.diff(t)))
            vis_after = np.flatnonzero((t >= hits_s[0]) & np.isfinite(xy).all(axis=1))
            if len(vis_after):
                hold_pt = xy[vis_after[0]]
                hold_n = int(round(rng.uniform(0.45, 1.10) / dt))
                pre_t = np.arange(hold_n, dtype=float) * dt
                shift = hold_n * dt
                hold_xy = hold_pt[None, :] + rng.normal(0.0, 1.8, (hold_n, 2))
                hold_xy[rng.random(hold_n) < 0.15] = np.nan
                t = np.concatenate([pre_t, t + shift])
                xy = np.vstack([hold_xy, xy])
                hits_s = hits_s + shift
                bounces_s = bounces_s + shift

    xy[rng.random(len(t)) < rng.uniform(0.03, 0.14)] = np.nan
    if rng.random() < 0.28 and len(t) > 15:
        g0 = int(rng.integers(2, len(t) - 5))
        glen = int(rng.integers(1, 4))
        corner = np.array([rng.choice([180.0, 1080.0]), rng.uniform(8.0, 35.0)])
        xy[g0 : g0 + glen] = corner + rng.normal(0, 2.0, (glen, 2))

    return dict(
        id=record["id"],
        match=record["match"],
        image_size=record["image_size"],
        times_s=t,
        xy_px=xy,
        hits_s=hits_s,
        bounces_s=bounces_s,
    )


def build_sequence_targets(t_sub, hits_s, bounces_s):
    """Construct (L, 6) target tensor: [y_hit, y_serve, y_bounce, y_live, y_offset, w_offset]."""
    L = len(t_sub)
    if len(hits_s):
        diff = hits_s[None, :] - t_sub[:, None]
        nearest_idx = np.argmin(np.abs(diff), axis=1)
        signed_dt = diff[np.arange(L), nearest_idx]
        d_hit = np.abs(signed_dt)
        y_hit = np.exp(-0.5 * (d_hit / 0.028) ** 2)
        d_serve = np.abs(t_sub - hits_s[0])
        y_serve = np.exp(-0.5 * (d_serve / 0.035) ** 2)
        y_live = ((t_sub >= hits_s[0] - 0.035) & (t_sub <= hits_s[-1] + 0.035)).astype(np.float32)
        w_off = (d_hit <= 0.072).astype(np.float32)
        y_off = np.clip(signed_dt, -0.08, 0.08).astype(np.float32)
    else:
        y_hit = np.zeros(L, dtype=np.float32)
        y_serve = np.zeros(L, dtype=np.float32)
        y_live = np.zeros(L, dtype=np.float32)
        w_off = np.zeros(L, dtype=np.float32)
        y_off = np.zeros(L, dtype=np.float32)

    if len(bounces_s):
        d_b = np.abs(t_sub[:, None] - bounces_s[None, :]).min(axis=1)
        y_bounce = np.exp(-0.5 * (d_b / 0.038) ** 2).astype(np.float32)
    else:
        y_bounce = np.zeros(L, dtype=np.float32)

    return np.column_stack((y_hit, y_serve, y_bounce, y_live, y_off, w_off)).astype(np.float32)


def build_training_dataset(records, pre_serve_window_s=kin.PRE_SERVE_WINDOW_S):
    rng_stress = np.random.default_rng(SEED)
    rng_raw1 = np.random.default_rng(SEED + 101)
    rng_raw2 = np.random.default_rng(SEED + 202)

    raw_runs = []
    for rec in records:
        variants = [
            rec,
            dict(rec, xy_px=perturb_track(rec, rng_stress)),
            augment_raw_domain(rec, rng_raw1, allow_25fps=True),
            augment_raw_domain(rec, rng_raw2, allow_25fps=True),
        ]
        for v in variants:
            for _, t_sub, f_sub, _ in rhm.macro_runs(
                v["times_s"], v["xy_px"], v["image_size"], pre_serve_window_s=pre_serve_window_s
            ):
                targets = build_sequence_targets(t_sub, v["hits_s"], v["bounces_s"])
                raw_runs.append((t_sub, f_sub, targets))

    sample_pool = np.concatenate([f for _, f, _ in raw_runs[::2]], axis=0)
    low, center, high = np.nanpercentile(sample_pool, (10, 50, 90), axis=0).astype(np.float32)
    norm = dict(center=center, scale=np.maximum(high - low, 0.015).astype(np.float32))
    norm["pre_serve_window_s"] = pre_serve_window_s

    encoded = [
        (torch.from_numpy(rhm.encode_inputs(t_sub, f_sub, norm)), torch.from_numpy(targets))
        for t_sub, f_sub, targets in raw_runs
    ]
    return encoded, norm


def compute_loss(out, targets, mask):
    y_hit = targets[:, :, 0]
    y_serve = targets[:, :, 1]
    y_bounce = targets[:, :, 2]
    y_live = targets[:, :, 3]
    y_off = targets[:, :, 4]
    w_off = targets[:, :, 5] * mask

    p_hit = torch.sigmoid(out[:, :, 0])
    pt = torch.where(y_hit >= 0.5, p_hit, 1.0 - p_hit)
    focal = (1.0 - pt).clamp(0.05, 1.0) ** 1.35
    pos_w_hit = torch.where(y_hit > 0.25, 4.2, 1.0)
    loss_hit = F.binary_cross_entropy_with_logits(out[:, :, 0], y_hit, reduction="none") * pos_w_hit * focal

    loss_serve = F.binary_cross_entropy_with_logits(
        out[:, :, 1], y_serve, pos_weight=out.new_tensor(6.0), reduction="none"
    )
    loss_bounce = F.binary_cross_entropy_with_logits(
        out[:, :, 2], y_bounce, pos_weight=out.new_tensor(5.0), reduction="none"
    )
    loss_live = F.binary_cross_entropy_with_logits(out[:, :, 3], y_live, reduction="none")

    pred_off = 0.08 * torch.tanh(out[:, :, 4])
    loss_off = F.smooth_l1_loss(pred_off, y_off, beta=0.015, reduction="none")

    denom = mask.sum().clamp_min(1.0)
    return (
        1.00 * (loss_hit * mask).sum() / denom
        + 0.30 * (loss_serve * mask).sum() / denom
        + 0.35 * (loss_bounce * mask).sum() / denom
        + 0.20 * (loss_live * mask).sum() / denom
        + 6.00 * (loss_off * w_off).sum() / w_off.sum().clamp_min(1.0)
    )


def train_epoch(net, dataset, rng, optimizer, scheduler, device):
    net.train()
    order = rng.permutation(len(dataset)).tolist()
    batches = []
    for s in range(0, len(order), 256):
        pool = sorted(order[s : s + 256], key=lambda i: len(dataset[i][0]))
        batches.extend(pool[k : k + 32] for k in range(0, len(pool), 32))
    rng.shuffle(batches)

    total_loss = 0.0
    for b_idx in batches:
        xs, ys = zip(*(dataset[i] for i in b_idx))
        lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
        x_pad = pad_sequence(xs, batch_first=True).to(device)
        y_pad = pad_sequence(ys, batch_first=True).to(device)
        mask = (torch.arange(x_pad.shape[1], device=device)[None, :] < lengths.to(device)[:, None]).float()

        out = net(x_pad, lengths)
        loss = compute_loss(out, y_pad, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
        optimizer.step()
        total_loss += float(loss.item())
    scheduler.step()
    return total_loss / max(len(batches), 1)


@torch.inference_mode()
def score_validation_groups(dev_groups, model):
    scored = []
    for group in dev_groups:
        rows = []
        for rec in group:
            preds = rhm.score_track(rec["times_s"], rec["xy_px"], rec["image_size"], model)
            rows.append((rec, preds))
        scored.append(rows)
    return scored


def evaluate_policy_grid(scored_groups):
    cutoffs = (0.40, 0.45, 0.50, 0.55, 0.60)
    separations = (0.22, 0.25)
    bounce_weights = (0.40, 0.60)
    live_weights = (0.22, 0.35)
    serve_boosts = (0.25,)
    offset_gains = (0.0, 0.70)

    best_key = None
    best_policy = None

    top_aux = []
    for bw, lw, sb, og in product(bounce_weights, live_weights, serve_boosts, offset_gains):
        f1_100s, f1_50s = [], []
        for grp in scored_groups:
            m_100, m_50 = {}, {}
            for rec, preds in grp:
                sc = rhm.composite_scores(preds, bounce_weight=bw, live_weight=lw, serve_boost=sb)
                ev = rhm.decode_events(rec["times_s"], sc, preds, score_cutoff=0.48, separation_s=0.24, offset_gain=og)
                pt = np.array([e["time_s"] for e in ev], dtype=float)
                ref = rec["hits_s"]
                m_100.setdefault(rec["match"], np.zeros(3, int))
                m_50.setdefault(rec["match"], np.zeros(3, int))
                m_100[rec["match"]] += (match_count(ref, pt, 0.10), len(pt), len(ref))
                m_50[rec["match"]] += (match_count(ref, pt, 0.05), len(pt), len(ref))
            f1_100s.append(float(np.mean([2 * c / max(p + r, 1) for c, p, r in m_100.values()])))
            f1_50s.append(float(np.mean([2 * c / max(p + r, 1) for c, p, r in m_50.values()])))
        score = 0.55 * float(np.mean(f1_100s)) + 0.45 * float(np.mean(f1_50s))
        top_aux.append((score, bw, lw, sb, og))
    top_aux.sort(reverse=True)

    for _, bw, lw, sb, og in top_aux[:3]:
        for sep in separations:
            decoded_by_grp = []
            for grp in scored_groups:
                grp_dec = []
                for rec, preds in grp:
                    sc = rhm.composite_scores(preds, bounce_weight=bw, live_weight=lw, serve_boost=sb)
                    ev = rhm.decode_events(rec["times_s"], sc, preds, score_cutoff=min(cutoffs), separation_s=sep, offset_gain=og)
                    grp_dec.append((rec, ev))
                decoded_by_grp.append(grp_dec)

            for cut in cutoffs:
                g_100, g_50 = [], []
                for grp_dec in decoded_by_grp:
                    m_100, m_50 = {}, {}
                    for rec, ev in grp_dec:
                        pt = np.array([e["time_s"] for e in ev if e["score"] >= cut], dtype=float)
                        ref = rec["hits_s"]
                        m_100.setdefault(rec["match"], np.zeros(3, int))
                        m_50.setdefault(rec["match"], np.zeros(3, int))
                        m_100[rec["match"]] += (match_count(ref, pt, 0.10), len(pt), len(ref))
                        m_50[rec["match"]] += (match_count(ref, pt, 0.05), len(pt), len(ref))
                    g_100.append(float(np.mean([2 * c / max(p + r, 1) for c, p, r in m_100.values()])))
                    g_50.append(float(np.mean([2 * c / max(p + r, 1) for c, p, r in m_50.values()])))
                mean_100 = float(np.mean(g_100))
                mean_50 = float(np.mean(g_50))
                composite_obj = 0.55 * mean_100 + 0.45 * mean_50
                key = (composite_obj, g_100[0], g_50[0], cut)
                if best_key is None or key > best_key:
                    best_key = key
                    best_policy = dict(
                        score_cutoff=cut,
                        separation_s=sep,
                        bounce_weight=bw,
                        live_weight=lw,
                        serve_boost=sb,
                        offset_gain=og,
                        objective=composite_obj,
                        native_macro_f1_100ms=g_100[0],
                        native_macro_f1_50ms=g_50[0],
                        stress_macro_f1_100ms=g_100[1],
                        raw_aug_macro_f1_100ms=g_100[2],
                        raw_aug_macro_f1_50ms=g_50[2],
                    )
    return best_policy


def detailed_dev_metrics(scored_group, policy):
    by_key = {}
    first_found, first_tot = 0, 0
    exact_100, exact_50, tot_rallies = 0, 0, 0
    for rec, preds in scored_group:
        sc = rhm.composite_scores(
            preds,
            bounce_weight=policy["bounce_weight"],
            live_weight=policy["live_weight"],
            serve_boost=policy["serve_boost"],
        )
        ev = rhm.decode_events(
            rec["times_s"],
            sc,
            preds,
            score_cutoff=policy["score_cutoff"],
            separation_s=policy["separation_s"],
            offset_gain=policy["offset_gain"],
        )
        pt = [e["time_s"] for e in ev]
        tot_rallies += 1
        for tol in (0.05, 0.10):
            m = event_metrics(rec["hits_s"], pt, tol)
            d = by_key.setdefault((rec["match"], tol), dict(tp=0, fp=0, fn=0, errs=[]))
            d["tp"] += m["tp"]
            d["fp"] += m["fp"]
            d["fn"] += m["fn"]
            d["errs"].extend(m["signed_error_s"])
            if tol == 0.10:
                if len(rec["hits_s"]) > 0:
                    first_tot += 1
                    first_found += int(any(i == 0 for i, _ in m["matches"]))
                exact_100 += int(m["fp"] == 0 and m["fn"] == 0)
            else:
                exact_50 += int(m["fp"] == 0 and m["fn"] == 0)
    rows = []
    for (match, tol), d in sorted(by_key.items()):
        tp, fp, fn = d["tp"], d["fp"], d["fn"]
        errs = d["errs"]
        rows.append(
            dict(
                match=match,
                tolerance_s=tol,
                tp=tp,
                fp=fp,
                fn=fn,
                precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn),
                f1=2 * tp / max(1, 2 * tp + fp + fn),
                mae_ms=float(1000.0 * np.mean(np.abs(errs))) if errs else None,
            )
        )
    return dict(
        per_match=rows,
        first_hit_recall_100ms=first_found / max(1, first_tot),
        first_hits_found=first_found,
        first_hits_total=first_tot,
        exact_rallies_100ms=exact_100,
        exact_rallies_50ms=exact_50,
        rallies=tot_rallies,
    )


def train_single_member(member_seed, dataset, norm, dev_groups, epochs, device, *, norm_scope="temporal",
                        gru_training_backend="auto"):
    torch.manual_seed(member_seed)
    np.random.seed(member_seed)
    net = rhm.RallyHitNet(norm_scope=norm_scope, gru_training_backend=gru_training_backend).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1.3e-3, weight_decay=1.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1.2e-4)
    rng = np.random.default_rng(member_seed)

    eval_epochs = {e for e in (6, 8, 10, 12, epochs) if e <= epochs}
    best_obj = None
    best_state = None
    best_ep = None
    history = {}

    model_wrap = dict(**norm, networks=[net])
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        loss_val = train_epoch(net, dataset, rng, optimizer, scheduler, device)
        if epoch in eval_epochs:
            net.eval()
            scored = score_validation_groups(dev_groups, model_wrap)
            pol = evaluate_policy_grid(scored)
            history[str(epoch)] = pol
            print(
                f"[Seed {member_seed}] Ep {epoch:2d} ({time.perf_counter()-t0:.1f}s) | loss={loss_val:.4f} | "
                f"obj={pol['objective']:.4f} | nat100={pol['native_macro_f1_100ms']:.4f} "
                f"nat50={pol['native_macro_f1_50ms']:.4f} | raw100={pol['raw_aug_macro_f1_100ms']:.4f}",
                flush=True,
            )
            if best_obj is None or pol["objective"] > best_obj:
                best_obj = pol["objective"]
                best_ep = epoch
                best_state = copy.deepcopy(net.state_dict())
        else:
            print(f"[Seed {member_seed}] Ep {epoch:2d} ({time.perf_counter()-t0:.1f}s) | loss={loss_val:.4f}", flush=True)

    net.load_state_dict(best_state)
    net.eval()
    return net, best_ep, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=rhm.DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--context-padding", action="store_true",
                        help="Include missing pre/post context for deployment-like macro-segments")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pre-serve-window", type=float, default=kin.PRE_SERVE_WINDOW_S)
    parser.add_argument("--norm-scope", choices=rhm.NORM_VERSIONS, default="temporal",
                        help="Normalize each channel group across time or separately at each source frame")
    parser.add_argument("--gru-training-backend", choices=rhm.GRU_TRAINING_BACKENDS, default="auto",
                        help="Auto avoids the observed Windows CUDA cuDNN training/dropout exit failure; cudnn reproduces the legacy path")
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)

    t0 = time.perf_counter()
    train_records = list(iter_rich_rallies("train"))
    dev_records = list(iter_rich_rallies("validation"))
    if args.context_padding:
        before_s = args.pre_serve_window + 0.25
        train_records = [pad_missing_context(r, before_s=before_s) for r in train_records]
        dev_records = [pad_missing_context(r, before_s=before_s) for r in dev_records]
    print(f"Loaded {len(train_records)} train rallies, {len(dev_records)} validation rallies in {time.perf_counter()-t0:.2f}s", flush=True)

    t1 = time.perf_counter()
    dataset, norm = build_training_dataset(train_records, pre_serve_window_s=args.pre_serve_window)
    print(f"Built {len(dataset)} multi-domain sequence runs (F={kin.FEATURE_COUNT}) in {time.perf_counter()-t1:.2f}s", flush=True)

    stress_rng = np.random.default_rng(STRESS_SEED)
    raw_dev_rng = np.random.default_rng(STRESS_SEED + 77)
    dev_groups = [
        dev_records,
        [dict(r, xy_px=perturb_track(r, stress_rng)) for r in dev_records],
        [augment_raw_domain(r, raw_dev_rng, allow_25fps=True) for r in dev_records],
    ]

    members = []
    member_meta = []
    for m_seed in ENSEMBLE_SEEDS:
        net, best_ep, hist = train_single_member(m_seed, dataset, norm, dev_groups, args.epochs, device,
                                                norm_scope=args.norm_scope,
                                                gru_training_backend=args.gru_training_backend)
        members.append(net)
        member_meta.append(dict(seed=m_seed, selected_epoch=best_ep, checkpoints=hist,
                                gru_training_backend=net.gru_backend_info(device, training=True)))

    # Jointly evaluate the 2-seed ensemble on validation and lock operating policy
    ens_model = dict(**norm, networks=members)
    scored_ens = score_validation_groups(dev_groups, ens_model)
    ens_policy = evaluate_policy_grid(scored_ens)
    print("\n=== 2-SEED ENSEMBLE VALIDATION POLICY ===", flush=True)
    print(json.dumps(ens_policy, indent=2), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rhm.save_model(args.output, members, norm, ens_policy)

    model_sha = hashlib.sha256(args.output.read_bytes()).hexdigest()
    review = dict(
        context_padding=args.context_padding,
        pre_serve_window_s=args.pre_serve_window,
        padding_aware_normalization=True,
        norm_scope=args.norm_scope,
        training_gru_backend=args.gru_training_backend,
        model_version=rhm.NORM_VERSIONS[args.norm_scope],
        ensemble_seeds=list(ENSEMBLE_SEEDS),
        stress_seed=STRESS_SEED,
        device=str(device),
        torch_version=str(torch.__version__),
        feature_count=kin.FEATURE_COUNT,
        train_matches=sorted({r["match"] for r in train_records}),
        validation_matches=sorted({r["match"] for r in dev_records}),
        members=member_meta,
        selected_policy=ens_policy,
        validation_native=detailed_dev_metrics(scored_ens[0], ens_policy),
        validation_stress=detailed_dev_metrics(scored_ens[1], ens_policy),
        validation_raw_domain=detailed_dev_metrics(scored_ens[2], ens_policy),
        model_sha256=model_sha,
    )
    val_out = args.output.with_suffix(".validation.json")
    val_out.write_text(json.dumps(review, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Saved ensemble model:", args.output, model_sha, flush=True)
    print("Ensemble Native Validation:", json.dumps(review["validation_native"], indent=2), flush=True)


if __name__ == "__main__":
    main()
