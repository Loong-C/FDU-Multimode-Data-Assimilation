"""Experimental interval head evidence, isolated by automatic camera/clock cuts."""

import numpy as np
import torch
from torch import nn
from torch.nn.functional import pad

from . import hit_temporal_calibration as context, hit_trajectory_fusion as trajectory


VERSION = "pooled-head-context-v1"
EDGES_S = (-3.2, -1.6, -.8, -.4, -.2, -.1, 0., .1, .2, .4, .8, 1.6, 3.2)
WIDTH = (len(EDGES_S) - 1) * len(context.HEADS) * 2
MODES = ("points", "near", "extended")
NEAR_MASK = np.repeat([lo >= -.8 and hi <= .8 for lo, hi in zip(EDGES_S[:-1], EDGES_S[1:])], 8)


def pooled_heads(times_s, preds, main_view=None):
    """Max/mean normalized head logits in half-open relative time bins.

    Empty bins are zero. Excluded camera frames and gaps above 50 ms split the
    evidence. There is no label, manual rally boundary or candidate expansion.
    A 1 ns boundary tolerance assigns near-boundary timestamps to the right bin.
    """
    t = np.asarray(times_s, dtype=float)
    n = len(t)
    view = np.ones(n, dtype=bool) if main_view is None else np.asarray(main_view)
    arrays = [np.asarray(preds[key]) for key in context.HEADS]
    if (t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or view.shape != (n,) or view.dtype != bool
            or any(a.shape != (n,) or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)) for a in arrays)):
        raise ValueError("Expected increasing native times, boolean camera flags and finite head probabilities")
    p = np.clip(np.column_stack(arrays), 1e-6, 1 - 1e-6)
    heads = (np.clip(np.log(p / (1 - p)), -8, 8) / 4).astype(np.float32)
    out = np.zeros((n, WIDTH), dtype=np.float32)
    rows = np.flatnonzero(view)
    if not len(rows):
        return out
    splits = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > .050000001)) + 1
    for run in np.split(rows, splits):
        clock, values = t[run], heads[run]
        prefix = np.vstack((np.zeros((1, len(context.HEADS))), np.cumsum(values, axis=0, dtype=float)))
        # Sparse range maxima make irregular-clock queries independent of FPS.
        maxima = [values]
        for b, (lo, hi) in enumerate(zip(EDGES_S[:-1], EDGES_S[1:])):
            left = np.searchsorted(clock, clock + lo - 1e-9)
            right = np.searchsorted(clock, clock + hi - 1e-9)
            count = right - left
            active = np.flatnonzero(count > 0)
            if not len(active):
                continue
            levels = np.floor(np.log2(count[active])).astype(int)
            while len(maxima) <= levels.max():
                half = 1 << (len(maxima) - 1)
                previous = maxima[-1]
                maxima.append(np.maximum(previous[:-half], previous[half:]))
            offset = b * 8
            for level in np.unique(levels):
                chosen = active[levels == level]
                out[run[chosen], offset:offset + 4] = np.maximum(
                    maxima[level][left[chosen]], maxima[level][right[chosen] - (1 << int(level))])
            out[run[active], offset + 4:offset + 8] = (
                prefix[right[active]] - prefix[left[active]]) / count[active, None]
    return out


class PooledContextFusion(nn.Module):
    """Trainable original fusion plus a matched-capacity head-evidence branch."""

    def __init__(self, mode="extended"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown pooled context mode: {mode}")
        self.mode = mode
        self.base = trajectory.TrajectoryFusion("trajectory_arm")
        self.context = nn.Sequential(nn.Linear(WIDTH, 64), nn.SiLU(), nn.Linear(64, 32),
                                     nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)
        self.register_buffer("near_mask", torch.from_numpy(NEAR_MASK), persistent=False)

    def forward(self, x, pose, gate, pooled):
        if self.mode == "points":
            extra = pad(x[:, :trajectory.CONTEXT_WIDTH], (0, WIDTH - trajectory.CONTEXT_WIDTH))
        elif self.mode == "near":
            extra = pooled * self.near_mask
        else:
            extra = pooled
        return self.base(x, pose, gate) + self.context(extra).squeeze(-1)


@torch.inference_mode()
def calibrated_scores(preds, features, pose_features, arm_gate, candidates, pooled, networks, policy):
    x, pose, pool = [np.asarray(v, dtype=np.float32) for v in (features, pose_features, pooled)]
    gate, candidate = np.asarray(arm_gate), np.asarray(candidates)
    n = len(preds["eligible"])
    if (not networks or len({net.mode for net in networks}) != 1
            or x.shape != (n, trajectory.INPUT_WIDTH) or pose.shape != (n, trajectory.POSE_WIDTH)
            or pool.shape != (n, WIDTH) or not all(np.isfinite(a).all() for a in (x, pose, pool))
            or gate.shape != (n,) or gate.dtype != bool or candidate.shape != (n,) or candidate.dtype != bool):
        raise ValueError("Expected aligned finite features, boolean gates and a shared-mode ensemble")
    logits, _ = context.base_logits(preds, policy)
    rows = np.flatnonzero(candidate)
    delta = np.zeros(n, dtype=float)
    if len(rows):
        values = []
        for net in networks:
            device = next(net.parameters()).device
            args = [torch.from_numpy(v[rows]).to(device) for v in (x, pose, gate, pool)]
            values.append(net(*args).cpu().numpy())
        delta[rows] = np.mean(values, axis=0)
        if not np.isfinite(delta).all():
            raise ValueError("Pooled context produced nonfinite corrections")
    out = dict(preds, eligible=candidate.copy())
    scores = np.where(candidate, 1 / (1 + np.exp(-np.clip(logits + delta, -30, 30))), 0.)
    return scores, out
