"""Experimental trajectory-head calibration on native-clock camera segments.

No pose availability or manual rally boundaries enter this module. The candidate
window extends automatic trajectory eligibility, while missing camera evidence
and source-clock gaps still separate independent inference segments.
"""

import numpy as np
import torch
from torch import nn

from . import hit_rally_model as rally


VERSION = "trajectory-head-context-v1"
OFFSETS_S = (-.8, -.4, -.2, -.1, 0., .1, .2, .4, .8)
HEADS = ("p_hit", "p_serve", "p_bounce", "p_live")
MODES = ("temporal", "current", "temporal_bounded")
OUTSIDE_BASE_LOGIT = -8.


def head_context(times_s, preds, main_view=None):
    """Return 36 head features, candidate mask and nine native-frame anchors.

    Sample the nearest timestamp to each fixed relative offset, clamping to the
    same automatic camera/clock segment. Ties choose the earlier frame. Extend
    original eligibility by at most 800 ms in each direction within that segment.
    Source positions, labels, pose quality and availability are not features.
    """
    t = np.asarray(times_s, dtype=float)
    n = len(t)
    view = np.ones(n, dtype=bool) if main_view is None else np.asarray(main_view)
    eligible = np.asarray(preds["eligible"])
    arrays = [np.asarray(preds[key]) for key in HEADS]
    if (t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or view.shape != (n,) or view.dtype != bool
            or eligible.shape != (n,) or eligible.dtype != bool
            or any(a.shape != (n,) or not np.isfinite(a).all()
                   or np.any((a < 0) | (a > 1)) for a in arrays)):
        raise ValueError("Expected increasing native times, boolean gates and finite aligned probabilities")
    p = np.clip(np.column_stack(arrays), 1e-6, 1 - 1e-6)
    heads = (np.clip(np.log(p / (1 - p)), -8, 8) / 4).astype(np.float32)
    features = np.zeros((n, len(OFFSETS_S) * len(HEADS)), dtype=np.float32)
    anchors = np.repeat(np.arange(n)[:, None], len(OFFSETS_S), axis=1)
    candidates = np.zeros(n, dtype=bool)
    rows = np.flatnonzero(view)
    if not len(rows):
        return features, candidates, anchors
    splits = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > .050000001)) + 1
    for run in np.split(rows, splits):
        clock = t[run]
        target = clock[:, None] + np.asarray(OFFSETS_S)[None, :]
        hi = np.searchsorted(clock, target).clip(0, len(run) - 1)
        lo = np.maximum(0, hi - 1)
        near = np.where(abs(clock[lo] - target) <= abs(clock[hi] - target) + 1e-9, lo, hi)
        anchors[run] = run[near]
        features[run] = heads[anchors[run]].reshape(len(run), -1)
        active = np.flatnonzero(eligible[run])
        if len(active):
            index = np.searchsorted(clock[active], clock).clip(0, len(active) - 1)
            previous = np.maximum(0, index - 1)
            distance = np.minimum(abs(clock - clock[active[index]]), abs(clock - clock[active[previous]]))
            candidates[run] = distance <= max(OFFSETS_S) + 1e-9
    return features, candidates, anchors


class TemporalCalibrator(nn.Module):
    """Unbounded correction with a bounded, otherwise identical context control."""

    def __init__(self, mode="temporal"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown temporal calibration mode: {mode}")
        self.mode = mode
        width = len(HEADS) if mode == "current" else len(HEADS) * len(OFFSETS_S)
        self.layers = nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 48),
                                    nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        if self.mode == "current":
            start = OFFSETS_S.index(0.) * len(HEADS)
            x = x[:, start:start + len(HEADS)]
        value = self.layers(x).squeeze(-1)
        return 2 * torch.tanh(value) if self.mode == "temporal_bounded" else value


def base_logits(preds, policy):
    """Original composite logit; explicit low prior where base inference was absent."""
    scores = rally.composite_scores(preds, **{k:float(policy[k]) for k in
                                            ("bounce_weight", "live_weight", "serve_boost")})
    p = np.clip(scores, 1e-12, 1 - 1e-12)
    logits = np.where(preds["eligible"], np.log(p / (1 - p)), OUTSIDE_BASE_LOGIT)
    return logits, scores


@torch.inference_mode()
def calibrated_scores(preds, features, candidates, networks, policy, *, strength=1.):
    """Return scores and a copied prediction dictionary with automatic eligibility.

    Strength zero follows the original score and eligibility path exactly. At
    positive strength the new candidate mask also changes decoder run boundaries;
    that is part of the experimental recipe, not a matched-decoder ablation.
    """
    x = np.asarray(features)
    gate = np.asarray(candidates)
    n = len(np.asarray(preds["eligible"]))
    if (not networks or len({net.mode for net in networks}) != 1
            or not np.isfinite(strength) or not 0 <= strength <= 1
            or x.shape != (n, len(HEADS) * len(OFFSETS_S)) or not np.isfinite(x).all()
            or gate.shape != (n,) or gate.dtype != bool):
        raise ValueError("Expected finite context, boolean candidates and a shared-mode ensemble")
    logits, original = base_logits(preds, policy)
    result = dict(preds)
    if not strength:
        return original, result
    rows = np.flatnonzero(gate)
    delta = np.zeros(n, dtype=float)
    if len(rows):
        values = [net(torch.from_numpy(x[rows].astype(np.float32)).to(next(net.parameters()).device)).cpu().numpy()
                  for net in networks]
        delta[rows] = strength * np.mean(values, axis=0)
        if not np.isfinite(delta).all():
            raise ValueError("Temporal calibration produced nonfinite corrections")
    result["eligible"] = gate.copy()
    scores = np.where(gate, 1 / (1 + np.exp(-np.clip(logits + delta, -30, 30))), 0.)
    return scores, result
