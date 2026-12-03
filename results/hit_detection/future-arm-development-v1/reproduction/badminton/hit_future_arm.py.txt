"""Experimental contact calibration from actual current and later arm observations."""

import numpy as np
import torch
from torch import nn
from . import hit_free_arm as free, hit_trajectory_fusion as trajectory, hit_temporal_calibration as context


VERSION = "observed-future-arm-v1"
HORIZONS_S = (0., .2, .4, .8)
TOKENS = len(HORIZONS_S) * 4
TOKEN_WIDTH = free.FEATURE_WIDTH + 1
MODES = ("current_motion", "future_motion", "future_static", "future_head")


def observed_context(times_s, arm_features, arm_gate, main_view=None):
    """Select the earliest reliable observation per arm in each future bin.

    Slot zero is the current observation. Later bins are (0,.2], (.2,.4],
    (.4,.8] seconds, without crossing automatic camera/clock segments. Each
    selected observation retains its actual 18 arm features and relative age;
    it is never interpolated or presented as the pose at the candidate time.
    The upstream free-arm gate validates that observation's 80-120 ms motion
    window. Returned source indices are -1 for absent tokens.
    """
    t = np.asarray(times_s, dtype=float)
    arms, gate = np.asarray(arm_features), np.asarray(arm_gate)
    n = len(t)
    view = np.ones(n, dtype=bool) if main_view is None else np.asarray(main_view)
    if (t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or arms.shape != (n, 4, free.FEATURE_WIDTH) or not np.isfinite(arms).all()
            or gate.shape != (n, 4) or gate.dtype != bool or view.shape != (n,) or view.dtype != bool):
        raise ValueError("Expected aligned finite arm features, boolean gates and increasing source times")
    indices = np.full((n, len(HORIZONS_S), 4), -1, dtype=np.int64)
    rows = np.flatnonzero(view)
    if len(rows):
        splits = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > .050000001)) + 1
        for run in np.split(rows, splits):
            for hand in range(4):
                available = run[gate[run, hand]]
                if not len(available):
                    continue
                indices[available, 0, hand] = available
                for slot, (lo, hi) in enumerate(zip(HORIZONS_S[:-1], HORIZONS_S[1:]), 1):
                    pos = np.searchsorted(t[available], t[run] + lo + 1e-9)
                    valid = pos < len(available)
                    chosen = available[pos.clip(0, len(available) - 1)]
                    valid &= t[chosen] <= t[run] + hi + 1e-9
                    indices[run[valid], slot, hand] = chosen[valid]
    values = np.zeros((n, len(HORIZONS_S), 4, TOKEN_WIDTH), dtype=np.float32)
    target, slot, hand = np.nonzero(indices >= 0)
    source = indices[target, slot, hand]
    values[target, slot, hand, :free.FEATURE_WIDTH] = arms[source, hand]
    values[target, slot, hand, -1] = (t[source] - t[target]) / HORIZONS_S[-1]
    return values.reshape(n, TOKENS, TOKEN_WIDTH), (indices >= 0).reshape(n, TOKENS), indices.reshape(n, TOKENS)


class FutureArmFusion(nn.Module):
    """Shared observation encoder with permutation-invariant masked max pooling."""

    def __init__(self, mode="future_motion"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown future-arm mode: {mode}")
        self.mode = mode
        self.base = trajectory.TrajectoryFusion("trajectory_arm")
        self.encoder = nn.Sequential(nn.Linear(TOKEN_WIDTH, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU())
        self.correction = nn.Sequential(nn.Linear(trajectory.INPUT_WIDTH + 16, 64), nn.SiLU(),
                                        nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, x, pose, gate, observations, observation_gate):
        delta = self.base(x, pose, gate)
        reliable = observation_gate
        if self.mode == "current_motion":
            reliable = reliable.clone()
            reliable[:, 4:] = False
        active = reliable.any(dim=1)
        if not active.any():
            return delta + self.correction[-1].weight.sum() * 0
        reliable = reliable[active]
        rows, tokens = reliable.nonzero(as_tuple=True)
        features = observations[active][rows, tokens]
        if self.mode == "future_head":
            features = torch.cat((torch.zeros_like(features[:, :-1]), features[:, -1:]), dim=1)
        elif self.mode == "future_static":
            features = torch.cat((features[:, :free.STATIC_WIDTH],
                                  torch.zeros_like(features[:, free.STATIC_WIDTH:-1]), features[:, -1:]), dim=1)
        embeddings = self.encoder(features)
        pooled = torch.full((*reliable.shape, 16), -torch.inf, dtype=x.dtype, device=x.device)
        pooled[rows, tokens] = embeddings
        extra = self.correction(torch.cat((x[active], pooled.amax(dim=1)), dim=1)).squeeze(-1)
        out = torch.zeros_like(delta)
        out[active] = extra
        return delta + out


@torch.inference_mode()
def calibrated_scores(preds, features, pose_features, arm_gate, candidates, observations, observation_gate, networks, policy):
    x, pose, observed = [np.asarray(v, dtype=np.float32) for v in (features, pose_features, observations)]
    gate, candidate, reliable = [np.asarray(v) for v in (arm_gate, candidates, observation_gate)]
    n = len(preds["eligible"])
    if (not networks or len({net.mode for net in networks}) != 1
            or x.shape != (n, trajectory.INPUT_WIDTH) or pose.shape != (n, trajectory.POSE_WIDTH)
            or observed.shape != (n, TOKENS, TOKEN_WIDTH) or not all(np.isfinite(a).all() for a in (x, pose, observed))
            or gate.shape != (n,) or gate.dtype != bool or candidate.shape != (n,) or candidate.dtype != bool
            or reliable.shape != (n, TOKENS) or reliable.dtype != bool):
        raise ValueError("Expected finite aligned fusion/observation features and boolean gates")
    logits, _ = context.base_logits(preds, policy)
    rows = np.flatnonzero(candidate)
    delta = np.zeros(n, dtype=float)
    if len(rows):
        values = []
        for net in networks:
            device = next(net.parameters()).device
            args = [torch.from_numpy(v[rows]).to(device) for v in (x, pose, gate, observed, reliable)]
            values.append(net(*args).cpu().numpy())
        delta[rows] = np.mean(values, axis=0)
        if not np.isfinite(delta).all():
            raise ValueError("Future-arm model produced nonfinite corrections")
    out = dict(preds, eligible=candidate.copy())
    scores = np.where(candidate, 1 / (1 + np.exp(-np.clip(logits + delta, -30, 30))), 0.)
    return scores, out
