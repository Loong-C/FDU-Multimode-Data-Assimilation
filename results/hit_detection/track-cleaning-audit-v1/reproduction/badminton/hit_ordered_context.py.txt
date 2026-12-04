"""Experimental calibration from source-frame observations in their temporal order."""

import numpy as np
import torch
from torch import nn

from . import hit_temporal_calibration as context, hit_trajectory_fusion as fusion


VERSION = "ordered-source-context-v1"
OFFSETS_S = tuple(i * .05 for i in range(-16, 17))
CENTER = 16
FRAME_WIDTH = len(context.HEADS) + fusion.KINEMATIC_WIDTH + fusion.POSE_WIDTH + 1
MODES = ("current", "mean", "ordered")


def source_indices(times_s, main_view=None):
    """Nearest real frame within 25 ms, without crossing camera/clock segments.

    Source indices are -1 when unavailable. A 1 ns tolerance resolves float
    boundaries; exact distance ties choose the earlier frame. Actual relative
    time is retained, rather than assigning a fabricated uniform source clock.
    """
    t = np.asarray(times_s, dtype=float)
    n = len(t)
    view = np.ones(n, bool) if main_view is None else np.asarray(main_view)
    if (t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or view.shape != (n,) or view.dtype != bool):
        raise ValueError("Expected increasing source timestamps and boolean camera flags")
    indices = np.full((n, len(OFFSETS_S)), -1, dtype=np.int32)
    ages = np.zeros(indices.shape, dtype=np.float32)
    rows = np.flatnonzero(view)
    if len(rows):
        splits = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > .050000001)) + 1
        for run in np.split(rows, splits):
            clock = t[run]
            target = clock[:, None] + np.asarray(OFFSETS_S)
            right = np.searchsorted(clock, target).clip(0, len(clock) - 1)
            left = (right - 1).clip(0, len(clock) - 1)
            chosen = np.where(abs(clock[left] - target) <= abs(clock[right] - target) + 1e-9, left, right)
            valid = abs(clock[chosen] - target) <= .025000001
            indices[run] = np.where(valid, run[chosen], -1)
            ages[run] = np.where(valid, (clock[chosen] - clock[:, None]) / .8, 0)
    return indices, ages


def frame_features(preds, trajectory, pose, gate):
    """Current head logits, frozen normalized kinematics and observed gated arms."""
    track, arms = (np.asarray(v, dtype=np.float32) for v in (trajectory, pose))
    available = np.asarray(gate)
    heads = [np.asarray(preds[k]) for k in context.HEADS]
    n = len(track)
    if (track.shape != (n, fusion.KINEMATIC_WIDTH) or arms.shape != (n, fusion.POSE_WIDTH)
            or not np.isfinite(track).all() or not np.isfinite(arms).all()
            or available.shape != (n,) or available.dtype != bool
            or any(a.shape != (n,) or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)) for a in heads)):
        raise ValueError("Expected aligned finite frozen features, probabilities and boolean arm gates")
    p = np.clip(np.column_stack(heads), 1e-6, 1 - 1e-6)
    logits = (np.clip(np.log(p / (1 - p)), -8, 8) / 4).astype(np.float32)
    return np.column_stack((logits, track, arms * available[:, None], available)).astype(np.float32)


def gather_sequence(frames, indices, ages):
    """Gather the selected frames on the tensor device, masking missing slots."""
    valid = indices >= 0
    values = frames[indices.clamp(min=0)] * valid[..., None]
    return torch.cat((values, ages[..., None], valid[..., None].to(frames.dtype)), dim=-1)


class OrderedContextFusion(nn.Module):
    """Same-capacity controls retain either current, mean or ordered values."""

    def __init__(self, mode="ordered"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown ordered context mode: {mode}")
        self.mode = mode
        self.base = fusion.TrajectoryFusion("trajectory_arm")
        self.encoder = nn.Sequential(nn.Linear(FRAME_WIDTH + 2, 16), nn.SiLU())
        self.temporal = nn.Sequential(nn.Conv1d(16, 16, 3, padding=1), nn.SiLU())
        self.output = nn.Sequential(nn.Linear(16 * len(OFFSETS_S), 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def sequence_residual(self, sequence):
        values, timing = sequence[..., :FRAME_WIDTH], sequence[..., FRAME_WIDTH:]
        valid = sequence[..., -1:] > .5
        if self.mode == "current":
            values = values[:, CENTER:CENTER + 1].expand_as(values)
        elif self.mode == "mean":
            values = (values * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp(min=1)
            values = values.expand(-1, len(OFFSETS_S), -1)
        encoded = self.encoder(torch.cat((values * valid, timing), dim=-1)) * valid
        temporal = self.temporal(encoded.transpose(1, 2)).transpose(1, 2) * valid
        delta = self.output(temporal.flatten(1)).squeeze(-1)
        return delta * valid.any(dim=1).squeeze(-1)

    def forward(self, x, pose, gate, sequence):
        return self.base(x, pose, gate) + self.sequence_residual(sequence)


@torch.inference_mode()
def calibrated_scores(preds, features, pose_features, arm_gate, candidates,
                      frames, indices, ages, networks, policy, *, batch_size=512):
    x, pose, frames, ages = [np.asarray(v, dtype=np.float32) for v in (features, pose_features, frames, ages)]
    gate, candidate, indices = (np.asarray(v) for v in (arm_gate, candidates, indices))
    n = len(preds["eligible"])
    if (not networks or len({net.mode for net in networks}) != 1
            or x.shape != (n, fusion.INPUT_WIDTH) or pose.shape != (n, fusion.POSE_WIDTH)
            or frames.shape != (n, FRAME_WIDTH) or indices.shape != (n, len(OFFSETS_S)) or ages.shape != indices.shape
            or indices.dtype.kind not in "iu" or np.any(indices < -1) or np.any(indices >= n)
            or not all(np.isfinite(a).all() for a in (x, pose, frames, ages))
            or gate.shape != (n,) or gate.dtype != bool or candidate.shape != (n,) or candidate.dtype != bool
            or type(batch_size) is not int or batch_size < 1):
        raise ValueError("Expected aligned source-frame context, valid indices and a shared-mode ensemble")
    logits, _ = context.base_logits(preds, policy)
    rows = np.flatnonzero(candidate)
    delta = np.zeros(n, dtype=float)
    if len(rows):
        values = []
        for net in networks:
            device = next(net.parameters()).device
            args = [torch.from_numpy(v[rows]).to(device) for v in (x, pose, gate)]
            # Keep the original full-candidate base batch for exact zero-branch replay.
            base = net.base(*args).cpu().numpy()
            frame_tensor = torch.from_numpy(frames).to(device)
            extra = np.empty(len(rows), dtype=np.float32)
            for start in range(0, len(rows), batch_size):
                selected = rows[start:start + batch_size]
                source = torch.from_numpy(indices[selected].astype(np.int64)).to(device)
                age = torch.from_numpy(ages[selected]).to(device)
                sequence = gather_sequence(frame_tensor, source, age)
                extra[start:start + len(selected)] = net.sequence_residual(sequence).cpu().numpy()
            values.append(base + extra)
        delta[rows] = np.mean(values, axis=0)
        if not np.isfinite(delta).all():
            raise ValueError("Ordered context produced nonfinite corrections")
    scores = np.where(candidate, 1 / (1 + np.exp(-np.clip(logits + delta, -30, 30))), 0.)
    return scores, dict(preds, eligible=candidate.copy())
