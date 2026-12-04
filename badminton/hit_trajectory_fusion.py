"""Experimental native-track calibration with an optional gated arm branch."""

import numpy as np
import torch
from torch import nn

from . import hit_kinematics as kin, hit_temporal_calibration as context


VERSION = "trajectory-arm-calibration-v1"
KINEMATIC_WIDTH = 2 * kin.FEATURE_COUNT
CONTEXT_WIDTH = len(context.HEADS) * len(context.OFFSETS_S)
INPUT_WIDTH = KINEMATIC_WIDTH + CONTEXT_WIDTH
POSE_WIDTH = 24
MODES = ("trajectory", "trajectory_arm", "trajectory_gate_control")


def trajectory_features(times_s, xy_px, image_size, norm, main_view=None, *, remove_spikes=True):
    """Extract automatic trajectory features and normalize with the frozen base.

    Extend pre-serve feature support by the same 800 ms as the context candidate
    window. Camera/clock segments remain separate. Missing-value indicators refer
    only to trajectory observations; no pose availability is encoded here.
    """
    if not isinstance(remove_spikes, (bool, np.bool_)):
        raise ValueError("Expected a boolean spike-removal option")
    t = np.asarray(times_s, dtype=float)
    xy = np.asarray(xy_px, dtype=float)
    n = len(t)
    view = np.ones(n, dtype=bool) if main_view is None else np.asarray(main_view)
    center, scale = (np.asarray(norm[k], dtype=float) for k in ("center", "scale"))
    pre = float(norm.get("pre_serve_window_s", kin.PRE_SERVE_WINDOW_S)) + max(context.OFFSETS_S)
    size = np.asarray(image_size, dtype=float)
    if (t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or xy.shape != (n, 2) or np.isinf(xy).any()
            or view.shape != (n,) or view.dtype != bool
            or size.shape != (2,) or not np.isfinite(size).all() or (size <= 0).any()
            or center.shape != (kin.FEATURE_COUNT,) or scale.shape != center.shape
            or not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0).any()
            or not np.isfinite(pre) or pre < max(context.OFFSETS_S)):
        raise ValueError("Expected native tracks, valid frozen normalization and boolean camera flags")
    raw = np.full((n, kin.FEATURE_COUNT), np.nan, dtype=np.float32)
    rows = np.flatnonzero(view)
    if len(rows):
        cuts = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > .050000001)) + 1
        for run in np.split(rows, cuts):
            options = {} if remove_spikes else dict(remove_spikes=False)
            f, _, _ = kin.kinematic_features(t[run], xy[run], size, pre_serve_window_s=pre,
                                           **options)
            raw[run] = f
    observed = np.isfinite(raw)
    values = np.where(observed, np.clip((raw - center) / scale, -8, 8), 0).astype(np.float32)
    return np.column_stack((values, observed.astype(np.float32))), raw


def combine_inputs(head_context, trajectory, geometry, motion):
    head = np.asarray(head_context, dtype=np.float32)
    track = np.asarray(trajectory, dtype=np.float32)
    geometry = np.asarray(geometry, dtype=np.float32)
    motion = np.asarray(motion, dtype=np.float32)
    n = len(head)
    if (head.shape != (n, CONTEXT_WIDTH) or track.shape != (n, KINEMATIC_WIDTH)
            or geometry.shape != (n, 12) or motion.shape != (n, 12)
            or not all(np.isfinite(a).all() for a in (head, track, geometry, motion))):
        raise ValueError("Expected aligned finite trajectory, context and arm features")
    return np.column_stack((head, track)), np.column_stack((geometry, motion))


def _mlp(width, first, second):
    net = nn.Sequential(nn.Linear(width, first), nn.SiLU(), nn.Linear(first, second),
                        nn.SiLU(), nn.Linear(second, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class TrajectoryFusion(nn.Module):
    """An ungated trajectory path and optional arm/gate-control correction."""

    input_width = INPUT_WIDTH

    def __init__(self, mode="trajectory_arm"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown trajectory fusion mode: {mode}")
        self.mode = mode
        self.trajectory = _mlp(INPUT_WIDTH, 96, 48)
        if mode != "trajectory":
            width = INPUT_WIDTH + (POSE_WIDTH if mode == "trajectory_arm" else 0)
            self.arm = _mlp(width, 64, 32)

    def forward(self, x, pose, gate):
        delta = self.trajectory(x).squeeze(-1)
        if self.mode != "trajectory" and gate.any():
            inputs = torch.cat((x[gate], pose[gate]), dim=1) if self.mode == "trajectory_arm" else x[gate]
            extra = torch.zeros_like(delta)
            extra[gate] = self.arm(inputs).squeeze(-1)
            delta = delta + extra
        return delta


@torch.inference_mode()
def calibrated_scores(preds, features, pose_features, arm_gate, candidates, networks, policy, *, strength=1.):
    x = np.asarray(features, dtype=np.float32)
    pose = np.asarray(pose_features, dtype=np.float32)
    gate, candidate = np.asarray(arm_gate), np.asarray(candidates)
    n = len(preds["eligible"])
    if (not networks or len({(net.mode, net.input_width, getattr(net, "parallel_input", None))
                             for net in networks}) != 1
            or x.shape != (n, networks[0].input_width) or pose.shape != (n, POSE_WIDTH)
            or not np.isfinite(x).all() or not np.isfinite(pose).all()
            or gate.shape != (n,) or gate.dtype != bool or candidate.shape != (n,) or candidate.dtype != bool
            or not np.isfinite(strength) or not 0 <= strength <= 1):
        raise ValueError("Expected finite fusion features, boolean gates and a shared-mode ensemble")
    logits, original = context.base_logits(preds, policy)
    out = dict(preds)
    if not strength:
        return original, out
    rows = np.flatnonzero(candidate)
    delta = np.zeros(n, dtype=float)
    if len(rows):
        values = []
        for net in networks:
            device = next(net.parameters()).device
            args = [torch.from_numpy(v[rows]).to(device) for v in (x, pose, gate)]
            values.append(net(*args).cpu().numpy())
        delta[rows] = strength * np.mean(values, axis=0)
        if not np.isfinite(delta).all():
            raise ValueError("Trajectory fusion produced nonfinite corrections")
    out["eligible"] = candidate.copy()
    scores = np.where(candidate, 1 / (1 + np.exp(-np.clip(logits + delta, -30, 30))), 0.)
    return scores, out
