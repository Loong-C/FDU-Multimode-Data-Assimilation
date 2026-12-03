"""Experimental timing corrections for a separately frozen contact detector."""

import numpy as np
import torch
from torch import nn

from . import hit_trajectory_fusion as fusion


VERSION = "native-contact-timing-v1"
MODES = ("context", "trajectory", "trajectory_arm", "trajectory_gate_control")
INPUT_WIDTH = fusion.INPUT_WIDTH + 1
MAX_CORRECTION_S = .16


def timing_inputs(features, base_offset_s, offset_gain):
    """Add the automatic base decoder's effective time offset to existing features."""
    x = np.asarray(features, dtype=np.float32)
    offset = np.asarray(base_offset_s)
    if (x.ndim != 2 or x.shape[1] != fusion.INPUT_WIDTH or not np.isfinite(x).all()
            or offset.shape != (len(x),) or not np.isfinite(offset).all()
            or not np.isfinite(offset_gain) or offset_gain <= 0):
        raise ValueError("Expected finite native features and a positive decoder offset gain")
    return np.column_stack((x, (offset_gain * offset / .08).astype(np.float32)))


class TimingRefiner(nn.Module):
    """Bounded correction in seconds, with optional arm and shared-gate controls."""

    def __init__(self, mode="trajectory_arm"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown timing mode: {mode}")
        self.mode = mode
        width = fusion.CONTEXT_WIDTH + 1 if mode == "context" else INPUT_WIDTH
        self.trajectory = fusion._mlp(width, 96, 48)
        if mode in ("trajectory_arm", "trajectory_gate_control"):
            width = INPUT_WIDTH + (fusion.POSE_WIDTH if mode == "trajectory_arm" else 0)
            self.arm = fusion._mlp(width, 64, 32)

    def forward(self, x, pose, gate):
        inputs = torch.cat((x[:, :fusion.CONTEXT_WIDTH], x[:, -1:]), dim=1) if self.mode == "context" else x
        value = self.trajectory(inputs).squeeze(-1)
        if self.mode in ("trajectory_arm", "trajectory_gate_control") and gate.any():
            inputs = torch.cat((x[gate], pose[gate]), dim=1) if self.mode == "trajectory_arm" else x[gate]
            extra = torch.zeros_like(value)
            extra[gate] = self.arm(inputs).squeeze(-1)
            value = value + extra
        return MAX_CORRECTION_S * torch.tanh(value)


@torch.inference_mode()
def corrected_offsets(preds, features, pose_features, arm_gate, networks, *, offset_gain, strength=1.):
    """Return copied predictions with only offset_s changed; scores stay external.

    The existing decoder still limits source-frame displacement and ordering.
    A positive gain converts the learned correction in effective seconds back
    to the decoder's offset units. Zero strength preserves every original array.
    """
    x = np.asarray(features, dtype=np.float32)
    pose = np.asarray(pose_features, dtype=np.float32)
    gate = np.asarray(arm_gate)
    eligible = np.asarray(preds["eligible"])
    n = len(eligible)
    if (not networks or len({net.mode for net in networks}) != 1
            or x.shape != (n, INPUT_WIDTH) or pose.shape != (n, fusion.POSE_WIDTH)
            or not np.isfinite(x).all() or not np.isfinite(pose).all()
            or gate.shape != (n,) or gate.dtype != bool
            or eligible.shape != (n,) or eligible.dtype != bool
            or not np.isfinite(strength) or not 0 <= strength <= 1
            or not np.isfinite(offset_gain) or offset_gain <= 0
            or np.asarray(preds["offset_s"]).shape != (n,) or not np.isfinite(preds["offset_s"]).all()):
        raise ValueError("Expected aligned timing features, positive gain and a shared-mode ensemble")
    out = dict(preds)
    if not strength:
        return out
    rows = np.flatnonzero(eligible)
    correction = np.zeros(n, dtype=float)
    if len(rows):
        values = []
        for net in networks:
            device = next(net.parameters()).device
            args = [torch.from_numpy(v[rows]).to(device) for v in (x, pose, gate)]
            values.append(net(*args).cpu().numpy())
        correction[rows] = strength * np.mean(values, axis=0)
        if not np.isfinite(correction).all():
            raise ValueError("Timing model produced nonfinite corrections")
    out["offset_s"] = np.asarray(preds["offset_s"], dtype=float) + correction / offset_gain
    return out


def merge_frozen_rescues(frozen_events, refined_model_events):
    """Keep the first pass's wrist additions fixed during timing-only refinement.

    Return (events, collision_fallback). A change that crosses or collides with
    a frozen addition falls back to the original clip's events. This is based
    only on predictions and never removes, adds, or reassigns an event by label.
    """
    originals = [e for e in frozen_events if e.get("source") != "wrist_flight"]
    identity = lambda e: (e.get("source"), e["peak_frame"], e["peak_time_s"], e["score"])
    if len(originals) != len(refined_model_events) or any(identity(a) != identity(b)
            for a, b in zip(originals, refined_model_events)):
        raise ValueError("Timing refinement must preserve model event identities and scores")
    merged = sorted([*refined_model_events, *(e for e in frozen_events if e.get("source") == "wrist_flight")],
                    key=lambda e: e["frame"])
    collision = (any(a["frame"] >= b["frame"] for a, b in zip(merged, merged[1:]))
                 or [identity(e) for e in merged] != [identity(e) for e in frozen_events])
    return [dict(e) for e in (frozen_events if collision else merged)], collision
