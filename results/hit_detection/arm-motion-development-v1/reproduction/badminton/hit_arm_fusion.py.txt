"""Experimental, opt-in geometric residual for frozen RallyHitNet hit scores.

Only same-frame arm/shuttle geometry enters this module. There are no rally
boundaries, clip positions, pose confidence values, or missingness indicators in
the learned features. The shared availability gate is also used by the
geometry-free control. Missing evidence leaves the base detector unchanged.
"""

import numpy as np
import torch
from torch import nn


GEOMETRY_VERSION = "nearest-arm-same-frame-v1"
GEOMETRY_FEATURES = (
    "ball_from_shoulder_x", "ball_from_shoulder_y",
    "elbow_from_shoulder_x", "elbow_from_shoulder_y",
    "wrist_from_elbow_x", "wrist_from_elbow_y",
    "ball_from_wrist_x", "ball_from_wrist_y",
    "upper_arm_length", "forearm_length", "ball_wrist_distance",
    "ball_forearm_extension_distance",
)
HEADS = ("p_hit", "p_serve", "p_bounce", "p_live")
MODES = ("geometry", "head_control")


def arm_geometry(xy_px, pose):
    """Return 12 height-normalized features and a nonlearned evidence gate.

    The nearest wrist is selected before testing its quality. An untrustworthy
    nearby arm must not be replaced by a distant, better-tracked player. All
    four candidate arms must have finite geometry, so an absent player cannot
    silently change this selection. Confidence is used only for the gate.
    Horizontal reflection, translation, uniform scaling, player order, and
    swapping left/right arms do not change the features (apart from exact ties).
    """
    ball = np.asarray(xy_px, dtype=float)
    points = np.asarray(pose["xy"], dtype=float)
    quality = np.asarray(pose["quality"], dtype=float)
    height = np.asarray(pose["height"], dtype=float)
    n = len(ball)
    if (ball.shape != (n, 2) or points.shape != (n, 2, 6, 2)
            or quality.shape != (n, 2, 6) or height.shape != (n, 2)):
        raise ValueError("Expected aligned shuttle and two six-joint arm tracks")
    features = np.zeros((n, len(GEOMETRY_FEATURES)), dtype=np.float32)
    gate = np.zeros(n, dtype=bool)
    complete = (np.isfinite(ball).all(axis=1) & np.isfinite(points).all(axis=(1, 2, 3))
                & np.isfinite(height).all(axis=1) & (height > 0).all(axis=1))
    rows = np.flatnonzero(complete)
    if not len(rows):
        return features, gate
    # Two players x two hands; joint ordering matches hit_wrist.JOINTS.
    wrists = points[rows, :, 4:6]
    distance = np.linalg.norm(ball[rows, None, None] - wrists, axis=-1) / height[rows, :, None]
    selected = distance.reshape(len(rows), 4).argmin(axis=1)
    side, hand = selected // 2, selected % 2
    joints = hand[:, None] + np.array([0, 2, 4])
    q = quality[rows[:, None], side[:, None], joints]
    reliable = np.isfinite(q).all(axis=1) & (q >= .5).all(axis=1)
    rows, side, joints = rows[reliable], side[reliable], joints[reliable]
    if not len(rows):
        return features, gate
    arms = points[rows[:, None], side[:, None], joints]
    shoulder, elbow, wrist = arms[:, 0], arms[:, 1], arms[:, 2]
    scale = height[rows, side, None]
    upper, lower = (elbow - shoulder) / scale, (wrist - elbow) / scale
    bs, bw = (ball[rows] - shoulder) / scale, (ball[rows] - wrist) / scale
    # Canonicalize the arm's horizontal direction without exposing side/hand ID.
    direction = np.where((wrist - shoulder)[:, 0] < 0, -1., 1.)
    for vector in (bs, upper, lower, bw):
        vector[:, 0] *= direction
    extension = 1.5 * lower
    fraction = np.clip(np.sum(bw * extension, axis=1)
                       / np.maximum(np.sum(extension * extension, axis=1), 1e-12), 0, 1)
    values = np.column_stack((bs, upper, lower, bw,
                             np.linalg.norm(upper, axis=1), np.linalg.norm(lower, axis=1),
                             np.linalg.norm(bw, axis=1),
                             np.linalg.norm(bw - fraction[:, None] * extension, axis=1)))
    features[rows] = np.clip(values, -8, 8)
    gate[rows] = True
    return features, gate


def fusion_inputs(preds, geometry, *, mode="geometry"):
    if mode not in MODES:
        raise ValueError(f"Unknown arm fusion mode: {mode}")
    geometry = np.asarray(geometry, dtype=np.float32)
    n = len(geometry)
    if geometry.shape != (n, len(GEOMETRY_FEATURES)) or not np.isfinite(geometry).all():
        raise ValueError("Expected finite same-frame arm geometry")
    arrays = [np.asarray(preds[key]) for key in HEADS]
    if any(a.shape != (n,) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Expected finite aligned base probabilities")
    probabilities = np.clip(np.column_stack(arrays), 1e-6, 1 - 1e-6)
    heads = (np.clip(np.log(probabilities / (1 - probabilities)), -8, 8) / 4).astype(np.float32)
    return np.column_stack((heads, geometry)) if mode == "geometry" else heads


class ArmResidual(nn.Module):
    """Small bounded correction; zero initialization reproduces the base scores."""

    def __init__(self, mode="geometry"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown arm fusion mode: {mode}")
        self.mode = mode
        width = len(HEADS) + (len(GEOMETRY_FEATURES) if mode == "geometry" else 0)
        self.layers = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 32),
                                    nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return 2 * torch.tanh(self.layers(x).squeeze(-1))


@torch.inference_mode()
def residual_boost(preds, geometry, gate, networks, *, strength=1.):
    """Return an additive composite-score logit correction on the original clock."""
    if not networks or len({net.mode for net in networks}) != 1:
        raise ValueError("Expected a nonempty ensemble with a shared fusion mode")
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Residual strength must lie in [0, 1]")
    inputs = fusion_inputs(preds, geometry, mode=networks[0].mode)
    gate = np.asarray(gate)
    eligible = np.asarray(preds["eligible"])
    if gate.dtype != bool or eligible.dtype != bool or gate.shape != (len(inputs),) or eligible.shape != gate.shape:
        raise ValueError("Expected boolean evidence and eligibility gates")
    out = np.zeros(len(inputs), dtype=float)
    rows = np.flatnonzero(gate & eligible)
    if len(rows) and strength:
        outputs = []
        for network in networks:
            device = next(network.parameters()).device
            outputs.append(network(torch.from_numpy(inputs[rows]).to(device)).cpu().numpy())
        out[rows] = strength * np.mean(outputs, axis=0)
    return out
