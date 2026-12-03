"""Experimental forward arm-motion residual with matched static/head controls.

The fixed future time window is defined by source timestamps and automatic view
flags. Manual rally intervals and contact labels are never inputs. Missing or
cut-crossing evidence disables the residual, with the same gate for all modes.
"""

import numpy as np
import torch
from torch import nn

from . import hit_arm_fusion as static


VERSION = "forward-arm-motion-v1"
ARCHIVE_VERSION = 1
ARCHIVE_KIND = "ArmMotionResidual"
HEADS = static.HEADS
MODES = ("motion_geometry", "static_geometry", "head_context_control")
MOTION_FEATURES = (
    "upper_velocity_x", "upper_velocity_y", "forearm_velocity_x", "forearm_velocity_y",
    "wrist_velocity_x", "wrist_velocity_y", "wrist_acceleration_x", "wrist_acceleration_y",
    "forearm_angular_velocity", "wrist_speed", "arm_extension_velocity", "wrist_curvature",
)


def forward_motion(times_s, xy_px, pose, main_view=None):
    """Return geometry, motion, one shared gate, and midpoint/end source indices.

    Use the first future sample at least 80 ms away, at most 120 ms away, and a
    sample nearest the temporal midpoint. Require all intervening observations
    of the selected arm to be reliable, with no camera cut or >50 ms clock gap.
    Velocities use a fixed current-frame box height, shoulder-relative arms and
    current-frame horizontal direction. Future height changes are not motion.
    """
    times = np.asarray(times_s, dtype=float)
    ball = np.asarray(xy_px, dtype=float)
    geometry, static_gate = static.arm_geometry(ball, pose)
    n = len(ball)
    view = np.ones(n, dtype=bool) if main_view is None else np.asarray(main_view)
    if (times.shape != (n,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or view.shape != (n,) or view.dtype != bool):
        raise ValueError("Expected increasing source timestamps and boolean automatic-view flags")
    motion = np.zeros((n, len(MOTION_FEATURES)), dtype=np.float32)
    gate = np.zeros(n, dtype=bool)
    anchors = np.zeros((n, 2), dtype=np.int64)
    if not n:
        return geometry, motion, gate, anchors
    end = np.searchsorted(times, times + .08 - 1e-9).clip(0, n - 1)
    midpoint = (times + times[end]) / 2
    mid_hi = np.searchsorted(times, midpoint).clip(0, n - 1)
    mid_lo = np.maximum(0, mid_hi - 1)
    # Resolve half-frame ties toward the earlier source frame independently of
    # floating-point cancellation after an absolute-clock shift.
    mid = np.where(abs(times[mid_lo] - midpoint) <= abs(times[mid_hi] - midpoint) + 1e-9, mid_lo, mid_hi)
    anchors[:] = np.column_stack((mid, end))
    span = times[end] - times
    cut_prefix = np.r_[0, np.cumsum(~view)]
    # Gap f is the transition from f-1 to f; do not count the transition into
    # the first frame of a forward window.
    gap_prefix = np.r_[0, np.cumsum(np.r_[False, np.diff(times) > .050000001])]
    rows = np.flatnonzero(static_gate & (span >= .08 - 1e-9) & (span <= .12 + 1e-9)
                         & (mid > np.arange(n)) & (mid < end)
                         & ((cut_prefix[end + 1] - cut_prefix[np.arange(n)]) == 0)
                         & ((gap_prefix[end + 1] - gap_prefix[np.arange(n) + 1]) == 0))
    if not len(rows):
        return geometry, motion, gate, anchors
    points = np.asarray(pose["xy"], dtype=float)
    quality = np.asarray(pose["quality"], dtype=float)
    height = np.asarray(pose["height"], dtype=float)
    distance = np.linalg.norm(ball[rows, None, None] - points[rows, :, 4:6], axis=-1) / height[rows, :, None]
    selected = distance.reshape(len(rows), 4).argmin(axis=1)
    side, hand = selected // 2, selected % 2
    # These arrays retain native player/arm tracking only to take derivatives;
    # neither categorical identity nor confidence enters learned features.
    arm_points = np.stack([points[:, :, [h, h + 2, h + 4]] for h in (0, 1)], axis=2).reshape(n, 4, 3, 2)
    arm_quality = np.stack([quality[:, :, [h, h + 2, h + 4]] for h in (0, 1)], axis=2).reshape(n, 4, 3)
    good = np.isfinite(arm_points).all(axis=(2, 3)) & np.isfinite(arm_quality).all(axis=2) & (arm_quality >= .5).all(axis=2)
    bad_prefix = np.vstack((np.zeros((1, 4), dtype=int), np.cumsum(~good, axis=0)))
    reliable = bad_prefix[end[rows] + 1, selected] == bad_prefix[rows, selected]
    rows, selected, side, hand = rows[reliable], selected[reliable], side[reliable], hand[reliable]
    if not len(rows):
        return geometry, motion, gate, anchors
    first = arm_points[rows, selected]
    middle = arm_points[mid[rows], selected]
    last = arm_points[end[rows], selected]
    scale = height[rows, side, None]
    direction = np.where((first[:, 2] - first[:, 0])[:, 0] < 0, -1., 1.)
    vectors = []
    for frame in (first, middle, last):
        upper, lower = (frame[:, 1] - frame[:, 0]) / scale, (frame[:, 2] - frame[:, 1]) / scale
        upper[:, 0] *= direction
        lower[:, 0] *= direction
        vectors.append((upper, lower, upper + lower))
    (u0, l0, w0), (_, _, wm), (u1, l1, w1) = vectors
    dt = span[rows, None]
    dt0 = (times[mid[rows]] - times[rows])[:, None]
    dt1 = (times[end[rows]] - times[mid[rows]])[:, None]
    vu, vl, vw = (u1 - u0) / dt, (l1 - l0) / dt, (w1 - w0) / dt
    acceleration = 2 * ((w1 - wm) / dt1 - (wm - w0) / dt0) / dt
    angle = np.arctan2(l0[:, 0] * l1[:, 1] - l0[:, 1] * l1[:, 0], (l0 * l1).sum(axis=1)) / dt[:, 0]
    stretch = (np.linalg.norm(w1, axis=1) - np.linalg.norm(w0, axis=1)) / dt[:, 0]
    curvature = np.linalg.norm(wm - (w0 + dt0 / dt * (w1 - w0)), axis=1)
    values = np.column_stack((vu / 10, vl / 10, vw / 10, acceleration / 100,
                              angle / 20, np.linalg.norm(vw, axis=1) / 10, stretch / 10, curvature))
    motion[rows] = np.clip(values, -8, 8)
    gate[rows] = True
    return geometry, motion, gate, anchors


def encode_inputs(preds, geometry, motion, anchors, *, mode="motion_geometry"):
    if mode not in MODES:
        raise ValueError(f"Unknown arm motion mode: {mode}")
    head = static.fusion_inputs(preds, geometry, mode="head_control")
    n = len(head)
    anchors = np.asarray(anchors)
    motion = np.asarray(motion, dtype=np.float32)
    if (anchors.shape != (n, 2) or not np.issubdtype(anchors.dtype, np.integer)
            or (n and (anchors.min() < 0 or anchors.max() >= n))
            or motion.shape != (n, len(MOTION_FEATURES)) or not np.isfinite(motion).all()):
        raise ValueError("Expected aligned finite arm motion and source-frame anchors")
    columns = [head, head[anchors[:, 0]], head[anchors[:, 1]]]
    if mode != "head_context_control":
        columns.append(np.asarray(geometry, dtype=np.float32))
    if mode == "motion_geometry":
        columns.append(motion)
    return np.column_stack(columns)


class MotionResidual(nn.Module):
    def __init__(self, mode="motion_geometry"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown arm motion mode: {mode}")
        self.mode = mode
        width = 12 + (12 if mode != "head_context_control" else 0) + (12 if mode == "motion_geometry" else 0)
        self.layers = nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 48),
                                    nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return 2 * torch.tanh(self.layers(x).squeeze(-1))


@torch.inference_mode()
def residual_boost(preds, geometry, motion, gate, anchors, networks, *, strength=1.):
    if not networks or len({net.mode for net in networks}) != 1:
        raise ValueError("Expected a nonempty ensemble with a shared motion mode")
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Residual strength must lie in [0, 1]")
    inputs = encode_inputs(preds, geometry, motion, anchors, mode=networks[0].mode)
    gate = np.asarray(gate)
    eligible = np.asarray(preds["eligible"])
    if gate.dtype != bool or eligible.dtype != bool or gate.shape != (len(inputs),) or eligible.shape != gate.shape:
        raise ValueError("Expected boolean evidence and eligibility gates")
    out = np.zeros(len(inputs), dtype=float)
    rows = np.flatnonzero(gate & eligible)
    if len(rows) and strength:
        values = [net(torch.from_numpy(inputs[rows]).to(next(net.parameters()).device)).cpu().numpy() for net in networks]
        out[rows] = strength * np.mean(values, axis=0)
    return out


def _hash_string(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def save_model(path, networks, *, strength, base_sha256, training_plan_sha256, training_epoch):
    """Export a selected residual with its exact base binding and selected strength."""
    if (not networks or not 1 <= len(networks) <= 16 or len({net.mode for net in networks}) != 1
            or not np.isfinite(strength) or not 0 <= strength <= 1
            or not _hash_string(base_sha256) or not _hash_string(training_plan_sha256)
            or not isinstance(training_epoch, (int, np.integer)) or isinstance(training_epoch, bool)
            or training_epoch < 0):
        raise ValueError("Invalid arm residual selection metadata")
    mode = networks[0].mode
    expected = MotionResidual(mode).state_dict()
    arrays = {}
    for i, network in enumerate(networks):
        state = network.state_dict()
        if state.keys() != expected.keys():
            raise ValueError("Incompatible arm residual architecture")
        for key, tensor in state.items():
            value = tensor.detach().cpu().numpy()
            if value.shape != tuple(expected[key].shape) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid arm residual weight: {key}")
            arrays[f"m{i}_" + key] = value
    np.savez_compressed(path, kind=ARCHIVE_KIND, version=ARCHIVE_VERSION, motion_version=VERSION,
                        mode=mode, ensemble_size=len(networks), strength=float(strength),
                        base_sha256=base_sha256, training_plan_sha256=training_plan_sha256,
                        training_epoch=training_epoch, **arrays)


def load_model(path, *, expected_base_sha256, device="cpu"):
    """Load only finite, structurally valid weights bound to the supplied base model."""
    if not _hash_string(expected_base_sha256):
        raise ValueError("Expected a SHA-256 identifying the base contact model")
    with np.load(path, allow_pickle=False) as archive:
        def scalar(name, kind):
            if name not in archive:
                raise ValueError(f"Arm residual archive is missing {name}")
            value = np.asarray(archive[name])
            valid = (value.dtype.kind == "U" if kind == "string" else
                     np.issubdtype(value.dtype, np.integer) if kind == "integer" else
                     np.issubdtype(value.dtype, np.floating))
            if value.shape != () or not valid:
                raise ValueError(f"Invalid arm residual scalar: {name}")
            return value.item()
        if (scalar("kind", "string") != ARCHIVE_KIND or scalar("version", "integer") != ARCHIVE_VERSION
                or scalar("motion_version", "string") != VERSION):
            raise ValueError("Incompatible arm residual archive format or feature version")
        base_sha = scalar("base_sha256", "string")
        if base_sha != expected_base_sha256:
            raise ValueError("Arm residual belongs to a different base contact model")
        mode = scalar("mode", "string")
        count = scalar("ensemble_size", "integer")
        strength = scalar("strength", "float")
        plan_sha = scalar("training_plan_sha256", "string")
        epoch = scalar("training_epoch", "integer")
        if (mode not in MODES or not 1 <= count <= 16 or not np.isfinite(strength)
                or not 0 <= strength <= 1 or not _hash_string(plan_sha) or epoch < 0):
            raise ValueError("Invalid arm residual selection metadata")
        networks = []
        for i in range(count):
            net = MotionResidual(mode)
            state = {}
            for key, expected in net.state_dict().items():
                name = f"m{i}_" + key
                if name not in archive:
                    raise ValueError(f"Arm residual archive is missing {name}")
                value = archive[name]
                if value.shape != tuple(expected.shape) or value.dtype != np.float32 or not np.isfinite(value).all():
                    raise ValueError(f"Invalid arm residual weight: {name}")
                state[key] = torch.from_numpy(value.copy())
            net.load_state_dict(state, strict=True)
            networks.append(net.to(device).eval())
    return dict(networks=networks, mode=mode, strength=strength, base_sha256=base_sha,
                training_plan_sha256=plan_sha, training_epoch=epoch, motion_version=VERSION,
                version=ARCHIVE_VERSION)
