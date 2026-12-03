"""Experimental contact evidence from any reliable arm, without a shuttle input."""
import numpy as np
import torch
from torch import nn
from . import hit_temporal_calibration as context

VERSION = "ball-independent-arm-v1"
MODES = ("motion", "static", "head_control")
HEAD_WIDTH = len(context.HEADS) * len(context.OFFSETS_S)
STATIC_WIDTH = 6
MOTION_WIDTH = 12
FEATURE_WIDTH = STATIC_WIDTH + MOTION_WIDTH


def arm_features(times_s, pose, main_view=None):
    """Four arms, each normalized to its own current-frame player box height.

    No shuttle coordinate, player/hand ID, quality value, frame index or absolute
    timestamp enters learned features. Quality and camera/clock continuity only
    decide which arms are reliable. All modes share the full forward gate.
    """
    t = np.asarray(times_s, dtype=float)
    points = np.asarray(pose['xy'], dtype=float)
    quality = np.asarray(pose['quality'], dtype=float)
    height = np.asarray(pose['height'], dtype=float)
    n = len(t)
    view = np.ones(n, dtype=bool) if main_view is None else np.asarray(main_view)
    if (t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or points.shape != (n, 2, 6, 2) or quality.shape != (n, 2, 6)
            or height.shape != (n, 2) or view.shape != (n,) or view.dtype != bool):
        raise ValueError("Expected aligned native-clock two-player arm tracks and boolean camera flags")
    features = np.zeros((n, 4, FEATURE_WIDTH), dtype=np.float32)
    gate = np.zeros((n, 4), dtype=bool)
    anchors = np.zeros((n, 2), dtype=np.int64)
    if not n:
        return features, gate, anchors
    end = np.searchsorted(t, t+.08-1e-9).clip(0, n-1)
    midpoint = (t+t[end])/2
    hi = np.searchsorted(t, midpoint).clip(0, n-1)
    lo = np.maximum(0, hi-1)
    mid = np.where(abs(t[lo]-midpoint) <= abs(t[hi]-midpoint)+1e-9, lo, hi)
    anchors[:] = np.column_stack((mid, end))
    span = t[end]-t
    arms = np.stack([points[:, :, [h, h+2, h+4]] for h in (0, 1)], axis=2).reshape(n, 4, 3, 2)
    q = np.stack([quality[:, :, [h, h+2, h+4]] for h in (0, 1)], axis=2).reshape(n, 4, 3)
    scale = np.repeat(height, 2, axis=1)
    good = (np.isfinite(arms).all(axis=(2, 3)) & np.isfinite(q).all(axis=2)
            & (q >= .5).all(axis=2) & np.isfinite(scale) & (scale > 0))
    bad_prefix = np.vstack((np.zeros((1, 4), dtype=int), np.cumsum(~good, axis=0)))
    cut_prefix = np.r_[0, np.cumsum(~view)]
    gap_prefix = np.r_[0, np.cumsum(np.r_[False, np.diff(t) > .050000001])]
    rows = np.arange(n)
    valid_window = ((span >= .08-1e-9) & (span <= .12+1e-9) & (mid > rows) & (mid < end)
                    & (cut_prefix[end+1] == cut_prefix[rows]) & (gap_prefix[end+1] == gap_prefix[rows+1]))
    gate[:] = (bad_prefix[end+1] == bad_prefix[rows]) & valid_window[:, None]
    rows, hands = np.nonzero(gate)
    if not len(rows):
        return features, gate, anchors
    first, middle, last = arms[rows, hands], arms[mid[rows], hands], arms[end[rows], hands]
    denominator = scale[rows, hands, None]
    direction = np.where((first[:, 2]-first[:, 0])[:, 0] < 0, -1., 1.)
    vectors = []
    for frame in (first, middle, last):
        upper = (frame[:, 1]-frame[:, 0])/denominator
        lower = (frame[:, 2]-frame[:, 1])/denominator
        upper[:, 0] *= direction; lower[:, 0] *= direction
        vectors.append((upper, lower, upper+lower))
    (u0, l0, w0), (_, _, wm), (u1, l1, w1) = vectors
    dt = span[rows, None]; dt0 = (t[mid[rows]]-t[rows])[:, None]; dt1 = (t[end[rows]]-t[mid[rows]])[:, None]
    vu, vl, vw = (u1-u0)/dt, (l1-l0)/dt, (w1-w0)/dt
    acceleration = 2*((w1-wm)/dt1-(wm-w0)/dt0)/dt
    angular = np.arctan2(l0[:, 0]*l1[:, 1]-l0[:, 1]*l1[:, 0], (l0*l1).sum(axis=1))/dt[:, 0]
    stretch = (np.linalg.norm(w1, axis=1)-np.linalg.norm(w0, axis=1))/dt[:, 0]
    curvature = np.linalg.norm(wm-(w0+dt0/dt*(w1-w0)), axis=1)
    values = np.column_stack((u0, l0, np.linalg.norm(u0, axis=1), np.linalg.norm(l0, axis=1),
        vu/10, vl/10, vw/10, acceleration/100, angular/20, np.linalg.norm(vw, axis=1)/10, stretch/10, curvature))
    features[rows, hands] = np.clip(values, -8, 8)
    return features, gate, anchors


class FreeArmResidual(nn.Module):
    """Shared arm scorer, max-pooled over reliable arms; no fixed striker ID."""
    def __init__(self, mode="motion"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown free-arm mode: {mode}")
        self.mode = mode
        width = HEAD_WIDTH + (FEATURE_WIDTH if mode == 'motion' else STATIC_WIDTH if mode == 'static' else 0)
        self.layers = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.layers[-1].weight); nn.init.zeros_(self.layers[-1].bias)

    def forward(self, head, arms, gate):
        output = head.new_zeros(len(head)) + self.layers[-1].weight.sum()*0
        active = gate.any(dim=1)
        if not active.any():
            return output
        head, arms, gate = head[active], arms[active], gate[active]
        rows, hands = gate.nonzero(as_tuple=True)
        inputs = head[rows]
        if self.mode != 'head_control':
            width = FEATURE_WIDTH if self.mode == 'motion' else STATIC_WIDTH
            inputs = torch.cat((inputs, arms[rows, hands, :width]), dim=1)
        values = torch.full(gate.shape, -torch.inf, dtype=head.dtype, device=head.device)
        values[rows, hands] = self.layers(inputs).squeeze(-1)
        output[active] = values.amax(dim=1)
        return output


def score_logits(scores):
    p = np.clip(np.asarray(scores, dtype=float), 1e-12, 1-1e-12)
    return np.log(p)-np.log1p(-p)


@torch.inference_mode()
def refine_scores(scores, heads, arms, gate, candidates, networks, *, strength=1.):
    base = np.asarray(scores, dtype=float)
    head = np.asarray(heads, dtype=np.float32); features = np.asarray(arms, dtype=np.float32)
    reliable, candidate = np.asarray(gate), np.asarray(candidates)
    n = len(base)
    if (base.shape != (n,) or not np.isfinite(base).all() or ((base < 0) | (base > 1)).any()
            or head.shape != (n, HEAD_WIDTH) or features.shape != (n, 4, FEATURE_WIDTH)
            or not np.isfinite(head).all() or not np.isfinite(features).all()
            or reliable.shape != (n, 4) or reliable.dtype != bool
            or candidate.shape != (n,) or candidate.dtype != bool
            or not networks or len({net.mode for net in networks}) != 1
            or not np.isfinite(strength) or not 0 <= strength <= 1):
        raise ValueError("Expected aligned finite probabilities/features, boolean arm/candidate gates and a shared-mode ensemble")
    if not strength:
        return base.copy()
    rows = np.flatnonzero(candidate & reliable.any(axis=1)); out = base.copy()
    if len(rows):
        predictions = []
        for net in networks:
            device = next(net.parameters()).device
            values = [torch.from_numpy(v[rows]).to(device) for v in (head, features, reliable)]
            predictions.append(net(*values).cpu().numpy())
        delta = strength*np.mean(predictions, axis=0)
        if not np.isfinite(delta).all():
            raise ValueError("Free-arm network produced nonfinite corrections")
        changed = delta != 0
        out[rows[changed]] = 1/(1+np.exp(-np.clip(score_logits(base[rows[changed]])+delta[changed], -30, 30)))
    return out
