"""Experimental per-arm association with the automatic completed shuttle track."""
import numpy as np
import torch
from torch import nn
from . import hit_free_arm as free, hit_kinematics as kin

VERSION = 'completed-track-arm-association-v1'
MODES = ('association_motion', 'association_static', 'arm_control', 'head_control')
HEAD_WIDTH = free.HEAD_WIDTH
ASSOCIATION_WIDTH = 9
FEATURE_WIDTH = free.FEATURE_WIDTH + ASSOCIATION_WIDTH
score_logits = free.score_logits


def association_features(times_s, pose, kinematics, image_size, main_view=None):
    """Associate each reliable arm with a completed position, not a chosen wrist.

    The existing raw kinematic channels 10/11 are normalized image coordinates:
    observed points, internal linear interpolation, or pre-onset outgoing-line
    extrapolation. Channels 0/2/3 state observation status and adjacent observed
    point ages. These automatic uncertainties remain explicit learned inputs.
    """
    arms, gate, anchors = free.arm_features(times_s, pose, main_view)
    raw = np.asarray(kinematics, dtype=float)
    size = np.asarray(image_size, dtype=float)
    n = len(arms)
    if (raw.shape != (n, kin.FEATURE_COUNT) or np.isinf(raw).any()
            or size.shape != (2,) or not np.isfinite(size).all() or (size <= 0).any()):
        raise ValueError('Expected raw native kinematics and positive image dimensions')
    supported = np.isfinite(raw[:, [0, 2, 3, 10, 11]]).all(axis=1)
    gate = gate & supported[:, None]
    features = np.zeros((n, 4, FEATURE_WIDTH), dtype=np.float32)
    rows, hands = np.nonzero(gate)
    if not len(rows):
        return features, gate, anchors
    points = np.asarray(pose['xy'], dtype=float)
    height = np.asarray(pose['height'], dtype=float)
    people, hand = hands//2, hands % 2
    joints = hand[:, None] + np.array([0, 2, 4])
    limb = points[rows[:, None], people[:, None], joints]
    shoulder, elbow, wrist = limb[:, 0], limb[:, 1], limb[:, 2]
    ball = raw[rows, 10:12] * size
    scale = height[rows, people, None]
    direction = np.where((wrist-shoulder)[:, 0] < 0, -1., 1.)
    bs, bw, extension = (ball-shoulder)/scale, (ball-wrist)/scale, 1.5*(wrist-elbow)/scale
    fraction = np.clip(np.sum(bw*extension, axis=1)/np.maximum(np.sum(extension*extension, axis=1), 1e-12), 0, 1)
    distance = np.linalg.norm(bw-fraction[:, None]*extension, axis=1)
    bs[:, 0] *= direction; bw[:, 0] *= direction
    values = np.column_stack((bs, bw, np.linalg.norm(bw, axis=1), distance,
                              raw[rows, 0], raw[rows, 2]/.5, raw[rows, 3]/.5))
    features[rows, hands, :free.FEATURE_WIDTH] = arms[rows, hands]
    features[rows, hands, free.FEATURE_WIDTH:] = np.clip(values, -8, 8)
    return features, gate, anchors


class AssociationResidual(nn.Module):
    """Shared scorer with paired controls on exactly the same evidence gate."""
    def __init__(self, mode='association_motion'):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'Unknown association mode: {mode}')
        self.mode = mode
        widths = dict(association_motion=FEATURE_WIDTH, association_static=free.STATIC_WIDTH+ASSOCIATION_WIDTH,
                      arm_control=free.FEATURE_WIDTH, head_control=0)
        self.layers = nn.Sequential(nn.Linear(HEAD_WIDTH+widths[mode], 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.layers[-1].weight); nn.init.zeros_(self.layers[-1].bias)

    def forward(self, head, arms, gate):
        output = head.new_zeros(len(head)) + self.layers[-1].weight.sum()*0
        active = gate.any(dim=1)
        if not active.any():
            return output
        head, arms, gate = head[active], arms[active], gate[active]
        rows, hands = gate.nonzero(as_tuple=True)
        inputs = head[rows]; features = arms[rows, hands]
        if self.mode == 'association_static':
            features = torch.cat((features[:, :free.STATIC_WIDTH], features[:, free.FEATURE_WIDTH:]), dim=1)
        elif self.mode == 'arm_control':
            features = features[:, :free.FEATURE_WIDTH]
        if self.mode != 'head_control':
            inputs = torch.cat((inputs, features), dim=1)
        values = torch.full(gate.shape, -torch.inf, dtype=head.dtype, device=head.device)
        values[rows, hands] = self.layers(inputs).squeeze(-1)
        output[active] = values.amax(dim=1)
        return output


@torch.inference_mode()
def refine_scores(scores, heads, arms, gate, candidates, networks, *, strength=1.):
    base = np.asarray(scores, dtype=float)
    head = np.asarray(heads, dtype=np.float32); features = np.asarray(arms, dtype=np.float32)
    reliable, candidate = np.asarray(gate), np.asarray(candidates)
    n = len(base)
    if (base.shape != (n,) or not np.isfinite(base).all() or ((base < 0) | (base > 1)).any()
            or head.shape != (n, HEAD_WIDTH) or features.shape != (n, 4, FEATURE_WIDTH)
            or not np.isfinite(head).all() or not np.isfinite(features).all()
            or reliable.shape != (n, 4) or reliable.dtype != bool or candidate.shape != (n,) or candidate.dtype != bool
            or not networks or len({net.mode for net in networks}) != 1
            or not np.isfinite(strength) or not 0 <= strength <= 1):
        raise ValueError('Expected finite aligned probabilities/features and boolean shared evidence gates')
    out = base.copy()
    if not strength:
        return out
    rows = np.flatnonzero(candidate & reliable.any(axis=1))
    if len(rows):
        predictions = []
        for net in networks:
            device = next(net.parameters()).device
            values = [torch.from_numpy(v[rows]).to(device) for v in (head, features, reliable)]
            predictions.append(net(*values).cpu().numpy())
        delta = strength*np.mean(predictions, axis=0)
        if not np.isfinite(delta).all():
            raise ValueError('Association network produced nonfinite corrections')
        changed = delta != 0
        out[rows[changed]] = 1/(1+np.exp(-np.clip(score_logits(base[rows[changed]])+delta[changed], -30, 30)))
    return out
