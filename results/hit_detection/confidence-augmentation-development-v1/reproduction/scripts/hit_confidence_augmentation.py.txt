"""Training-only coherent attenuation of a frozen hit head and its prior."""

import numpy as np

from badminton import hit_temporal_calibration as context
from badminton import hit_trajectory_fusion as fusion


def attenuate_probability(probabilities, logit_shift):
    """Subtract a nonnegative log-odds shift; preserve exact endpoints.

    This changes a model input, never an event label. The odds form avoids
    log(0) and keeps an absent head's zero value exactly zero.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    if (not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
            or not np.isscalar(logit_shift) or not np.isfinite(logit_shift)
            or not 0 <= logit_shift <= 20):
        raise ValueError("Expected finite probabilities and a log-odds shift in [0, 20]")
    if logit_shift == 0:
        return p.copy()
    return p / (p + (1 - p) * np.exp(logit_shift))


def weakened_fusion_inputs(source, policy, *, logit_shift=2.):
    """Rebuild hit-context columns and composite prior on the same clock.

    Other heads, offsets, candidates, camera boundaries, trajectory, pose and
    supervision stay untouched. Ineligible source frames retain their original
    hit value. Returns synthetic features/prior, never an inference model.
    """
    n = len(source['times'])
    eligible = np.asarray(source['eligible'])
    if eligible.shape != (n,) or eligible.dtype != bool:
        raise ValueError("Expected a boolean source eligibility mask")
    pred = {key: np.asarray(source[key]) for key in context.HEADS}
    attenuated = attenuate_probability(pred['p_hit'], logit_shift)
    pred['p_hit'] = np.where(eligible, attenuated, pred['p_hit'])
    pred['eligible'] = eligible
    encoded, candidates, anchors = context.head_context(source['times'], pred, source.get('main_view'))
    if (not np.array_equal(candidates, source['candidates'])
            or not np.array_equal(anchors, source['context_anchors'])):
        raise ValueError("Synthetic inputs must preserve automatic candidates and sampling anchors")
    x = np.asarray(source['fusion_x'])
    if (x.shape != (n, fusion.INPUT_WIDTH) or x.dtype != np.float32
            or not np.isfinite(x).all()
            or not np.array_equal(x[:, :fusion.CONTEXT_WIDTH], source['context'])):
        raise ValueError("Expected the original finite fusion feature tensor")
    features = x.copy()
    features[:, :fusion.CONTEXT_WIDTH] = encoded
    base, _ = context.base_logits(pred, policy)
    return dict(features=features, base_logits=base, p_hit=pred['p_hit'])
