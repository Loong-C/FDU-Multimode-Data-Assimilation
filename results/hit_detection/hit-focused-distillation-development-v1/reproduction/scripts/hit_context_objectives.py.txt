"""Training-only hit consistency and preservation of a frozen timing teacher."""

import torch
from torch.nn import functional as F


def _validate(logits, targets, mask):
    if logits.shape != targets.shape or logits.shape != mask.shape:
        raise ValueError("Predictions, targets and frame mask must have matching shapes")
    if not all(torch.isfinite(value).all() for value in (logits, targets, mask)):
        raise ValueError("Nonfinite objective input")
    if torch.any((mask != 0) & (mask != 1)):
        raise ValueError("Expected a binary frame mask")


def binary_probability_kl(logits, targets, mask):
    """Mean KL for one probability head over valid frames, with a frozen teacher."""
    _validate(logits, targets, mask)
    if torch.any((targets < 0) | (targets > 1)):
        raise ValueError("Expected probability targets")
    target = targets.detach()
    entropy = -(torch.xlogy(target, target) + torch.xlogy(1 - target, 1 - target))
    kl = F.binary_cross_entropy_with_logits(logits, target, reduction="none") - entropy
    return (kl * mask).sum() / mask.sum().clamp_min(1)


def offset_preservation_loss(offset_logits, teacher_seconds, mask, *, scale_s=.020):
    """Mean squared physical-offset change in units of scale_s (default 20 ms).

    This is a soft prior on the parent's predictions, not extra timing truth.
    The mask marks real encoded rows and excludes only batch padding.
    """
    _validate(offset_logits, teacher_seconds, mask)
    if not 0 < scale_s < float('inf') or torch.any(torch.abs(teacher_seconds) > .08000001):
        raise ValueError("Expected a positive finite scale and offsets within +/-80 ms")
    difference = (.08 * torch.tanh(offset_logits) - teacher_seconds.detach()) / scale_s
    return (difference.square() * mask).sum() / mask.sum().clamp_min(1)
