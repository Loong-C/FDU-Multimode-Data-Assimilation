"""Training-only emphasis on the hardest sampled, already labeled event bags."""
import math
import torch
from torch.nn import functional as F
from scripts.hit_event_training import weighted_peak_bce


def weighted_tail_peak_bce(logits, valid, targets, weights, *, fraction=.25):
    """Weighted BCE on the highest-loss fraction of sampled candidate groups.

    Difficulty is the unweighted per-group BCE, so a source weight does not
    change which groups are selected. Equal losses retain sample order. The
    mean event loss is kept separately by callers; this term adds emphasis,
    never invents labels, and is not used to select inference events.
    """
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError('Expected a finite fraction in (0, 1]')
    mean = weighted_peak_bce(logits, valid, targets, weights)
    if fraction == 1:
        return mean
    peaks = logits.masked_fill(~valid, -torch.inf).amax(dim=1)
    losses = F.binary_cross_entropy_with_logits(peaks, targets, reduction='none')
    count = max(1, math.ceil(len(losses) * fraction))
    selected = torch.argsort(losses.detach(), descending=True, stable=True)[:count]
    return (losses[selected] * weights[selected]).sum() / weights[selected].sum()
