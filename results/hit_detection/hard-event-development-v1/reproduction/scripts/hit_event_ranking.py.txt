"""Training-only comparisons between a contact and its safe local competitors."""
import numpy as np
import torch
from torch.nn import functional as F
from scripts.hit_event_negatives import guarded_negative_bags


def local_event_pairs(times_s, reference_frames, candidates, loss_mask,
                      positive_bags, projected_frames, *, guard_s=.1, radius_s=.35,
                      positive_output_frames=None):
    """Pair existing positives with nearby known negatives of the same event.

    Neither labels nor original bags are changed. Negatives must pass the
    existing output-time guard around *every* reference, stay in the same
    contiguous supervised candidate run, and have this reference as their
    nearest owner (earlier on a 1 ns tie). Unknown regions and clock/camera
    gaps remain excluded. Explicit positive_output_frames may map departure
    reference anchors to existing visual references without changing positive
    frame membership. This function is never an inference input.
    """
    if not np.isfinite(radius_s) or radius_s <= guard_s:
        raise ValueError('Expected a local radius larger than the protected contact window')
    negatives = guarded_negative_bags(times_s, reference_frames, candidates, loss_mask,
                                      positive_bags, projected_frames, guard_s=guard_s)
    t, refs = np.asarray(times_s, float), np.asarray(reference_frames)
    c, mask, projected = np.asarray(candidates), np.asarray(loss_mask), np.asarray(projected_frames)
    anchors = np.asarray([b.get('reference_frame') for b in positive_bags] if positive_output_frames is None else positive_output_frames)
    if (anchors.shape != (len(positive_bags),) or (len(anchors) and
            (not np.issubdtype(anchors.dtype, np.integer) or not np.isin(anchors, refs).all()))):
        raise ValueError('Expected explicit output-reference anchors for every original positive bag')
    run_ids = np.full(len(t), -1, dtype=int)
    rows = np.flatnonzero(c & mask)
    cuts = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > .050000001)) + 1
    for i, run in enumerate(np.split(rows, cuts)):
        run_ids[run] = i
    safe = np.zeros(len(t), dtype=bool)
    for group in negatives:
        safe[group] = True
    negative_ids = np.flatnonzero(safe)
    owner = np.full(len(t), -1, dtype=int)
    if len(refs) and len(negative_ids):
        out = t[projected[negative_ids]]
        hi = np.searchsorted(t[refs], out).clip(0, len(refs) - 1)
        lo = np.maximum(hi - 1, 0)
        near = np.where(abs(out - t[refs[lo]]) <= abs(out - t[refs[hi]]) + 1e-9, lo, hi)
        owner[negative_ids] = refs[near]
    owned = {int(ref): negative_ids[owner[negative_ids] == ref] for ref in refs}
    pairs, missing, seen = [], [], set()
    for bag, output_ref in zip(positive_bags, anchors):
        ref = bag.get('reference_frame')
        frames = np.asarray(bag['frames'], dtype=int)
        if (not isinstance(ref, (int, np.integer)) or not 0 <= ref < len(t) or ref in seen
                or len(np.unique(run_ids[frames])) != 1 or run_ids[frames[0]] < 0
                or run_ids[ref] != run_ids[frames[0]]):
            raise ValueError('Expected one original positive bag per reference in a single known run')
        seen.add(int(ref))
        ids = owned[int(output_ref)]
        keep = ((run_ids[ids] == run_ids[frames[0]])
                & (abs(t[projected[ids]] - t[output_ref]) <= radius_s + 1e-9))
        ids = ids[keep]
        if len(ids):
            pairs.append(dict(reference_frame=int(ref), output_reference_frame=int(output_ref), positive_frames=frames.tolist(), negative_frames=ids.tolist()))
        else:
            missing.append(int(ref))
    return dict(pairs=pairs, without_local_negative=missing, positive_bags_count=len(positive_bags))


def weighted_local_rank_loss(positive_logits, positive_valid, negative_logits,
                             negative_valid, weights, *, margin=1.):
    """Softplus(margin + strongest competitor - strongest contact), per event."""
    tensors = ((positive_logits, positive_valid), (negative_logits, negative_valid))
    if (not np.isfinite(margin) or margin < 0 or weights.ndim != 1 or not len(weights)
            or not torch.isfinite(weights).all() or (weights <= 0).any()
            or any(z.ndim != 2 or valid.shape != z.shape or valid.dtype != torch.bool
                   or z.shape[0] != len(weights) or not valid.any(dim=1).all()
                   or not torch.isfinite(z[valid]).all() for z, valid in tensors)):
        raise ValueError('Expected paired nonempty finite bags and positive event weights')
    positive = positive_logits.masked_fill(~positive_valid, -torch.inf).amax(dim=1)
    negative = negative_logits.masked_fill(~negative_valid, -torch.inf).amax(dim=1)
    losses = F.softplus(margin + negative - positive)
    return (losses * weights).sum() / weights.sum()
