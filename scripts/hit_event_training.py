"""Training-only bags of candidate frames for peak-sensitive contact losses."""
import numpy as np
import torch
from torch.nn import functional as F


def event_bags(times_s, reference_frames, candidates, loss_mask, soft_targets,
               *, positive_radius_s=.05, negative_span_s=.22, projected_frames=None):
    """One positive bag per reachable reference; short clear-negative bags.

    Frames never cross camera exclusions, unknown supervision, or >50 ms clock
    gaps. Positive bags own the nearest reference (earlier on a 1 ns tie).
    Negative bags only use the original nearly-zero Gaussian targets. Missing
    positive bags are reported and never removed from evaluation references.
    Reference locations and bag membership are supervision, not model inputs.
    Optional projected output frames replace peak times for positive ownership.
    A projection outside its known candidate run (or -1) is not put in a bag.
    Negative labels still require the original nearly-zero Gaussian target.
    """
    t = np.asarray(times_s, dtype=float)
    refs = np.asarray(reference_frames)
    candidate, mask, y = np.asarray(candidates), np.asarray(loss_mask), np.asarray(soft_targets)
    n = len(t)
    if (t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or refs.ndim != 1 or not np.issubdtype(refs.dtype, np.integer) or np.any(np.diff(refs) <= 0)
            or (len(refs) and (refs.min() < 0 or refs.max() >= n))
            or candidate.shape != (n,) or candidate.dtype != bool
            or mask.shape != (n,) or mask.dtype != bool
            or y.shape != (n,) or not np.isfinite(y).all() or ((y < 0) | (y > 1)).any()
            or not np.isfinite(positive_radius_s) or positive_radius_s <= 0
            or not np.isfinite(negative_span_s) or negative_span_s <= 0):
        raise ValueError("Expected native-clock references, candidate and supervision masks, and soft labels")
    projected = np.arange(n) if projected_frames is None else np.asarray(projected_frames)
    if (projected.shape != (n,) or not np.issubdtype(projected.dtype, np.integer)
            or (len(projected) and (projected.min() < -1 or projected.max() >= n))):
        raise ValueError("Expected projected native frame indices or -1 for unavailable outputs")
    positive, negative, used = [], [], set()
    rows = np.flatnonzero(candidate & mask)
    if len(rows):
        cuts = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > .050000001)) + 1
        for run in np.split(rows, cuts):
            local = refs[(refs >= run[0]) & (refs <= run[-1])]
            run = run[(projected[run] >= run[0]) & (projected[run] <= run[-1])]
            if not len(run):
                continue
            output_times = t[projected[run]]
            assigned = np.full(len(run), -1, dtype=int)
            if len(local):
                hi = np.searchsorted(t[local], output_times).clip(0, len(local)-1)
                lo = np.maximum(0, hi-1)
                near = np.where(abs(t[local[lo]]-output_times) <= abs(t[local[hi]]-output_times)+1e-9, lo, hi)
                keep = abs(t[local[near]]-output_times) <= positive_radius_s+1e-9
                assigned[keep] = local[near[keep]]
                for ref in local:
                    frames = run[assigned == ref]
                    if len(frames):
                        positive.append(dict(reference_frame=int(ref), frames=frames.tolist()))
                        used.add(int(ref))
            clear = run[(assigned < 0) & (y[run] < 1e-4)]
            if not len(clear):
                continue
            for segment in np.split(clear, np.flatnonzero(np.diff(clear)>1)+1):
                bins = np.floor((t[segment]-t[segment[0]])/negative_span_s+1e-9).astype(int)
                for bag in np.split(segment, np.flatnonzero(np.diff(bins)>0)+1):
                    negative.append(bag.tolist())
    return dict(positive=positive, negative=negative,
                unrepresented_references=[int(r) for r in refs if r not in used])


def weighted_peak_bce(logits, valid, targets, weights):
    """Weighted BCE on each bag's maximum, without padded-frame gradients."""
    if (logits.ndim != 2 or valid.shape != logits.shape or valid.dtype != torch.bool
            or targets.shape != logits.shape[:1] or weights.shape != targets.shape
            or not valid.any(dim=1).all() or not torch.isfinite(logits[valid]).all()
            or not torch.isfinite(targets).all() or ((targets != 0) & (targets != 1)).any()
            or not torch.isfinite(weights).all() or (weights <= 0).any() or not len(targets)):
        raise ValueError("Expected nonempty bags, binary targets and positive finite weights")
    peaks = logits.masked_fill(~valid, -torch.inf).amax(dim=1)
    return (F.binary_cross_entropy_with_logits(peaks, targets, reduction='none')*weights).sum()/weights.sum()
