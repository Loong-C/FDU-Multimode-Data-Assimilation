"""Native-clock offset supervision; reference locations are never inference inputs."""
import numpy as np
from badminton import hit_kinematics as kin


def timing_targets(times_s, reference_frames, candidates, source_loss_mask, *, window_s=.16):
    """Nearest in-run target, clamped to the fixed decoder's two-frame support.

    Retain the original uncertainty mask. References outside the connected
    automatic candidate run are not borrowed into it. Equal-time-distance ties
    choose the earlier reference. Labels only construct supervision here.
    """
    t = np.asarray(times_s, dtype=float)
    refs = np.asarray(reference_frames)
    candidate, mask = np.asarray(candidates), np.asarray(source_loss_mask)
    n = len(t)
    if (t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or refs.ndim != 1 or not np.issubdtype(refs.dtype, np.integer) or np.any(np.diff(refs) < 0)
            or (len(refs) and (refs.min() < 0 or refs.max() >= n))
            or candidate.shape != (n,) or candidate.dtype != bool or mask.shape != (n,) or mask.dtype != bool
            or not np.isfinite(window_s) or window_s <= 0):
        raise ValueError("Expected source-clock references and boolean candidate/uncertainty masks")
    target = np.zeros(n, dtype=np.float32)
    weight = np.zeros(n, dtype=np.float32)
    assigned = np.full(n, -1, dtype=np.int64)
    rows = np.flatnonzero(candidate)
    if len(rows):
        cuts = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > kin.MACRO_GAP_S)) + 1
        for run in np.split(rows, cuts):
            if len(run) < 3:
                continue
            local = refs[(refs >= run[0]) & (refs <= run[-1])]
            if not len(local):
                continue
            hi = np.searchsorted(t[local], t[run]).clip(0, len(local) - 1)
            lo = np.maximum(0, hi - 1)
            nearest = np.where(abs(t[local[lo]] - t[run]) <= abs(t[local[hi]] - t[run]) + 1e-9, lo, hi)
            chosen = local[nearest]
            distance = abs(t[chosen] - t[run])
            keep = (distance <= window_s + 1e-9) & mask[run]
            selected, chosen, distance = run[keep], chosen[keep], distance[keep]
            low = np.maximum(run[0], selected - 2)
            high = np.minimum(run[-1], selected + 2)
            clamped = np.clip(chosen, low, high)
            target[selected] = t[clamped] - t[selected]
            weight[selected] = np.exp(-.5 * (distance / .08) ** 2)
            assigned[selected] = chosen
    return dict(target_offset_s=target, timing_weight=weight, timing_mask=weight > 0,
                assigned_reference_frame=assigned)
