"""Training-only output locations for isolated peaks of the frozen decoder."""
import numpy as np
from badminton.hit_kinematics import MACRO_GAP_S


def isolated_contact_frames(times_s, candidates, offsets_s, *, offset_gain=.7,
                            main_view=None, clean_seen=None):
    """Project every candidate as the only accepted peak in its decoder run.

    Uses the decoder's +/-2 native-frame snapping and, when clean_seen is
    supplied, its visible-ball one-frame visual alignment. Main-view boundaries
    are separate decoding domains. -1 denotes an excluded/too-short run.

    This is a training surrogate, not full inference: competing accepted peaks
    can constrain shifts, and wrist rescue is not represented. No references or
    supervision are read. Actual multi-event outputs must still be evaluated.
    """
    t = np.asarray(times_s, dtype=float)
    candidate, offsets = np.asarray(candidates), np.asarray(offsets_s, dtype=float)
    n = len(t)
    view = np.ones(n, dtype=bool) if main_view is None else np.asarray(main_view)
    seen = None if clean_seen is None else np.asarray(clean_seen)
    if (t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or candidate.shape != (n,) or candidate.dtype != bool
            or offsets.shape != (n,) or not np.isfinite(offsets).all()
            or view.shape != (n,) or view.dtype != bool
            or (seen is not None and (seen.shape != (n,) or seen.dtype != bool))
            or not np.isfinite(offset_gain)):
        raise ValueError("Expected increasing native clocks, finite offsets and boolean masks")
    output = np.full(n, -1, dtype=np.int64)
    view_rows = np.flatnonzero(view)
    if not len(view_rows):
        return output
    for domain in np.split(view_rows, np.flatnonzero(np.diff(view_rows) > 1)+1):
        rows = domain[candidate[domain]]
        if not len(rows):
            continue
        cuts = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > MACRO_GAP_S))+1
        for run in np.split(rows, cuts):
            if len(run) < 3:
                continue
            # Increasing alternatives make argmin's first-on-tie rule agree
            # with decode_events, including clipped run endpoints.
            alternatives = np.clip(run[:,None]+np.arange(-2,3), run[0], run[-1])
            distance = abs(t[alternatives]-(t[run]+offset_gain*offsets[run])[:,None])
            dest = alternatives[np.arange(len(run)), distance.argmin(axis=1)]
            if seen is not None:
                dest = np.maximum(domain[0], dest-seen[dest].astype(int))
            output[run] = dest
    return output
