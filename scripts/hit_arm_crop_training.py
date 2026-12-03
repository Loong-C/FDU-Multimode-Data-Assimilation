"""Label-independent native-clock camera crops for arm-residual training."""

import numpy as np

from badminton.hit_multimodal import main_view_runs
from scripts.train_hit_rally import build_sequence_targets


CROP_POLICY = "raw-arm-random-camera-v1"
CROP_SEED = 9087


def sample_windows(times_s, main_view, rng, *, count=16, minimum_s=.8, maximum_s=2.4):
    """Draw count windows per eligible automatic camera run without using labels.

    Draw a start uniformly among positions permitting minimum_s of context, then
    a last sample uniformly among admissible native timestamps. The returned
    stop is exclusive. Short runs have no draw; duplicate draws are retained.
    """
    t = np.asarray(times_s, dtype=float)
    view = np.asarray(main_view)
    if (t.ndim != 1 or view.shape != t.shape or view.dtype != bool or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0) or not isinstance(count, (int, np.integer))
            or isinstance(count, bool) or count < 0 or not np.isfinite([minimum_s, maximum_s]).all()
            or minimum_s <= 0 or maximum_s < minimum_s):
        raise ValueError("Expected increasing native times, boolean camera flags and valid crop limits")
    windows, audit = [], []
    for run in main_view_runs(view):
        start_max = int(np.searchsorted(t, t[run.stop - 1] - minimum_s + 1e-9, side="right") - 1)
        if start_max < run.start:
            audit.append(dict(run=[run.start, run.stop], reason="shorter_than_minimum", draws=[]))
            continue
        draws = []
        for _ in range(count):
            start = int(rng.integers(run.start, start_max + 1))
            end_min = int(np.searchsorted(t, t[start] + minimum_s - 1e-9))
            end_max = min(run.stop - 1, int(np.searchsorted(t, t[start] + maximum_s + 1e-9, side="right") - 1))
            end = int(rng.integers(end_min, end_max + 1))
            pair = (start, end + 1)
            windows.append(pair)
            draws.append(list(pair))
        audit.append(dict(run=[run.start, run.stop], reason="sampled", draws=draws))
    return windows, audit


def crop_targets(source_times, source_visual_frames, clean_seen, start, stop):
    """Rebuild hit targets from in-crop visual references using the existing lag policy.

    Preserve the original raw-training visual-to-departure conversion, including
    its recorded one-frame noninvertible cases. Outside contacts never supply
    Gaussian tails. Caller retains the source loss mask and source timestamps.
    """
    t = np.asarray(source_times, dtype=float)
    refs = np.asarray(source_visual_frames)
    seen = np.asarray(clean_seen)
    if (t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or not isinstance(start, (int, np.integer)) or not isinstance(stop, (int, np.integer))
            or not 0 <= start < stop <= len(t) or refs.ndim != 1
            or not np.issubdtype(refs.dtype, np.integer) or np.any(np.diff(refs) <= 0)
            or (len(refs) and (refs.min() < 0 or refs.max() >= len(t)))
            or seen.shape != (stop - start,) or seen.dtype != bool):
        raise ValueError("Expected source-frame references and clean visibility on the crop clock")
    retained = refs[(refs >= start) & (refs < stop)]
    local = retained - start
    following = np.minimum(local + 1, stop - start - 1)
    departure = np.where(seen[following] | seen[local], following, local)
    aligned = np.where(seen[departure], np.maximum(0, departure - 1), departure)
    clock = t[start:stop]
    target = build_sequence_targets(clock, clock[departure], np.array([], dtype=float))[:, 0]
    return target, dict(source_visual_frames=retained.tolist(),
                        source_departure_frames=(departure + start).tolist(),
                        discarded_outside_reference_frames=refs[(refs < start) | (refs >= stop)].tolist(),
                        noninvertible_visual_frames=retained[aligned != local].tolist())
