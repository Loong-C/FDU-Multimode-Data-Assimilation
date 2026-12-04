"""Apply an additive timing correction to frozen source-frame contact peaks."""

from pathlib import Path

import numpy as np

from .hit_detector import MAX_GAP_S


DEFAULT_CALIBRATION = Path(__file__).resolve().parents[1] / "results/hit_detection/raw-timing-calibration.json"


def apply(times, xy, events, offset_s):
    """Snap peak + offset_s to the closest source PTS in the same observation run.

    An offset below zero advances a late peak. Ties choose the earlier frame.
    Run boundaries and chronological event order bound the correction. The
    original peak remains auditable, including when a correction is reapplied.
    """
    times = np.asarray(times, dtype=float)
    xy = np.asarray(xy, dtype=float)
    if times.ndim != 1 or xy.shape != (len(times), 2):
        raise ValueError("Expected one x,y observation row per source PTS")
    if not np.isfinite(offset_s) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected finite increasing timestamps and a finite signed offset")
    events = list(events)
    peaks = []
    for event in events:
        f = event.get("peak_frame", event["frame"])
        pts = event.get("peak_time_s", event["time_s"])
        if not isinstance(f, (int, np.integer)) or not 0 <= f < len(times) or abs(times[f]-pts) > 1.e-8 or not np.isfinite(pts):
            raise ValueError("Peak frame and time must refer to the same source PTS")
        peaks.append(f)
    if np.any(np.diff(peaks) <= 0):
        raise ValueError("Expected chronologically ordered, distinct peaks")
    seen = np.flatnonzero(np.isfinite(xy).all(axis=1))
    cuts = np.flatnonzero(np.diff(times[seen]) > MAX_GAP_S) + 1
    starts = seen[np.r_[0, cuts]] if len(seen) else np.empty(0, int)
    ends = seen[np.r_[cuts-1, len(seen)-1]] if len(seen) else np.empty(0, int)
    result = [None] * len(peaks)
    forward = offset_s <= 0
    previous = -1 if forward else len(times)
    for i in (range(len(peaks)) if forward else reversed(range(len(peaks)))):
        peak = peaks[i]
        frame = peak
        run = np.searchsorted(starts, peak, side="right")-1
        if run >= 0 and peak <= ends[run]:
            lo = max(starts[run], previous+1) if forward else peak
            hi = peak if forward else min(ends[run], previous-1)
            target = times[peak] + offset_s
            right = int(np.clip(np.searchsorted(times, target), lo, hi))
            left = max(lo, right-1)
            frame = left if abs(times[left]-target) <= abs(times[right]-target)+1.e-12 else right
        previous = frame
        result[i] = dict(events[i], frame=int(frame), time_s=float(times[frame]),
                         peak_frame=int(peak), peak_time_s=float(times[peak]))
    return result
