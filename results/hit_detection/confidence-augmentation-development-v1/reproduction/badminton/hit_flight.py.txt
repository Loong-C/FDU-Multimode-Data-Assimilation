"""Development-validated geometric filtering of short stationary shuttle islands.

Two observed flight legs support a conservative image-plane consistency check.
They do not prove that every possible intermediate physical contact is absent.
"""

import numpy as np


RULE_VERSION = "top-flight-stationary-v1"
POLICY = dict(min_points=3, min_duration_s=.05, max_duration_s=.30,
              max_radius_width=.005, min_flank_gap_s=.08, max_left_gap_s=1.,
              max_right_gap_s=2., max_flight_gap_s=3., leg_window_s=.12,
              max_leg_sample_gap_s=.121, top_height=.10, min_vertical_speed_height_s=.5,
              max_fit_rmse_height=.02, max_boundary_dx_width=.15,
              min_island_height=.25, enhanced_radius_width=.01)


def _linear_leg(times, xy, indices, anchor):
    if len(indices) < POLICY["min_points"] or np.max(np.diff(times[indices])) > POLICY["max_leg_sample_gap_s"]:
        return None
    dt = times[indices] - times[anchor]
    design = np.column_stack((np.ones(len(indices)), dt))
    fit = np.linalg.lstsq(design, xy[indices], rcond=None)[0]
    error = np.linalg.norm(xy[indices] - design @ fit, axis=1)
    return fit[1], float(np.sqrt(np.mean(error ** 2)))


def stationary_island_mask(times_s, raw_xy, image_size, *, main_view=None, enhanced_xy=None):
    """Return a rejection mask and witnesses using only original detections as evidence.

    A short stationary cluster needs an observed rapid top exit before it and a
    downward top re-entry afterwards in the same camera shot. After confirmation,
    nearby heatmap points inside that same gap are also masked to prevent filling
    the rejected island back in. Inputs, including the original CSV data, are not
    modified. Missing either flight leg means abstaining.
    """
    t = np.asarray(times_s, dtype=float)
    raw = np.asarray(raw_xy, dtype=float)
    size = np.asarray(image_size, dtype=float)
    view = np.ones(len(t), dtype=bool) if main_view is None else np.asarray(main_view, dtype=bool)
    enhanced = raw if enhanced_xy is None else np.asarray(enhanced_xy, dtype=float)
    if (t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or raw.shape != (len(t), 2) or enhanced.shape != raw.shape or view.shape != t.shape
            or size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0)):
        raise ValueError("Expected increasing source times, aligned xy/view arrays, and positive image dimensions")
    w, h = size
    seen = np.flatnonzero(np.isfinite(raw).all(axis=1) & (raw >= 0).all(axis=1)
                         & (raw < size).all(axis=1) & view)
    groups = np.split(seen, np.flatnonzero(np.diff(seen) > 1) + 1)
    rejected = np.zeros(len(t), dtype=bool)
    evidence = []
    eps = 1e-9
    for index in range(1, len(groups) - 1):
        before, island, after = groups[index - 1:index + 2]
        if min(len(before), len(island), len(after)) < POLICY["min_points"]:
            continue
        duration = t[island[-1]] - t[island[0]]
        center = np.median(raw[island], axis=0)
        radius = np.max(np.linalg.norm(raw[island] - center, axis=1))
        if not (POLICY["min_duration_s"] - eps <= duration <= POLICY["max_duration_s"] + eps
                and radius <= POLICY["max_radius_width"] * w):
            continue
        lo, hi = int(before[-1]), int(after[0])
        left_gap, right_gap = t[island[0]] - t[lo], t[hi] - t[island[-1]]
        if not (POLICY["min_flank_gap_s"] - eps <= left_gap <= POLICY["max_left_gap_s"] + eps
                and POLICY["min_flank_gap_s"] - eps <= right_gap <= POLICY["max_right_gap_s"] + eps
                and t[hi] - t[lo] <= POLICY["max_flight_gap_s"] + eps and view[lo:hi + 1].all()):
            continue
        incoming = before[t[before] >= t[lo] - POLICY["leg_window_s"] - eps]
        outgoing = after[t[after] <= t[hi] + POLICY["leg_window_s"] + eps]
        left, right = _linear_leg(t, raw, incoming, lo), _linear_leg(t, raw, outgoing, hi)
        if left is None or right is None:
            continue
        lv, le = left; rv, re = right
        compatible = (max(raw[lo, 1], raw[hi, 1]) <= POLICY["top_height"] * h
            and lv[1] < -POLICY["min_vertical_speed_height_s"] * h
            and rv[1] > POLICY["min_vertical_speed_height_s"] * h
            and max(le, re) <= POLICY["max_fit_rmse_height"] * h
            and abs(raw[lo, 0] - raw[hi, 0]) <= POLICY["max_boundary_dx_width"] * w
            and center[1] >= POLICY["min_island_height"] * h)
        if not compatible:
            continue
        same_gap = np.arange(lo + 1, hi)
        near = np.isfinite(enhanced[same_gap]).all(axis=1)
        near &= np.linalg.norm(enhanced[same_gap] - center, axis=1) <= POLICY["enhanced_radius_width"] * w
        rejected_frames = np.union1d(island, same_gap[near])
        rejected[rejected_frames] = True
        evidence.append(dict(rule_version=RULE_VERSION, source_island_frames=island.tolist(),
                             rejected_frames=rejected_frames.tolist(), before_frames=incoming.tolist(),
                             after_frames=outgoing.tolist(), center_px=center.tolist(),
                             radius_px=float(radius), duration_s=float(duration),
                             boundary_y_px=[float(raw[lo, 1]), float(raw[hi, 1])],
                             boundary_vertical_velocity_px_s=[float(lv[1]), float(rv[1])],
                             leg_rmse_px=[le, re]))
    return rejected, evidence
