"""Offline racket-contact detection on a source-clock, unfilled 2-D shuttle track.

The model compares incoming and outgoing motion on several time scales. Feature
windows stop at unsupported gaps. A score orders candidates; it is not a
calibrated probability of racket contact.
"""

from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.special import expit


DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "results/hit_detection/temporal_hit_model.npz"
MODEL_VERSION = 1
WINDOWS_S = (.105, .18, .31)
MAX_GAP_S = .24
FEATURE_COUNT = 6 + 22 * len(WINDOWS_S)


def _linear_leg(t, prefix, start, stop):
    """Observed counts, velocity, centre-point extrapolation and RMS fit error."""
    sums = prefix[stop] - prefix[start]
    n, ts, ts2, xs, ys, tx, ty, norm2 = sums.T
    count = np.maximum(n, 1)
    mean_t = ts / count
    denom = ts2 - ts * mean_t
    fit = (n >= 2) & (denom > 1.e-8)
    denom = np.where(fit, denom, 1)
    cov = np.column_stack((tx - xs * mean_t, ty - ys * mean_t))
    velocity = cov / denom[:, None]
    means = np.column_stack((xs, ys)) / count[:, None]
    contact = means + (t - mean_t)[:, None] * velocity
    residual = norm2 / count - np.sum(means ** 2, axis=1) - np.sum(cov * velocity, axis=1) / count
    velocity[~fit] = np.nan
    contact[~fit] = np.nan
    return n, velocity, contact, np.where(fit, np.sqrt(np.maximum(residual, 0)), np.nan)


def _segment_features(t, xy, seen):
    # Subtract the segment clock origin to keep the prefix regressions stable.
    t = t - t[0]
    n = len(t)
    row = np.arange(n)
    anchors = np.flatnonzero(seen)
    left_ix = np.searchsorted(anchors, row, side="right") - 1
    right_ix = np.searchsorted(anchors, row)
    left = anchors[np.maximum(left_ix, 0)]
    right = anchors[np.minimum(right_ix, len(anchors) - 1)]
    left_dt = np.where(left_ix >= 0, t - t[left], np.inf)
    right_dt = np.where(right_ix < len(anchors), t[right] - t, np.inf)
    # At missing frames use the nearest sample only as a geometry feature.
    nearest = np.where(left_dt <= right_dt, left, right)
    x, y = np.where(seen[:, None], xy, 0).T
    moments = np.column_stack((seen, t * seen, t*t * seen, x, y, t*x, t*y, x*x+y*y))
    prefix = np.vstack((np.zeros(8), moments.cumsum(axis=0)))
    columns = [np.abs(xy[nearest, 0] - .5), xy[nearest, 1], seen,
               np.minimum(.4, left_dt), np.minimum(.4, right_dt), np.minimum(.4, left_dt+right_dt)]
    for window in WINDOWS_S:
        start = np.searchsorted(t, t - window)
        end = np.searchsorted(t, t + window, side="right")
        nl, vl, pl, rl = _linear_leg(t, prefix, start, row + 1)
        nr, vr, pr, rr = _linear_leg(t, prefix, row, end)
        sl = np.linalg.norm(vl, axis=1)
        sr = np.linalg.norm(vr, axis=1)
        dl = vr-vl
        dot = np.sum(vl*vr, axis=1)
        jump = np.linalg.norm(dl, axis=1)
        columns.extend([
            nl / (row + 1 - start), nr / (end - row), np.abs(vl[:, 0]), vl[:, 1],
            np.abs(vr[:, 0]), vr[:, 1], sl, sr, sr-sl, np.abs(dl[:, 0]), dl[:, 1],
            jump, dot / np.maximum(sl * sr, .0001), jump / (.035 + sl + sr),
            np.linalg.norm(pl-pr, axis=1), rl, rr, vl[:, 0]*vr[:, 0],
            vl[:, 1]*vr[:, 1], np.abs(pr[:, 0]-.5), pr[:, 1], pl[:, 1],
        ])
    # A candidate inside a dropout needs observations on both sides. A clip
    # edge or an onset after a long gap can still produce an observed contact.
    nearby = np.minimum(left_dt, right_dt) <= .056
    bridged = seen | (left_dt+right_dt <= .135)
    local_count = prefix[np.searchsorted(t, t+.145, side="right"), 0] - prefix[np.searchsorted(t, t-.145), 0]
    eligible = nearby & bridged & (local_count >= 3)
    return np.column_stack(columns).astype(np.float32), eligible


def temporal_features(times_s, xy_px, image_size):
    """Compute features and evidence mask; NaNs indicate absent observations."""
    t = np.asarray(times_s, dtype=float)
    xy = np.asarray(xy_px, dtype=float)
    size = np.asarray(image_size, dtype=float)
    if t.ndim != 1 or xy.shape != (len(t), 2):
        raise ValueError("Expected one x,y pair per source timestamp")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("Source timestamps must be finite and strictly increasing")
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Expected a positive finite image width and height")
    xy = xy / size
    seen = np.isfinite(xy).all(axis=1)
    # Suppress isolated pixel teleports. The neighbouring samples must agree
    # tightly despite the excursion. No replacement centre is manufactured.
    indices = np.flatnonzero(seen)
    if len(indices) >= 3:
        a, b, c = indices[:-2], indices[1:-1], indices[2:]
        excursion = np.minimum(np.linalg.norm(xy[b]-xy[a], axis=1), np.linalg.norm(xy[b]-xy[c], axis=1))
        excursion_limit = .13 + 3*np.linalg.norm(xy[c]-xy[a], axis=1)
        seen[b[(t[c]-t[a] <= .09) & (excursion > excursion_limit)]] = False
    indices = np.flatnonzero(seen)
    features = np.full((len(t), FEATURE_COUNT), np.nan, np.float32)
    eligible = np.zeros(len(t), dtype=bool)
    # Fit independent legs in each contiguous run of observations. Long
    # dropouts have no feature window spanning their two endpoints.
    for group in np.split(indices, np.flatnonzero(np.diff(t[indices]) > MAX_GAP_S) + 1):
        if len(group) < 3:
            continue
        section = slice(group[0], group[-1] + 1)
        features[section], eligible[section] = _segment_features(t[section], xy[section], seen[section])
    return features, eligible


def load_model(path=DEFAULT_MODEL):
    """Load a numeric-only portable tree ensemble, with its frozen peak policy."""
    with np.load(path, allow_pickle=False) as src:
        model = {key: src[key] for key in src.files}
    if int(model["version"]) != MODEL_VERSION or int(model["feature_count"]) != FEATURE_COUNT:
        raise ValueError("Incompatible temporal hit model or feature schema")
    return model


def frame_scores(features, eligible, model):
    """Evaluate the exported additive trees; unobservable rows always score zero."""
    result = np.zeros(len(eligible))
    x = features[eligible]
    if not len(x):
        return result
    rows = np.arange(len(x))
    total = np.full(len(x), float(model["intercept"]))
    for root in model["roots"]:
        nodes = np.full(len(x), root, dtype=np.int32)
        for _ in range(int(model["depth"])):
            # A leaf points to itself in both directions.
            values = x[rows, model["feature"][nodes]]
            go_left = np.where(np.isnan(values), model["nan_left"][nodes], values <= model["threshold"][nodes])
            nodes = np.where(go_left, model["left"][nodes], model["right"][nodes])
        total += model["value"][nodes]
    result[eligible] = expit(total)
    return result


def ranked_peaks(times_s, scores, separation_s):
    """Descending-score local maxima after source-time nonmaximum suppression."""
    t = np.asarray(times_s)
    if not len(t):
        return []
    scores = np.asarray(scores)
    # Independently pad the edges of any hole in the source clock. Consecutive
    # input rows on opposite sides of such a hole are not temporal neighbours.
    bounds = np.r_[0, np.flatnonzero(np.diff(t) > MAX_GAP_S)+1, len(t)]
    peaks = np.concatenate([find_peaks(np.r_[-1., scores[a:b], -1.], height=1.e-8)[0]-1+a
                            for a, b in zip(bounds[:-1], bounds[1:])])
    # Use the timeline rather than a nominal FPS; also handles variable spacing.
    suppressed = np.zeros(len(t), bool)
    kept = []
    for i in peaks[np.argsort(-scores[peaks], kind="stable")]:
        if not suppressed[i]:
            kept.append(int(i))
            start = np.searchsorted(t, t[i]-separation_s+1.e-10, side="right")
            stop = np.searchsorted(t, t[i]+separation_s-1.e-10)
            suppressed[start:stop] = True
    return kept


def detect(times_s, xy_px, image_size, *, model=None):
    """Return chronological hits as frame (input row), time_s and score."""
    if model is None:
        model = load_model()
    features, eligible = temporal_features(times_s, xy_px, image_size)
    scores = frame_scores(features, eligible, model)
    peaks = ranked_peaks(times_s, scores, float(model["separation_s"]))
    return [dict(frame=i, time_s=float(times_s[i]), score=float(scores[i]))
            for i in sorted(peaks) if scores[i] >= float(model["score_cutoff"])]
