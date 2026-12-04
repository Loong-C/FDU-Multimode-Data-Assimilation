"""Continuous-clock shuttle track cleaning and multi-scale ballistic/hinge features.

Evaluates every native frame inside active play without blindfolding occlusions:
1. Excises physically impossible supersonic tracker teleports (e.g. scoreboard latches)
   and rejects isolated tiny dead-ball micro-fragments surrounded by long silence.
2. Bridges internal rally dropouts/out-of-frame arcs (up to 2.2 s) via flanking
   velocity extrapolations so occluded smashes and ceiling clears stay localizable.
3. Projects initial outgoing trajectories backward into a pre-onset window before the
   first visible shuttle of a rally to localize occluded serves.
4. Contrasts smooth quadratic free-flight curvature against two-leg C0 velocity hinges,
   measures short-horizon pre/post displacements (separating held-in-hand shuttle from
   true serve launch), and measures post-impact trajectory rise/span to reject bounces.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


MACRO_GAP_S = 2.20
SERVE_SILENCE_S = 4.00
PRE_SERVE_WINDOW_S = 0.50
POST_TAIL_S = 0.10
WINDOWS_S = (0.075, 0.13, 0.21, 0.34, 0.52)
QUAD_WINDOWS_S = (0.16, 0.28, 0.45)
FEATURE_COUNT = 18 + 13 * len(WINDOWS_S) + 3 * len(QUAD_WINDOWS_S) + 12  # 104


def _validated_track(times_s, xy_px, image_size):
    t = np.asarray(times_s, dtype=float)
    size = np.asarray(image_size, dtype=float)
    if t.ndim != 1 or np.asarray(xy_px).shape != (len(t), 2):
        raise ValueError("Expected one x,y pair per source timestamp")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("Source timestamps must be finite and strictly increasing")
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Expected a positive finite image width and height")
    return t, np.asarray(xy_px, dtype=float), size


def clean_shuttle_track(times_s, xy_px, image_size):
    """Return (clean_xy_px, glitch_mask) after removing supersonic tracker excursions."""
    t, raw_xy, size = _validated_track(times_s, xy_px, image_size)
    # Subtract the source origin before window arithmetic. Nanosecond rounding
    # removes cancellation noise from long source clocks while preserving native
    # frame spacing, including variable-rate timestamps.
    if len(t):
        t = np.round(t - t[0], decimals=9)

    xy = raw_xy / size
    seen = np.isfinite(xy).all(axis=1)
    clean = seen.copy()

    # Pass 1: isolated 1-frame spikes and supersonic single-frame jumps
    idx = np.flatnonzero(clean)
    if len(idx) >= 3:
        a, b, c = idx[:-2], idx[1:-1], idx[2:]
        dab = np.linalg.norm(xy[b] - xy[a], axis=1)
        dbc = np.linalg.norm(xy[c] - xy[b], axis=1)
        dac = np.linalg.norm(xy[c] - xy[a], axis=1)
        dt_ac = t[c] - t[a]
        v_ab = dab / np.maximum(t[b] - t[a], 1e-6)
        v_bc = dbc / np.maximum(t[c] - t[b], 1e-6)
        v_ac = dac / np.maximum(dt_ac, 1e-6)
        spike1 = (dt_ac <= 0.12) & (np.minimum(dab, dbc) > 0.13 + 3.0 * dac)
        spike2 = (dt_ac <= 0.16) & (np.minimum(v_ab, v_bc) > 3.5) & (v_ac < 0.45 * (v_ab + v_bc))
        clean[b[spike1 | spike2]] = False

    # Pass 2: multi-frame supersonic excursions (e.g. interpolated jumps to TV scoreboards)
    for span in range(2, 9):
        idx = np.flatnonzero(clean)
        if len(idx) <= span:
            break
        step_v = np.linalg.norm(np.diff(xy[idx], axis=0), axis=1) / np.maximum(np.diff(t[idx]), 1e-6)
        if not np.any(step_v > 3.5):
            break
        a, c = idx[:-span], idx[span:]
        dt_ac = t[c] - t[a]
        v_ac = np.linalg.norm(xy[c] - xy[a], axis=1) / np.maximum(dt_ac, 1e-6)
        win_v = sliding_window_view(step_v, span)
        max_v = win_v.max(axis=1)
        bad = np.flatnonzero(
            (dt_ac <= 0.36) & (max_v > 3.5) & (v_ac < 1.8)
            & (win_v[:, 0] > 2.7) & (win_v[:, -1] > 2.7)
        )
        for k in bad:
            clean[idx[k + 1 : k + span]] = False

    # Pass 3: isolated start/end supersonic outlier at segment tips
    idx = np.flatnonzero(clean)
    if len(idx) >= 3:
        for i0, i1, i2 in ((idx[0], idx[1], idx[2]), (idx[-1], idx[-2], idx[-3])):
            dt01, dt12 = abs(t[i1] - t[i0]), abs(t[i2] - t[i1])
            if dt01 <= 0.09 and dt12 <= 0.09:
                v01 = np.linalg.norm(xy[i1] - xy[i0]) / max(dt01, 1e-6)
                v12 = np.linalg.norm(xy[i2] - xy[i1]) / max(dt12, 1e-6)
                if v01 > 3.6 and v12 < 1.4:
                    clean[i0] = False

    out_xy = np.where(clean[:, None], raw_xy, np.nan)
    return out_xy, (seen & ~clean)


def _linear_fit(eval_t, prefix, start, stop):
    """Vectorized OLS linear trajectory fit on [start, stop) evaluated at eval_t."""
    sums = prefix[stop] - prefix[start]
    n = sums[:, 0]
    ts = sums[:, 1]
    ts2 = sums[:, 2]
    xs = sums[:, 5]
    txs = sums[:, 6]
    ys = sums[:, 8]
    tys = sums[:, 9]
    norm2 = sums[:, 11]

    cnt = np.maximum(n, 1.0)
    mean_t = ts / cnt
    denom = ts2 - ts * mean_t
    ok = (n >= 2) & (denom > 1e-9)
    safe_denom = np.where(ok, denom, 1.0)

    cov_x = txs - xs * mean_t
    cov_y = tys - ys * mean_t
    vx = cov_x / safe_denom
    vy = cov_y / safe_denom
    mx = xs / cnt
    my = ys / cnt
    dt = eval_t - mean_t
    px = mx + dt * vx
    py = my + dt * vy
    res2 = norm2 / cnt - (mx * mx + my * my) - (cov_x * vx + cov_y * vy) / cnt
    rms = np.sqrt(np.maximum(res2, 0.0))

    one = n == 1
    vx = np.where(ok, vx, np.where(one, 0.0, np.nan))
    vy = np.where(ok, vy, np.where(one, 0.0, np.nan))
    px = np.where(ok, px, np.where(one, mx, np.nan))
    py = np.where(ok, py, np.where(one, my, np.nan))
    rms = np.where(ok, rms, 0.0)
    return n, np.column_stack((vx, vy)), np.column_stack((px, py)), rms


def _quadratic_fit(prefix, start, stop):
    """Vectorized quadratic ballistic fit x(t), y(t) on [start, stop): returns (rms, accel_y)."""
    sums = prefix[stop] - prefix[start]
    n, s1, s2, s3, s4 = sums[:, 0], sums[:, 1], sums[:, 2], sums[:, 3], sums[:, 4]
    sx, stx, st2x = sums[:, 5], sums[:, 6], sums[:, 7]
    sy, sty, st2y = sums[:, 8], sums[:, 9], sums[:, 10]
    norm2 = sums[:, 11]

    m = len(n)
    rms = np.full(m, np.nan, dtype=float)
    accel_y = np.full(m, np.nan, dtype=float)
    ok = n >= 4
    if not np.any(ok):
        return rms, accel_y

    idx = np.flatnonzero(ok)
    n_o = n[idx]
    mu = s1[idx] / n_o
    u2 = s2[idx] - 2 * mu * s1[idx] + mu**2 * n_o
    u3 = s3[idx] - 3 * mu * s2[idx] + 3 * mu**2 * s1[idx] - mu**3 * n_o
    u4 = s4[idx] - 4 * mu * s3[idx] + 6 * mu**2 * s2[idx] - 4 * mu**3 * s1[idx] + mu**4 * n_o

    rx0 = sx[idx]
    rx1 = stx[idx] - mu * sx[idx]
    rx2 = st2x[idx] - 2 * mu * stx[idx] + mu**2 * sx[idx]

    ry0 = sy[idx]
    ry1 = sty[idx] - mu * sy[idx]
    ry2 = st2y[idx] - 2 * mu * sty[idx] + mu**2 * sy[idx]

    A = np.zeros((len(idx), 3, 3), dtype=float)
    A[:, 0, 0] = n_o + 1e-8
    A[:, 0, 2] = A[:, 2, 0] = u2
    A[:, 1, 1] = u2 + 1e-8
    A[:, 1, 2] = A[:, 2, 1] = u3
    A[:, 2, 2] = u4 + 1e-8

    B = np.stack([np.column_stack((rx0, rx1, rx2)), np.column_stack((ry0, ry1, ry2))], axis=-1)
    sol = np.linalg.solve(A, B)
    fit_energy = np.sum(sol * B, axis=(1, 2))
    res2 = np.maximum((norm2[idx] - fit_energy) / n_o, 0.0)
    well_posed = u4 * u2 - u3**2 > 1e-11
    rms[idx] = np.where(well_posed, np.sqrt(res2), np.nan)
    accel_y[idx] = np.where(well_posed, 2.0 * sol[:, 2, 1], np.nan)
    return rms, accel_y


def _macro_segment_features(t, xy, seen, glitch, allow_pre_serve,
                            pre_serve_window_s=PRE_SERVE_WINDOW_S):
    """Compute (L, FEATURE_COUNT) continuous features for one rally macro-segment."""
    t = np.round(t - t[0], decimals=9)
    n = len(t)
    row = np.arange(n)
    vis = np.flatnonzero(seen)
    first_v, last_v = int(vis[0]), int(vis[-1])

    left_ix = np.searchsorted(vis, row, side="right") - 1
    right_ix = np.searchsorted(vis, row)
    has_left = left_ix >= 0
    has_right = right_ix < len(vis)
    left_v = vis[np.clip(left_ix, 0, len(vis) - 1)]
    right_v = vis[np.clip(right_ix, 0, len(vis) - 1)]

    left_dt = np.where(has_left, t - t[left_v], 2.5)
    right_dt = np.where(has_right, t[right_v] - t, 2.5)
    gap_dt = np.where(seen, 0.0, np.minimum(2.5, left_dt + right_dt))
    gap_phase = np.where(
        seen,
        0.5,
        np.where(
            has_left & has_right,
            left_dt / np.maximum(left_dt + right_dt, 1e-6),
            np.where(has_right, 0.0, 1.0),
        ),
    )

    x = np.where(seen, xy[:, 0], 0.0)
    y = np.where(seen, xy[:, 1], 0.0)
    s = seen.astype(float)
    t1 = t * s
    t2 = t1 * t
    t3 = t2 * t
    t4 = t3 * t
    moments = np.column_stack((
        s, t1, t2, t3, t4,
        x, t * x, t * t * x,
        y, t * y, t * t * y,
        x * x + y * y,
    ))
    prefix = np.vstack((np.zeros(12, dtype=float), np.cumsum(moments, axis=0)))

    init_end = int(np.searchsorted(t, t[first_v] + 0.22, side="right"))
    _, v_first, _, _ = _linear_fit(np.array([t[first_v]]), prefix, np.array([first_v]), np.array([init_end]))
    v0 = np.nan_to_num(v_first[0], nan=0.0)
    p0 = xy[first_v]

    alpha = np.where(
        has_left & has_right & (right_v > left_v),
        (t - t[left_v]) / np.maximum(t[right_v] - t[left_v], 1e-6),
        0.0,
    )
    interp_xy = np.where(
        seen[:, None],
        xy,
        np.where(
            (has_left & has_right)[:, None],
            xy[left_v] + alpha[:, None] * (xy[right_v] - xy[left_v]),
            np.where(
                (~has_left & has_right)[:, None],
                p0[None, :] + (t - t[first_v])[:, None] * v0[None, :],
                xy[left_v],
            ),
        ),
    )
    interp_xy = np.clip(interp_xy, -0.25, 1.25)

    def count_in(lo_t, hi_t):
        a = np.searchsorted(t, lo_t)
        b = np.searchsorted(t, hi_t, side="right")
        tot = np.maximum(b - a, 1)
        return (prefix[b, 0] - prefix[a, 0]) / tot

    is_pre = (~has_left) & has_right
    cols = [
        seen.astype(float),
        glitch.astype(float),
        np.minimum(2.0, left_dt),
        np.minimum(2.0, right_dt),
        np.minimum(2.0, gap_dt),
        gap_phase,
        is_pre.astype(float),
        np.minimum(3.0, np.maximum(0.0, t - t[first_v])),
        np.minimum(3.0, np.maximum(0.0, t[last_v] - t)),
        np.abs(interp_xy[:, 0] - 0.5),
        interp_xy[:, 0],
        interp_xy[:, 1],
        count_in(t - 0.12, t),
        count_in(t, t + 0.12),
        count_in(t - 0.45, t - 1e-6),
        count_in(t + 1e-6, t + 0.45),
        count_in(t - 1.20, t - 1e-6),
        count_in(t + 1e-6, t + 1.20),
    ]

    anchor_l_idx = np.where(seen, row, np.where(has_left, left_v, 0))
    anchor_r_idx = np.where(seen, row, np.where(has_right, right_v, n - 1))
    anchor_l_t = t[anchor_l_idx]
    anchor_r_t = t[anchor_r_idx]

    rms_hinge_by_w = {}
    for w in WINDOWS_S:
        l_start = np.searchsorted(t, anchor_l_t - w)
        l_stop = np.where(has_left, anchor_l_idx + 1, 0)
        _, vl, pl, rl = _linear_fit(t, prefix, l_start, l_stop)

        r_start = np.where(has_right, anchor_r_idx, n)
        r_stop = np.where(has_right, np.searchsorted(t, anchor_r_t + w, side="right"), n)
        _, vr, pr, rr = _linear_fit(t, prefix, r_start, r_stop)

        sl = np.linalg.norm(vl, axis=1)
        sr = np.linalg.norm(vr, axis=1)
        dv = vr - vl
        jump = np.linalg.norm(dv, axis=1)
        dot = np.sum(vl * vr, axis=1) / np.maximum(sl * sr, 1e-4)
        rel_jump = jump / (0.03 + sl + sr)
        miss = np.linalg.norm(pr - pl, axis=1)
        hinge_rms = 0.5 * (rl + rr)
        rms_hinge_by_w[w] = hinge_rms

        cols.extend([
            np.abs(vl[:, 0]), vl[:, 1],
            np.abs(vr[:, 0]), vr[:, 1],
            sl, sr, sr - sl,
            np.abs(dv[:, 0]), dv[:, 1],
            jump, dot, rel_jump,
            np.minimum(1.5, miss) + hinge_rms,
        ])

    hinge_ref = [rms_hinge_by_w[0.13], rms_hinge_by_w[0.21], rms_hinge_by_w[0.34]]
    for q, href in zip(QUAD_WINDOWS_S, hinge_ref):
        q_start = np.searchsorted(t, t - q)
        q_stop = np.searchsorted(t, t + q, side="right")
        q_rms, q_ay = _quadratic_fit(prefix, q_start, q_stop)
        cols.extend([q_rms, q_rms - href, q_ay])

    # Short-horizon displacements & strict 1-frame-excluded velocity hinge
    # (Cleanly separates stationary held shuttle from exact launch frame!)
    idx_m10 = np.searchsorted(t, t - 0.10).clip(0, n - 1)
    idx_p10 = (np.searchsorted(t, t + 0.10, side="right") - 1).clip(0, n - 1)
    idx_m22 = np.searchsorted(t, t - 0.22).clip(0, n - 1)
    idx_p22 = (np.searchsorted(t, t + 0.22, side="right") - 1).clip(0, n - 1)

    disp_l10 = np.linalg.norm(interp_xy - interp_xy[idx_m10], axis=1)
    disp_r10 = np.linalg.norm(interp_xy[idx_p10] - interp_xy, axis=1)
    disp_l22 = np.linalg.norm(interp_xy - interp_xy[idx_m22], axis=1)
    disp_r22 = np.linalg.norm(interp_xy[idx_p22] - interp_xy, axis=1)
    launch_ratio = disp_r22 / (0.012 + disp_l22)

    # Strict excluding-current-frame incoming [t-0.14, t) vs outgoing (t, t+0.14]
    sl_start = np.searchsorted(t, t - 0.14)
    sl_stop = row
    sr_start = np.minimum(row + 1, n)
    sr_stop = np.searchsorted(t, t + 0.14, side="right")
    _, v_sl, _, _ = _linear_fit(t, prefix, sl_start, sl_stop)
    _, v_sr, _, _ = _linear_fit(t, prefix, sr_start, sr_stop)
    strict_jump = np.linalg.norm(v_sr - v_sl, axis=1)

    p_start = np.searchsorted(t, t - 0.35)
    p_stop = row + 1
    ps = prefix[p_stop] - prefix[p_start]
    p_cnt = np.maximum(ps[:, 0], 1.0)
    p_var = np.maximum(ps[:, 11] / p_cnt - (ps[:, 5] / p_cnt) ** 2 - (ps[:, 8] / p_cnt) ** 2, 0.0)
    past_std = np.where(ps[:, 0] >= 2, np.sqrt(p_var), np.nan)

    back_far_err = np.hypot(interp_xy[:, 0] - 0.50, interp_xy[:, 1] - 0.46)
    back_near_err = np.hypot(interp_xy[:, 0] - 0.50, interp_xy[:, 1] - 0.60)

    future_y_min = np.full(n, np.nan)
    future_span = np.full(n, np.nan)
    f_stops = np.searchsorted(t, t + 1.20, side="right")
    for i in range(n):
        v_sub = vis[(vis >= i) & (vis < f_stops[i])]
        if len(v_sub) >= 1:
            pts = xy[v_sub]
            future_y_min[i] = float(pts[:, 1].min())
            future_span[i] = float(np.linalg.norm(pts - interp_xy[i], axis=1).max())
    future_rise = interp_xy[:, 1] - future_y_min

    cols.extend([
        disp_l10,
        disp_r10,
        disp_l22,
        disp_r22,
        launch_ratio,
        strict_jump,
        past_std,
        back_far_err,
        back_near_err,
        future_y_min,
        future_rise,
        future_span,
    ])

    feat = np.column_stack(cols).astype(np.float32)

    total_vis = len(vis)
    eligible = np.zeros(n, dtype=bool)
    if total_vis >= 3:
        eligible[first_v : last_v + 1] = True
        if allow_pre_serve:
            pre_lo = int(np.searchsorted(t, t[first_v] - pre_serve_window_s))
            eligible[pre_lo:first_v] = True
    return feat, eligible, interp_xy


def kinematic_features(times_s, xy_px, image_size, *, pre_serve_window_s=PRE_SERVE_WINDOW_S,
                       remove_spikes=True):
    """Compute features, eligibility and retained coordinates on the native clock.

    Disabling spike removal keeps finite input points and zeros the glitch flag;
    macro segmentation and isolated microfragment filtering still apply.
    """
    if not np.isfinite(pre_serve_window_s) or pre_serve_window_s < 0:
        raise ValueError("Pre-serve window must be finite and nonnegative")
    if not isinstance(remove_spikes, (bool, np.bool_)):
        raise ValueError("Expected a boolean spike-removal option")
    source_t = np.asarray(times_s, dtype=float)
    t = source_t
    if remove_spikes:
        clean_xy, glitch = clean_shuttle_track(t, xy_px, image_size)
    else:
        _, raw_xy, _ = _validated_track(t, xy_px, image_size)
        clean_xy = np.where(np.isfinite(raw_xy).all(axis=1)[:, None], raw_xy, np.nan)
        glitch = np.zeros(len(t), dtype=bool)
    if len(t):
        t = np.round(t - t[0], decimals=9)
    size = np.asarray(image_size, dtype=float)
    norm_xy = clean_xy / size
    seen = np.isfinite(norm_xy).all(axis=1)

    features = np.full((len(t), FEATURE_COUNT), np.nan, dtype=np.float32)
    eligible = np.zeros(len(t), dtype=bool)

    vis = np.flatnonzero(seen)
    if len(vis) < 3:
        return features, eligible, clean_xy

    cuts = np.flatnonzero(np.diff(t[vis]) > MACRO_GAP_S + 1e-9) + 1
    groups = np.split(vis, cuts)

    # Filter out isolated tiny dead-ball micro-fragments (e.g. 3-6 frames of player holding
    # shuttle during pre-serve preparation separated by >2.2s silence on both sides)
    kept_groups = []
    for gi, g in enumerate(groups):
        if len(g) < 3:
            continue
        if len(groups) > 1 and len(g) <= 8:
            span_xy = np.ptp(norm_xy[g], axis=0)
            diag = float(np.hypot(span_xy[0], span_xy[1]))
            dur = float(t[g[-1]] - t[g[0]])
            if diag < 0.14 and dur < 0.35:
                # Isolated stationary micro-blip during dead ball!
                clean_xy[g] = np.nan
                seen[g] = False
                continue
        kept_groups.append(g)

    prev_end_t = -np.inf
    for g in kept_groups:
        silence = float(t[g[0]] - prev_end_t) if np.isfinite(prev_end_t) else np.inf
        allow_pre = silence >= SERVE_SILENCE_S - 1e-9
        # Preserve inclusion of timestamps exactly on a window boundary after
        # relative-clock quantization, including fractional-rate frame phases.
        lo = int(np.searchsorted(t, t[g[0]] - (pre_serve_window_s if allow_pre else 0.0) - 1e-9))
        if np.isfinite(prev_end_t):
            prev_idx = int(np.searchsorted(t, prev_end_t, side="right"))
            lo = max(lo, prev_idx)
        hi = int(np.searchsorted(t, t[g[-1]] + POST_TAIL_S + 1e-9, side="right"))
        sec = slice(lo, hi)
        f_sec, e_sec, _ = _macro_segment_features(
            source_t[sec], norm_xy[sec], seen[sec], glitch[sec], allow_pre, pre_serve_window_s
        )
        features[sec] = f_sec
        eligible[sec] = e_sec
        prev_end_t = float(t[g[-1]])

    return features, eligible, clean_xy
