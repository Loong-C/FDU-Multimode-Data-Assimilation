"""Raw-video multimodal cues: main-view cut mask, gated sub-threshold heatmaps, player reach & swing.

Operates strictly on raw MP4 pixels, cached TrackNetV3 heatmaps, and public COCO
person detection weights without any external annotations:
1. Detects main-court camera frames vs close-up/replay broadcast cuts via background
   structural consistency against the clip's temporal median image.
2. Refines >0.5 TrackNet detections to subpixel centroids and recovers tightly gated
   (0.28 <= p < 0.50) motion-blurred shuttle points inside short in-rally gaps.
3. Tracks Far and Near players across green, blue, grey (All-England), and oblique
   courts, computing per-frame shuttle reachability and upper-body/racket swing impulses.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import cv2
from filelock import FileLock
import numpy as np
from scipy.ndimage import median_filter
import torch

from scripts.stage7_fetch_tracknet import digest

from .hit_kinematics import clean_shuttle_track
from .hit_flight import RULE_VERSION as FLIGHT_RULE_VERSION, stationary_island_mask
from .video_players import _detector as _person_detector, prepare_weights


HM_W, HM_H = 512, 288
CUE_CACHE_VERSION = 3


def main_view_runs(view):
    """Yield half-open native frame slices, split wherever the camera leaves the main view."""
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(view, dtype=bool), False]))
    for start, stop in edges.reshape(-1, 2):
        yield slice(int(start), int(stop))


def _clean_view_track(times, xy, size, view):
    clean = np.full_like(xy, np.nan, dtype=float)
    dropped = np.zeros(len(times), dtype=bool)
    for run in main_view_runs(view):
        clean[run], dropped[run] = clean_shuttle_track(times[run], xy[run], size)
    return clean, dropped


def _load_heatmaps(heatmap_zip):
    chunks = []
    with zipfile.ZipFile(heatmap_zip, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.endswith(".npy"):
                with zf.open(name) as handle:
                    chunks.append(np.lib.format.read_array(handle))
    if not chunks:
        raise ValueError(f"No heatmap arrays in {heatmap_zip}")
    return np.concatenate(chunks, axis=0)


def _subpixel_blob(hmap, mask, width, height):
    ys, xs = np.nonzero(mask)
    weights = np.maximum(hmap[ys, xs] - 0.12, 1e-4)
    wsum = float(weights.sum())
    cx = float((xs * weights).sum() / wsum)
    cy = float((ys * weights).sum() / wsum)
    u = (cx + 0.5) * width / HM_W
    v = (cy + 0.5) * height / HM_H
    return u, v, float(hmap[ys, xs].max()), len(xs)


def enhance_shuttle_from_heatmaps(times_s, xy_px, heatmap_zip, image_size, *, main_view=None,
                                 filter_stationary=True, return_filter_info=False):
    """Refine source detections and recover blurred gaps inside automatic camera shots.

    With an automatic view mask, the final flight filter rejects supported static
    islands after heatmap recovery. Optional diagnostics retain its source frames.
    The default three-item return remains compatible with existing callers.
    """
    t = np.asarray(times_s, dtype=float)
    w, h = map(float, image_size)
    raw = np.asarray(xy_px, dtype=float)
    view_ok = np.ones(len(t), dtype=bool) if main_view is None else np.asarray(main_view, dtype=bool)
    if view_ok.shape != (len(t),) or raw.shape != (len(t), 2):
        raise ValueError("Expected aligned native frames, xy coordinates and camera mask")
    clean_xy, _ = _clean_view_track(t, raw, (w, h), view_ok)
    heats = _load_heatmaps(heatmap_zip)
    if len(heats) != len(t):
        raise ValueError(f"Heatmap count {len(heats)} != frame count {len(t)}")

    out_xy = clean_xy.copy()
    peak_prob = np.zeros(len(t), dtype=np.float32)
    recovered = np.zeros(len(t), dtype=bool)

    def finish():
        # Without a camera mask, abstain from constructing evidence across shots.
        enabled = bool(filter_stationary and main_view is not None)
        rejected = np.zeros(len(t), dtype=bool)
        evidence = []
        if enabled:
            rejected, evidence = stationary_island_mask(
                t, raw, (w, h), main_view=view_ok, enhanced_xy=out_xy)
            out_xy[rejected] = np.nan
            recovered[rejected] = False
        info = dict(enabled=enabled, rule_version=FLIGHT_RULE_VERSION,
                    rejected_frames=np.flatnonzero(rejected).tolist(), evidence=evidence)
        result = (out_xy, peak_prob, recovered)
        return (*result, info) if return_filter_info else result

    vis = np.flatnonzero(np.isfinite(out_xy).all(axis=1))
    for i in vis:
        hm = heats[i]
        peak_prob[i] = float(hm.max())
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((hm > 0.50).astype(np.uint8))
        if num_labels > 1:
            best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            u, v, pmax, _ = _subpixel_blob(hm, labels == best_lbl, w, h)
            if np.hypot(u - out_xy[i, 0], v - out_xy[i, 1]) <= 16.0:
                out_xy[i] = [u, v]
                peak_prob[i] = pmax

    out_xy, _ = _clean_view_track(t, out_xy, (w, h), view_ok)
    vis = np.flatnonzero(np.isfinite(out_xy).all(axis=1))
    if len(vis) < 3:
        return finish()

    yy, xx = np.ogrid[:HM_H, :HM_W]
    first_v, last_v = int(vis[0]), int(vis[-1])
    recovery_view = view_ok.copy()
    for run in main_view_runs(view_ok):
        if np.count_nonzero(np.isfinite(out_xy[run]).all(axis=1)) < 3:
            recovery_view[run] = False

    # Recover only strictly inside active rally gaps (first_v < i < last_v) where both sides are main_view
    for i in range(first_v + 1, last_v):
        if not recovery_view[i] or np.isfinite(out_xy[i]).all():
            continue
        hm = heats[i]
        p_global = float(hm.max())
        peak_prob[i] = p_global
        if p_global < 0.27:
            continue

        r_pos = int(np.searchsorted(vis, i))
        il, ir = int(vis[r_pos - 1]), int(vis[r_pos])
        if not np.all(view_ok[il : ir + 1]):
            continue
        dt_l, dt_r = t[i] - t[il], t[ir] - t[i]
        gap = dt_l + dt_r
        if gap > 0.52:
            continue

        alpha = dt_l / max(gap, 1e-6)
        gate_uv = (1.0 - alpha) * out_xy[il] + alpha * out_xy[ir]
        rad_hm = min(48.0, 14.0 + 95.0 * min(dt_l, dt_r))
        gx, gy = gate_uv[0] * HM_W / w, gate_uv[1] * HM_H / h

        disk = (xx - gx) ** 2 + (yy - gy) ** 2 <= rad_hm ** 2
        if not np.any(disk):
            continue
        hm_g = np.where(disk, hm, 0.0)
        pmax = float(hm_g.max())
        if pmax < 0.27:
            continue

        thr = max(0.18, 0.50 * pmax)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((hm_g >= thr).astype(np.uint8))
        if num_labels <= 1:
            continue
        iy, ix = np.unravel_index(int(np.argmax(hm_g)), hm_g.shape)
        lbl = int(labels[iy, ix])
        if lbl == 0:
            continue
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area > 75 or max(int(stats[lbl, cv2.CC_STAT_WIDTH]), int(stats[lbl, cv2.CC_STAT_HEIGHT])) > 18:
            continue
        ring_vals = hm[disk & (labels != lbl)]
        bg_med = float(np.median(ring_vals)) if len(ring_vals) else 0.0
        if pmax < max(0.27, 3.5 * bg_med + 0.10):
            continue

        u, v, p_blob, _ = _subpixel_blob(hm, labels == lbl, w, h)
        out_xy[i] = [u, v]
        peak_prob[i] = p_blob
        recovered[i] = True

    out_xy, dropped = _clean_view_track(t, out_xy, (w, h), view_ok)
    recovered[dropped] = False
    return finish()


def _detect_main_view(grays):
    """Detect fixed main-court camera frames vs close-up/replay cuts from downsampled grayscale frames."""
    n, dh, dw = grays.shape
    if n < 5:
        return np.ones(n, dtype=bool)
    sample_idx = np.unique(np.linspace(0, n - 1, min(35, n)).astype(int))
    med = np.median(grays[sample_idx], axis=0).astype(np.float32)

    # Peripheral background mask (excludes the central singles player movement corridor)
    bg_mask = np.ones((dh, dw), dtype=bool)
    bg_mask[int(0.22 * dh) : int(0.95 * dh), int(0.24 * dw) : int(0.76 * dw)] = False
    ref_bg = med[bg_mask]
    ref_std = float(np.std(ref_bg))

    mad = np.empty(n, dtype=np.float32)
    corr = np.empty(n, dtype=np.float32)
    ref_centered = ref_bg - float(np.mean(ref_bg))
    ref_norm = float(np.linalg.norm(ref_centered)) + 1e-6

    for i in range(n):
        cur_bg = grays[i][bg_mask].astype(np.float32)
        mad[i] = float(np.median(np.abs(cur_bg - ref_bg)))
        if ref_std > 4.0:
            c = cur_bg - float(np.mean(cur_bg))
            corr[i] = float(np.dot(c, ref_centered) / ((float(np.linalg.norm(c)) + 1e-6) * ref_norm))
        else:
            corr[i] = 1.0

    # Main view agrees tightly with peripheral stadium/court median
    base_mad = float(np.percentile(mad, 25))
    main_view = (mad <= max(18.0, 3.2 * base_mad + 8.0)) & (corr >= 0.72)
    # If camera slightly pans or >85% fails (e.g. non-static handheld clip), fall back to keeping all frames
    if main_view.mean() < 0.25:
        return np.ones(n, dtype=bool)
    return main_view


def read_player_cue_cache(cache_dir, video_sha256):
    """Load the NPZ only when the sidecar binds its complete bytes to this video."""
    cache_dir = Path(cache_dir)
    with FileLock(str(cache_dir / ".swing.lock"), timeout=600):
        meta = json.loads((cache_dir / "player_swing_cues.json").read_text(encoding="utf-8"))
        path = cache_dir / "player_swing_cues.npz"
        if (not isinstance(meta, dict) or meta.get("version") != CUE_CACHE_VERSION
                or meta.get("video_sha256") != video_sha256):
            raise ValueError("Player cue cache changed or belongs to another source or version")
        checksum = digest(path)
        if checksum != meta.get("player_cues_sha256"):
            raise ValueError("Player cue cache changed or lacks its sealed content digest")
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}, checksum


def extract_player_and_swing_cues(video_path, cache_dir=None):
    """Track main_view, Far (0) & Near (1) player boxes, and racket swing impulses on an MP4."""
    video_path = Path(video_path)
    prepare_weights()
    video_sha = digest(video_path)

    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            cues, _ = read_player_cue_cache(cache_dir, video_sha)
            return cues
        except (ValueError, OSError, EOFError, zipfile.BadZipFile):
            pass

    net, device = _person_detector()
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if n <= 0 or fps <= 0:
        cap.release()
        raise ValueError(f"Cannot decode video {video_path}")

    stride = 2 if n > 120 else 1
    dw, dh = 640, round(h * 640 / w)
    grays = np.empty((n, dh, dw), dtype=np.uint8)

    raw_dets = [[] for _ in range(n)]
    x0, x1 = int(0.11 * w), int(0.89 * w)
    y0, y1 = int(0.08 * h), min(h, int(0.99 * h))
    fx0, fx1 = int(0.20 * w), int(0.80 * w)
    fy0, fy1 = int(0.12 * h), int(0.70 * h)

    pending, meta_idx = [], []

    def flush():
        if not pending:
            return
        with torch.inference_mode():
            outs = net(pending)
        for (fi, cx, cy, far_crop), out in zip(meta_idx, outs):
            boxes = out["boxes"].detach().cpu().numpy()
            scores = out["scores"].detach().cpu().numpy()
            labels = out["labels"].detach().cpu().numpy()
            keep = (labels == 1) & (scores >= 0.22)
            for bx, sc in zip(boxes[keep], scores[keep]):
                l, tp, r, bt = bx
                bw_b, bh_b = r - l, bt - tp
                if not (0.04 * h < bh_b < 0.56 * h and 0.015 * w < bw_b < 0.36 * w):
                    continue
                full_box = np.array([cx + l, cy + tp, cx + r, cy + bt], dtype=np.float32)
                foot_x = 0.5 * (full_box[0] + full_box[2])
                foot_y = full_box[3]
                if not (0.13 * w < foot_x < 0.87 * w and 0.28 * h < foot_y < 0.995 * h):
                    continue
                if far_crop and foot_y > 0.66 * h:
                    continue
                raw_dets[fi].append((float(sc), full_box))
        pending.clear()
        meta_idx.clear()

    try:
        for fi in range(n):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {fi} in {video_path}")
            grays[fi] = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (dw, dh), interpolation=cv2.INTER_AREA)
            if fi % stride == 0 or fi == n - 1:
                for xa, ya, xb, yb, fc in ((x0, y0, x1, y1, False), (fx0, fy0, fx1, fy1, True)):
                    rgb = cv2.cvtColor(bgr[ya:yb, xa:xb], cv2.COLOR_BGR2RGB)
                    pending.append(torch.from_numpy(rgb).permute(2, 0, 1).to(device, dtype=torch.float32) / 255.0)
                    meta_idx.append((fi, xa, ya, fc))
            if len(pending) >= 12:
                flush()
        flush()
    finally:
        cap.release()

    main_view = _detect_main_view(grays)

    foot_ys = [
        b[3] for fi, dets in enumerate(raw_dets) if main_view[fi]
        for sc, b in dets if sc >= 0.35 and 0.22 * w < 0.5 * (b[0] + b[2]) < 0.78 * w
    ]
    if len(foot_ys) >= 20:
        lo_q, hi_q = np.quantile(foot_ys, [0.25, 0.75])
        y_split = float(0.5 * (lo_q + hi_q)) if hi_q - lo_q > 0.08 * h else 0.59 * h
        y_split = float(np.clip(y_split, 0.46 * h, 0.68 * h))
    else:
        y_split = 0.59 * h

    boxes = np.full((n, 2, 4), np.nan, dtype=np.float32)
    conf = np.zeros((n, 2), dtype=np.float32)

    for fi in range(n):
        if not main_view[fi] or not raw_dets[fi]:
            continue
        for sc, bx in raw_dets[fi]:
            fx = 0.5 * (bx[0] + bx[2])
            fy = bx[3]
            bh_b = bx[3] - bx[1]
            side = int(fy > y_split)
            if side == 0 and bh_b > 0.36 * h:
                continue
            if side == 1 and bh_b < 0.09 * h:
                continue
            center_bias = 1.0 - 0.35 * ((fx - 0.5 * w) / (0.4 * w)) ** 2
            eff = sc * max(0.5, center_bias)
            prev_seen = np.flatnonzero(conf[max(0, fi - 4 * stride) : fi, side] > 0)
            if len(prev_seen):
                old = max(0, fi - 4 * stride) + int(prev_seen[-1])
                if main_view[old : fi + 1].all():
                    old_f = np.array([0.5 * (boxes[old, side, 0] + boxes[old, side, 2]), boxes[old, side, 3]])
                    dist = np.hypot(fx - old_f[0], fy - old_f[1])
                    scale = w * (0.04 + 0.26 * (fi - old) / fps)
                    eff *= 0.55 + 0.45 * np.exp(-0.5 * (dist / scale) ** 2)
            if eff > conf[fi, side]:
                boxes[fi, side] = bx
                conf[fi, side] = eff

    max_interp = max(2, int(round(0.35 * fps)))
    for side in (0, 1):
        seen = np.flatnonzero(conf[:, side] > 0)
        for a, b in zip(seen[:-1], seen[1:]):
            if 1 < b - a <= max_interp and main_view[a : b + 1].all():
                alpha = np.arange(1, b - a, dtype=np.float32)[:, None] / (b - a)
                boxes[a + 1 : b, side] = boxes[a, side] + alpha * (boxes[b, side] - boxes[a, side])
                conf[a + 1 : b, side] = 0.85 * min(conf[a, side], conf[b, side])

    sx, sy = dw / w, dh / h
    swing_raw = np.zeros((n, 2), dtype=np.float32)
    # Consume one adjacent-frame difference at a time to keep long clips in memory.
    next_diff = None
    for fi in range(n):
        previous_diff = next_diff
        next_diff = None
        if not main_view[fi]:
            continue
        if fi + 1 < n and main_view[fi + 1]:
            next_diff = cv2.absdiff(grays[fi + 1], grays[fi]).astype(np.float32)
        if previous_diff is not None and next_diff is not None:
            m = (previous_diff + next_diff) * 0.5
        elif previous_diff is not None:
            m = previous_diff
        elif next_diff is not None:
            m = next_diff
        else:
            continue
        for side in (0, 1):
            if conf[fi, side] <= 0 or not np.isfinite(boxes[fi, side]).all():
                continue
            l, tp, r, bt = boxes[fi, side]
            bw_b, bh_b = r - l, bt - tp
            cx = 0.5 * (l + r)
            hx0 = max(0, int(round((cx - 1.30 * bw_b) * sx)))
            hx1 = min(dw, int(round((cx + 1.30 * bw_b) * sx)))
            hy0 = max(0, int(round((tp - 0.52 * bh_b) * sy)))
            hy1 = min(dh, int(round((tp + 0.72 * bh_b) * sy)))
            patch = m[hy0:hy1, hx0:hx1]
            if patch.size < 16:
                continue
            tx0 = max(0, int(round((cx - 0.35 * bw_b) * sx)))
            tx1 = min(dw, int(round((cx + 0.35 * bw_b) * sx)))
            ty0 = max(0, int(round((tp + 0.15 * bh_b) * sy)))
            ty1 = min(dh, int(round((tp + 0.65 * bh_b) * sy)))
            torso = m[ty0:ty1, tx0:tx1]
            torso_base = float(np.median(torso)) if torso.size >= 4 else float(np.median(patch))
            q96 = float(np.quantile(patch, 0.96))
            q99 = float(np.quantile(patch, 0.99))
            swing_raw[fi, side] = max(0.0, 0.55 * q96 + 0.45 * q99 - 0.65 * torso_base)

    win = max(9, int(round(1.1 * fps)) // 2 * 2 + 1)
    swing_z = np.zeros_like(swing_raw)
    for run in main_view_runs(main_view):
        for side in (0, 1):
            s = swing_raw[run, side]
            if not np.any(s > 0):
                continue
            bg = median_filter(s, size=win, mode="nearest")
            mad = median_filter(np.abs(s - bg), size=win, mode="nearest")
            scale = max(float(np.median(mad)) * 1.4826, 2.2)
            swing_z[run, side] = np.clip((s - bg) / (scale + 1.4826 * mad * 0.5), -2.0, 10.0)

    out = dict(
        main_view=main_view,
        boxes_px=boxes,
        player_conf=conf,
        swing_raw=swing_raw,
        swing_z=swing_z,
        y_split_px=np.array(y_split, dtype=np.float32),
        image_size=np.array([w, h], dtype=np.int32),
    )

    if cache_dir is not None:
        if digest(video_path) != video_sha:
            raise ValueError("Source video changed while extracting player cues")
        with TemporaryDirectory(dir=cache_dir) as work:
            archive = Path(work) / "player_swing_cues.npz"
            sidecar = Path(work) / "player_swing_cues.json"
            np.savez_compressed(archive, **out)
            metadata = dict(version=CUE_CACHE_VERSION, video_sha256=video_sha, player_cues_sha256=digest(archive))
            sidecar.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            with FileLock(str(cache_dir / ".swing.lock"), timeout=600):
                archive.replace(cache_dir / archive.name)
                sidecar.replace(cache_dir / sidecar.name)
    return out


def reach_and_swing_alignment(times_s, xy_px, cues):
    """Compute conservative multimodal log-odds adjustment [N] from player reach and swing."""
    t = np.asarray(times_s, dtype=float)
    xy = np.asarray(xy_px, dtype=float)
    reach = np.zeros((len(t), 2), dtype=np.float32)
    boost = np.full(len(t), -8.0, dtype=np.float32)
    for run in main_view_runs(cues["main_view"]):
        reach[run], boost[run] = _shot_reach(t[run], xy[run], cues["image_size"],
                                             cues["boxes_px"][run], cues["player_conf"][run], cues["swing_z"][run])
    return reach, boost


def _shot_reach(t, xy, image_size, boxes, pconf, swing_z):
    """Estimate contact reach on one uninterrupted main camera shot."""
    n = len(t)
    w, h = map(float, image_size)
    clean_xy, _ = clean_shuttle_track(t, xy, (w, h))
    vis = np.flatnonzero(np.isfinite(clean_xy).all(axis=1))
    reach = np.zeros((n, 2), dtype=np.float32)
    boost = np.zeros(n, dtype=np.float32)
    if len(vis) < 3:
        return reach, boost

    ref_xy = clean_xy.copy()
    for a, b in zip(vis[:-1], vis[1:]):
        if 1 < b - a and t[b] - t[a] <= 2.20:
            alpha = ((t[a + 1 : b] - t[a]) / max(t[b] - t[a], 1e-6))[:, None]
            ref_xy[a + 1 : b] = clean_xy[a] + alpha * (clean_xy[b] - clean_xy[a])

    first_v = vis[0]
    init_sub = vis[t[vis] <= t[first_v] + 0.22]
    if len(init_sub) >= 2:
        dt_s = t[init_sub] - t[init_sub].mean()
        v0 = np.sum(dt_s[:, None] * clean_xy[init_sub], axis=0) / max(float(np.sum(dt_s * dt_s)), 1e-6)
        pre_idx = np.arange(np.searchsorted(t, t[first_v] - 0.50), first_v)
        ref_xy[pre_idx] = clean_xy[first_v] + (t[pre_idx] - t[first_v])[:, None] * v0[None, :]

    for i in range(n):
        pt = ref_xy[i]
        if not np.isfinite(pt).all():
            continue
        for side in (0, 1):
            if pconf[i, side] <= 0 or not np.isfinite(boxes[i, side]).all():
                continue
            l, tp, r, bt = boxes[i, side]
            bw_b, bh_b = max(r - l, 12.0), max(bt - tp, 24.0)
            cx = 0.5 * (l + r)
            ymin_r = tp - 0.62 * bh_b
            ymax_r = bt - 0.05 * bh_b
            dy = 0.0 if ymin_r <= pt[1] <= ymax_r else min(abs(pt[1] - ymin_r), abs(pt[1] - ymax_r))
            dx = max(0.0, abs(pt[0] - cx) - 0.45 * bw_b)
            norm_d2 = (dx / (0.95 * bw_b + 0.025 * w)) ** 2 + (dy / (0.65 * bh_b + 0.025 * h)) ** 2
            reach[i, side] = float(np.exp(-0.5 * min(norm_d2, 25.0)) * (0.65 + 0.35 * min(1.0, pconf[i, side])))

    both_tracked = np.all(pconf > 0.45, axis=1)
    best_side = np.argmax(reach, axis=1)
    max_reach = np.max(reach, axis=1)
    matched_swing = swing_z[np.arange(n), best_side]

    is_unseen = ~np.isfinite(clean_xy).all(axis=1)
    # Gentle, conservative multimodal fusion: helps unseen gaps & rejects mid-air impossible kinks
    swing_term = np.where(
        is_unseen,
        0.22 * np.clip(np.where(max_reach > 0.12, matched_swing, 0.5 * np.max(swing_z, axis=1)), -0.3, 3.0),
        0.12 * np.clip(matched_swing, -0.3, 2.5) * np.clip(max_reach, 0.2, 1.0),
    )
    far_from_both = both_tracked & (~is_unseen) & (clean_xy[:, 1] < 0.22 * h) & (max_reach < 0.015)
    penalty = np.where(far_from_both, -0.75, 0.0)
    boost = (swing_term + penalty).astype(np.float32)
    return reach, boost
