"""Extract left-video shuttle extent at published detections; no right camera or 3D data."""

from pathlib import Path

import cv2
import numpy as np


def blob_features(patch, background):
    center = (np.asarray(patch.shape) - 1) / 2
    yy, xx = np.indices(patch.shape)
    radius = np.hypot(yy - center[0], xx - center[1])
    diff = patch.astype(float) - background
    outer = diff[radius > 18]
    diff -= np.median(outer)
    cutoff = max(6.0, 4 * 1.4826 * np.median(np.abs(outer - np.median(outer))))
    # The light skirt remains reflective even over a moving dark lab background.
    mask = ((diff > cutoff) & (radius <= 20)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if count == 1:
        return None
    options = []
    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]
        x, y = centroids[i]
        dist = np.hypot(x - center[1], y - center[0])
        if 6 <= area <= 500 and dist <= 15 and max(stats[i, 2:4]) <= 34:
            weight = np.minimum(np.maximum(diff[labels == i], 0), 100).sum()
            options.append((weight * np.exp(-0.5 * (dist / 7.0) ** 2), i))
    if not options:
        return None
    idx = max(options)[1]
    y, x = np.nonzero(labels == idx)
    pts = np.column_stack([x, y])
    weight = np.clip(diff[y, x], 1.0, 100.0)
    center_px = np.average(pts, axis=0, weights=weight)
    cov = ((pts - center_px).T * weight) @ (pts - center_px) / weight.sum()
    diam = 4 * np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0.25))
    return dict(
        small_px=float(diam[0]),
        large_px=float(diam[1]),
        area_px=float(len(x)),
        flux=float(weight.sum()),
        contrast=float(np.quantile(diff[y, x], 0.85)),
        dx=float(center_px[0] - center[1]),
        dy=float(center_px[1] - center[0]),
    )


def read_images(folder, clock):
    cap = cv2.VideoCapture(str(Path(folder) / "CameraReaderL.avi"))
    images = []
    try:
        for _ in clock:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Missing frame in left source AVI")
            images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    return images


def from_images(images, seen, uv):
    n = len(images)
    background_ids = np.unique(np.linspace(0, n - 1, min(15, n)).astype(int))
    rows = []
    for j in range(n):
        if not seen[j]:
            rows.append(None)
            continue
        x, y = np.round(uv[j]).astype(int)
        h, w = images[j].shape
        if x < 22 or x + 22 >= w or y < 22 or y + 22 >= h:
            rows.append(None)
            continue
        region = np.s_[y - 22 : y + 23, x - 22 : x + 23]
        # Distant-in-image samples avoid including another view of the shuttle in the background.
        candidates = background_ids[seen[background_ids]]
        if len(candidates) < 3:
            candidates = np.flatnonzero(seen)
        dist = np.linalg.norm(uv[candidates] - uv[j], axis=1)
        far = candidates[np.argsort(dist)[-max(3, len(dist) // 2) :]]
        bg = np.median(np.stack([images[k][region] for k in far]), axis=0)
        rows.append(blob_features(images[j][region], bg))
    return rows


def extract(folder, clock, seen, uv):
    return from_images(read_images(folder, clock), seen, uv)
