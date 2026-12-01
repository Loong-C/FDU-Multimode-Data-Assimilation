"""Verify source partitions and scan distinct clips for overlapping decoded left frames."""

from hashlib import sha256
from itertools import combinations
from pathlib import Path
import csv

import cv2
import numpy as np

from scripts.depth2_nycu_develop import OUT, ROOT, read_json, write_json


RAW = ROOT / "data/raw/nycu-depth2/trajectories_dataset"
INDEX = OUT / "external-index.json"


def grouped_ids():
    dev = read_json(ROOT / "configs/depth2/nycu-external-development.json")["blocks"]
    test = read_json(ROOT / "configs/depth2/nycu-external.json")["blocks"]
    return {
        f"{key:03}": (group, role)
        for group, (learn, audit) in enumerate(zip(dev, test))
        for role, ids in (("dev", learn[:9]), ("interval", learn[9:]), ("test", audit))
        for key in ids
    }


def fingerprint(path):
    cap = cv2.VideoCapture(str(path / "CameraReaderL.avi"))
    images = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            tiny = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (48, 32), interpolation=cv2.INTER_AREA)
            images.append(tiny)
    finally:
        cap.release()
    with (path / "CameraReaderL_ball.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(images):
        raise ValueError(f"Native frame count mismatch {path.name}")
    uv = np.array(
        [[float(r["X"]), float(r["Y"])] if int(r["Visibility"]) else [np.nan, np.nan] for r in rows]
    )
    images = np.stack(images)
    return uv, images, {sha256(i.tobytes()).digest() for i in images}


def scan():
    mapping = grouped_ids()
    if len(mapping) != 72:
        raise ValueError("Expected 27 dev, 27 calibration and 18 reserved flights")
    features = {}
    cfg = {}
    for key in mapping:
        path = RAW / key
        cfg[key] = sha256((path / "CameraReaderL.cfg").read_bytes()).hexdigest()
        features[key] = fingerprint(path)
    overlap = []
    for a, b in combinations(mapping, 2):
        if cfg[a] != cfg[b]:
            continue
        u, ia, ha = features[a]
        v, ib, hb = features[b]
        exact = len(ha & hb)
        distance = np.linalg.norm(u[:, None] - v[None], axis=2)
        near = np.zeros(distance.shape, bool)
        for i, j in zip(*np.nonzero(distance <= 2.0)):
            near[i, j] = np.sqrt(np.mean(np.square(ia[i].astype(float) - ib[j]))) < 1.0
        run3 = bool(np.any(near[:-2, :-2] & near[1:-1, 1:-1] & near[2:, 2:]))
        if exact or run3:
            overlap.append(dict(a=a, b=b, identical_thumbnails=exact, three_frame_run=run3))
    by_group = [sorted({cfg[k] for k, (g, _) in mapping.items() if g == i}) for i in range(3)]
    if len({v for row in by_group for v in row}) != 3 or any(len(v) != 1 for v in by_group):
        raise ValueError("Acquisition partitions disagree with camera calibration fingerprints")
    ignored = set()
    rank = {"test": 0, "interval": 1, "dev": 2}
    for row in overlap:
        a, b = row["a"], row["b"]
        victim = max((a, b), key=lambda k: (rank[mapping[k][1]], k))
        ignored.add(victim)
    write_json(
        INDEX,
        dict(
            groups=by_group,
            excluded=sorted(ignored),
            overlap=overlap,
            trials={
                k: dict(group=g, role=r, frames=len(features[k][0]), left_cfg_sha=cfg[k])
                for k, (g, r) in mapping.items()
            },
        ),
    )
    print("72 clips, three distinct left calibration signatures; duplicate candidates:", overlap)


if __name__ == "__main__":
    scan()
