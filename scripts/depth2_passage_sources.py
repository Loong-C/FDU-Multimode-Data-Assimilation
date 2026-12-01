"""Fetch the ordered NYCU Professional/match3 source clips and reproduce the left-only inputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from scripts.fetch_tracknetv3 import ArchiveWindow, get_range, fetch_members

ROOT = Path(__file__).resolve().parents[1]
GROUP = "Professional/match3"
RAW = ROOT / "data/raw/tracknetv3" / GROUP
WORK = ROOT / "data/work/depth2/passage-source"
MANIFEST = ROOT / "configs/depth2/broadcast-passage-sources.json"
ORDER = ["1_01_00", "1_08_10", "1_12_17", "2_04_07", "2_10_12", "2_18_15", "3_11_10"]


def paths(key):
    return [RAW / "video" / f"{key}.mp4", RAW / "csv" / f"{key}_ball.csv"]


def fetch(keys):
    if MANIFEST.exists():
        catalog = json.loads(MANIFEST.read_text(encoding="utf8"))
        rows = {r["key"]: r for r in catalog["clips"] + catalog["excluded"]}
        if set(keys) <= rows.keys():
            files = {}
            for key in keys:
                for path, field in zip(paths(key), ("video_sha256", "ball_csv_sha256")):
                    files[f"TrackNetV2/{GROUP}/{path.parent.name}/{path.name}"] = (
                        path,
                        rows[key][field],
                    )
            return fetch_members(files)
    # First discovery run. ZIP decoding checks member CRC. Confirmed SHA-256 is recorded in manifest.
    window = ArchiveWindow(*get_range("-131072"))
    with ZipFile(window) as z:
        entries = sorted(z.infolist(), key=lambda info: info.header_offset)
        ends = {a.filename: b.header_offset for a, b in zip(entries, entries[1:])}
        ends[entries[-1].filename] = z.start_dir
        for key in keys:
            for path in paths(key):
                name = f"TrackNetV2/{GROUP}/{path.parent.name}/{path.name}"
                info = z.getinfo(name)
                window.load(*get_range(f"{info.header_offset}-{ends[name]-1}"))
                blob = z.read(info)
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and path.read_bytes() != blob:
                    raise ValueError(
                        f"Existing local file differs from the official ZIP member {name}"
                    )
                if not path.exists():
                    path.write_bytes(blob)
                print(name, len(blob), hashlib.sha256(blob).hexdigest(), flush=True)


def sheets(key, stride):
    """Review the raw broadcast and the publisher annotations before fitting any 3D track."""
    movie, csv_path = paths(key)
    cap = cv2.VideoCapture(str(movie))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(key, n, fps)
    xy = np.full((n, 2), np.nan)
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            idx = int(r["Frame"])
            if idx < n and float(r["Visibility"]):
                xy[idx] = [float(r["X"]), float(r["Y"])]
    WORK.mkdir(parents=True, exist_ok=True)
    w, h = 336, 189
    panels = []
    for i in range(n):
        ok, img = cap.read()
        if not ok:
            raise ValueError(f"Decode stopped before {i}")
        if i % stride:
            continue
        for j in range(max(0, i - 10), i + 1):
            if np.isfinite(xy[j]).all():
                cv2.circle(img, np.round(xy[j]).astype(int), 8 if j == i else 3, (255, 0, 255), 2)
        panel = cv2.resize(img, (w, h))
        cv2.putText(panel, str(i), (4, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        panels.append(panel)
    cap.release()
    for offset in range(0, len(panels), 24):
        block = panels[offset : offset + 24]
        block = block + [np.zeros_like(block[0])] * ((-len(block)) % 4)
        img = np.vstack([np.hstack(block[j : j + 4]) for j in range(0, len(block), 4)])
        cv2.imwrite(str(WORK / f"{key}-stride{stride}-{offset*stride:04}.jpg"), img)
    np.save(WORK / f"{key}-human-uv.npy", xy)


def verify(keys):
    """Recheck the annotation window, video clock and observation provenance before fitting."""
    catalog = json.loads(MANIFEST.read_text(encoding="utf8"))
    for key in keys:
        r = next(v for v in catalog["clips"] if v["key"] == key)
        movie, centers = paths(key)
        cache = ROOT / r["track_cache"]
        detector = json.loads((cache / "shuttle.json").read_text(encoding="utf8"))
        for path, field in (
            (movie, "video_sha256"),
            (centers, "ball_csv_sha256"),
            (cache / "shuttle.csv", "track_csv_sha256"),
        ):
            if hashlib.sha256(path.read_bytes()).hexdigest() != r[field]:
                raise ValueError(f"Source hash mismatch: {path}")
        assert detector["cache_key"]["video_sha256"] == r["video_sha256"]
        assert detector["output_sha256"]["shuttle.csv"] == r["track_csv_sha256"]
        assert detector["source"] == "automatic_raw_TrackNetV3"
        assert detector["frames"] == r["decoded_frames"]
        frames = []
        for e in [*r["contacts"], r["terminal"]]:
            lo, hi = e["range_inclusive"]
            assert 0 <= lo <= e["frame"] <= hi < r["decoded_frames"]
            assert not frames or lo > frames[-1]
            frames.append(hi)
        assert r["normal_return_indices"] == list(range(len(r["contacts"]) - 1))
        print(r["id"], r["decoded_frames"], len(r["contacts"]), r["terminal"]["kind"], "verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["fetch", "detect", "sheets", "verify"])
    p.add_argument("keys", nargs="+", choices=ORDER)
    p.add_argument("--stride", type=int, default=10)
    args = p.parse_args()
    if args.phase == "fetch":
        fetch(args.keys)
    elif args.phase == "detect":
        from badminton.video_shuttle import detect_shuttle

        for key in args.keys:
            detect_shuttle(paths(key)[0], WORK / f"professional_match3_{key}")
    elif args.phase == "verify":
        verify(args.keys)
    else:
        for key in args.keys:
            sheets(key, args.stride)
