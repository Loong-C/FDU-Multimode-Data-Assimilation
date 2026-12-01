"""Load BFMD full-match TrackNet observations and manually labelled contacts.

python -m scripts.hit_training_data --fetch --split train
python -m scripts.hit_training_data --split test

The pinned manifest stores official Drive IDs, hashes and a fixed whole-match
split. Raw BFMD files stay local under the author's research-only terms.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.download_sample import fetch


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/bfmd"
MANIFEST = ROOT / "configs/hit-events/bfmd.json"
SPLITS = ("train", "validation", "test", "legacy")
FPS = 30.0
IMAGE_SIZE = (1280, 720)


def _entries(split):
    if split not in SPLITS:
        raise ValueError(f"Expected one of {SPLITS}, got {split!r}")
    catalog = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if len({entry["match_name"] for entry in catalog.values()}) != len(catalog):
        raise ValueError("A BFMD source match has multiple manifest entries.")
    return [(key, value) for key, value in catalog.items() if value["split"] == split]


def _read(raw_root, tag, kind, record):
    path = raw_root / tag / (kind + ".json")
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run python -m scripts.hit_training_data "
                                f"--split {record['split']} --fetch")
    content = path.read_bytes()
    if sha256(content).hexdigest() != record["files"][kind]["sha256"]:
        raise ValueError(f"{path} differs from the pinned BFMD release.")
    data = json.loads(content)
    if isinstance(data, list):
        [data] = data
    if Path(data["data"]["video"]).stem != record["match_name"]:
        raise ValueError(f"Unexpected source video in {path}")
    return data


def _labels(source):
    windows = set()
    hits = set()
    for ann in source["annotations"]:
        for row in ann["result"]:
            if row.get("origin") != "manual":
                continue
            labels = row["value"]["timelinelabels"]
            for interval in row["value"]["ranges"]:
                start, end = interval["start"], interval["end"]
                if "Rally" in labels:
                    windows.add((start, end))
                if "hit" in labels:
                    if start != end:
                        raise ValueError("Expected single-frame manual hit")
                    hits.add(start)
    windows = sorted(windows)
    if not windows or any(lo < 0 or hi <= lo for lo, hi in windows):
        raise ValueError("Invalid manual BFMD Rally interval")
    if any(hi > next_lo for (_, hi), (next_lo, _) in zip(windows, windows[1:])):
        raise ValueError("Overlapping manual BFMD Rally intervals")
    return windows, np.array(sorted(hits), dtype=int)


def _track(source):
    # The release has already subtracted 1 from Label Studio track frame IDs.
    if not source["_frame_indexing"].startswith("0-based decode order"):
        raise ValueError("Unknown BFMD shuttle indexing convention")
    [prediction] = source["predictions"]
    [track] = prediction["result"]
    rows = track["value"]["sequence"]
    frames = np.array([row["frame"] for row in rows], dtype=int)
    if not len(frames) or frames.min() < 0 or len(np.unique(frames)) != len(frames):
        raise ValueError("Empty, negative or duplicate BFMD shuttle frame index")
    centers = np.array([(row["x"] + row["width"] / 2, row["y"] + row["height"] / 2)
                        for row in rows], dtype=float) * np.array(IMAGE_SIZE) / 100
    enabled = np.array([row["enabled"] for row in rows], dtype=bool)
    valid = enabled & np.isfinite(centers).all(axis=1)
    valid &= (centers >= 0).all(axis=1) & (centers < IMAGE_SIZE).all(axis=1)
    return frames, valid, centers


def iter_matches(split, raw_root=None):
    """Yield dense, uninterrupted full-source clocks and a separate reference list.

    xy_px is populated directly from the whole-match release before segmentation.
    Frame 0 is always video frame 0. The array ends at the last covered source
    timestamp, since the BFMD JSON pair does not state the full video duration.
    """
    root = RAW if raw_root is None else Path(raw_root)
    for tag, entry in _entries(split):
        windows, hits = _labels(_read(root, tag, "shot_type", entry))
        frames, valid, centers = _track(_read(root, tag, "shuttle", entry))
        length = max(windows[-1][1], int(frames.max()) + 1)
        xy = np.full((length, 2), np.nan)
        xy[frames[valid]] = centers[valid]
        rallies = []
        for number, (lo, hi) in enumerate(windows):
            source_hits = hits[(lo <= hits) & (hits < hi)]
            rallies.append(dict(id=f"{tag}/{number:03d}", source_start_frame=lo,
                                source_end_frame_exclusive=hi, source_hit_frames=source_hits))
        if sum(len(r["source_hit_frames"]) for r in rallies) != len(hits):
            raise ValueError(f"{tag}: a manual hit fell outside all Rally windows")
        yield dict(match=tag, match_name=entry["match_name"], split=split,
                   fps=FPS, image_size=IMAGE_SIZE, source_start_frame=0,
                   source_end_frame_exclusive=length,
                   source_track_first_frame=int(frames.min()), source_track_last_frame=int(frames.max()),
                   xy_px=xy, rallies=rallies)


def iter_rallies(split, raw_root=None):
    """Yield complete human Rally windows on clip-relative and full-source clocks."""
    for match in iter_matches(split, raw_root):
        for rally in match["rallies"]:
            lo, hi = rally["source_start_frame"], rally["source_end_frame_exclusive"]
            yield dict(**rally, match=match["match"], split=split, fps=FPS, image_size=IMAGE_SIZE,
                       times_s=np.arange(hi - lo) / FPS, xy_px=match["xy_px"][lo:hi],
                       hits_s=(rally["source_hit_frames"] - lo) / FPS)


def fetch_split(split, raw_root):
    for tag, entry in _entries(split):
        for kind, item in entry["files"].items():
            url = f"https://drive.usercontent.google.com/download?id={item['id']}&export=download&confirm=t"
            fetch(raw_root / tag / (kind + ".json"), url, item["sha256"])


def describe(match):
    visible = np.isfinite(match["xy_px"]).all(axis=1)
    in_rally = np.zeros(len(visible), dtype=bool)
    for row in match["rallies"]:
        in_rally[row["source_start_frame"]:row["source_end_frame_exclusive"]] = True
    hits = np.concatenate([row["source_hit_frames"] for row in match["rallies"]])
    return dict(match=match["match"], split=match["split"], rallies=len(match["rallies"]),
                hits=len(hits), rally_frames=int(in_rally.sum()),
                visible_rally_frames=int((visible & in_rally).sum()),
                visible_hit_frames=int(visible[hits].sum()),
                visible_outside_rallies=int((visible & ~in_rally).sum()),
                covered_source_frames=len(visible))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--raw-root", type=Path, default=RAW)
    parser.add_argument("--fetch", action="store_true", help="download and verify the selected split")
    args = parser.parse_args()
    if args.fetch:
        fetch_split(args.split, args.raw_root)
    print(json.dumps([describe(m) for m in iter_matches(args.split, args.raw_root)], indent=2))
