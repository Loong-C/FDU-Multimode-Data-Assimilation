"""Fetch the authors' complete 33-flight Vicon comparison subset (synchronized camera files only)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import zipfile

from fetch_nycu6 import ROOT, get_range
from fetch_tracknetv3 import ArchiveWindow


RAW = ROOT / "data/raw/nycu-stage65"
TAIL_SHA = "ab1d4fdc7d09d0c5b7b9233672ca413a5a85550b639bf8db70c1a79ce3bc31d7"
ARCHIVE_SIZE = 644973627
VICON_END = 57060326


def extract(out, archive_path=None):
    if archive_path is None:
        tail, start = get_range("-524288")
    else:
        with archive_path.open("rb") as f:
            f.seek(-524288, 2)
            start, tail = f.tell(), f.read()
    if start + len(tail) != ARCHIVE_SIZE or sha256(tail).hexdigest() != TAIL_SHA:
        raise ValueError("Archive directory differs from the pinned upstream release")
    window = ArchiveWindow(tail, start)
    with zipfile.ZipFile(archive_path or window) as archive:
        if archive_path is None:
            block = 4 * 1024**2
            ranges = [f"{i}-{min(i+block, VICON_END)-1}" for i in range(0, VICON_END, block)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                chunks = [entry[0] for entry in pool.map(get_range, ranges)]
            window.load(b"".join(chunks), 0)
        for i in range(1, 34):
            for side in ("L", "R"):
                for suffix in (".avi", ".cfg", "_ball.csv"):
                    name = f"vicon_dataset/{i:03d}/CameraReader{side}{suffix}"
                    data = archive.read(name)  # verifies each file against its pinned directory CRC
                    dest = out / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="local copy of the official zip")
    parser.add_argument("--out", type=Path, default=RAW)
    args = parser.parse_args()
    extract(args.out, args.archive)
