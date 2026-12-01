"""Pin, check for duplication, and cache independently selected stereo trials without fitting."""

import argparse
import binascii
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_nycu6 import get_range
from fetch_tracknetv3 import ArchiveWindow
from stage65_nycu_fetch import TAIL_SHA, ARCHIVE_SIZE
from scripts.depth_nycu_fit import ROOT, read_json, write_json


CONFIG = ROOT / "configs/depth2/nycu-external.json"
FILES = [f"CameraReader{s}{ext}" for s in "LR" for ext in (".avi", ".cfg", "_ball.csv")]


def fetch(cache, archive_path=None, *, development=False):
    cfg = read_json(ROOT / "configs/depth2/nycu-external-development.json" if development else CONFIG)
    test_ids = {n for group in read_json(CONFIG)["blocks"] for n in group}
    if development and test_ids & {n for group in cfg["blocks"] for n in group}:
        raise ValueError("Development overlaps the reserved external trials")
    if archive_path:
        with archive_path.open("rb") as stream:
            stream.seek(-524288, 2)
            start, tail = stream.tell(), stream.read()
    else:
        tail, start = get_range("-524288")
    if sha256(tail).hexdigest() != TAIL_SHA or start + len(tail) != ARCHIVE_SIZE:
        raise ValueError("Official release differs from the pinned archive")
    with zipfile.ZipFile(archive_path or ArchiveWindow(tail, start)) as z:
        entries = {i.filename: i for i in z.infolist()}
        ordered = sorted(entries.values(), key=lambda i: i.header_offset)
        ends = {
            i.filename: end
            for i, end in zip(
                ordered, [i.header_offset for i in ordered[1:]] + [z.start_dir]
            )
        }

    def fingerprint(name):
        info = entries[name]
        return info.file_size, info.CRC

    recorded = {
        fingerprint(name)
        for name in entries
        if name.startswith("vicon_dataset/") and name.endswith((".avi", "_ball.csv"))
    }

    def acquire(i):
        key = f"{i:03d}"
        prefix = cfg["namespace"] + "/" + key + "/"
        names = [prefix + n for n in FILES]
        if any(fingerprint(n) in recorded for n in names if not n.endswith(".cfg")):
            return key, dict(
                status="excluded", reason="identical Vicon video or label CRC and size"
            )
        first = min(entries[n].header_offset for n in names)
        last = max(ends[n] for n in names)
        hashes = {}
        missing = []
        for n in names:
            dest = cache / n
            if dest.is_file() and dest.stat().st_size == entries[n].file_size:
                data = dest.read_bytes()
                if binascii.crc32(data) == entries[n].CRC:
                    hashes[n.rsplit("/", 1)[-1]] = sha256(data).hexdigest()
                    continue
            missing.append(n)
        if missing:
            view = None if archive_path else ArchiveWindow(tail, start)
            with zipfile.ZipFile(archive_path or view) as z:
                if view:
                    view.load(*get_range(f"{first}-{last-1}"))
                for n in missing:
                    data = z.read(n)
                    dest = cache / n
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
                    hashes[n.rsplit("/", 1)[-1]] = sha256(data).hexdigest()
        return key, dict(status="cached", sha256=hashes)

    trials = [n for block in cfg["blocks"] for n in block]
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = dict(pool.map(acquire, trials))
    manifest = "external-development-manifest.json" if development else "external-manifest.json"
    dest = ROOT / "results/depth2/nycu" / manifest
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        dest,
        dict(
            pinned_tail_sha=TAIL_SHA,
            archive_size=ARCHIVE_SIZE,
            official_main_trials=sum(
                1
                for n in entries
                if n.startswith("trajectories_dataset/")
                and n.endswith("CameraReaderL.avi")
            ),
            selected=rows,
        ),
    )
    print({key: r["status"] for key, r in rows.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=ROOT / "data/raw/nycu-depth2")
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--development", action="store_true")
    args = cli.parse_args()
    fetch(args.cache, args.archive, development=args.development)
