"""Build the static Stage 9A Site from the same frozen records as the local app.

Run from the repository root: python -m scripts.build_replay_site.
The two NYCU trials use the original left-camera CFG/CSV. Fetch these using
scripts/fetch_nycu6.py and scripts/stage65_nycu_fetch.py for the full catalogue.
"""
import argparse
from itertools import chain
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from badminton.court import DOUBLES_HALF_WIDTH, HALF_LENGTH, LINE_WIDTH, NET_DEPTH, court_wireframe
from badminton.replay_data import ROOT, broadcast_samples
from badminton.replay_nycu import nycu_samples


WEB = ROOT / "badminton/replay_web"
DEFAULT_DIST = ROOT / "sites/shuttle-replay-lab/dist"
BFMD = "https://ning-d.github.io/BFMD-Dataset"
BFMD_CLIPS = {"kapal", "victor", "yonex", "petronas"}


def encode(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def build(output, *, with_prepared_hashes=False):
    samples = list(chain(broadcast_samples(include_depth2=True), nycu_samples(include_depth=True)))
    # Default to an original, publisher-hosted video with supported 3D frames.
    samples.sort(key=lambda item: item[0]["id"] != "kapal")
    court = dict(lines={name: points.tolist() for name, points in court_wireframe().items()},
                 line_width=LINE_WIDTH, half_length=HALF_LENGTH,
                 doubles_half_width=DOUBLES_HALF_WIDTH, net_depth=NET_DEPTH)
    files = {Path("data/court.json"): encode(court)}
    catalog = []
    with TemporaryDirectory(prefix="replay-site-") as scratch:
        if with_prepared_hashes:
            from badminton.replay_media import MediaCache, check_clock
            cache = MediaCache(Path(scratch))

        for sample, source in samples:
            sample_id = sample["id"]
            if sample_id in BFMD_CLIPS:
                sample["video"] = f"{BFMD}/videos/demo_{sample_id}.mp4"
                sample["mediaSource"] = "BFMD 官方示例 · BWF TV 比赛画面"
                sample["videoSourceUrl"] = f"{BFMD}/#samples"
            else:
                sample["video"] = None
                sample["mediaSource"] = "NYCU 左机位录像" if sample["space"] == "lab" else "TrackNetV2 比赛原片"
            sample["sourceName"] = source.name
            if with_prepared_hashes and source.is_file():
                # Generate a fresh derivative from the pinned original. An
                # arbitrary movie placed in a local cache must not become trusted.
                media = cache.prepare(source, sample["videoSha256"])
                check_clock(sample["times"], media["times"])
                sample["preparedVideoSha256"] = media["preparedVideoSha256"]
            item = {k: sample[k] for k in ("id", "match", "label", "description", "space")}
            catalog.append(dict(item, mediaAvailable=bool(sample["video"])))
            files[Path("data/replay") / f"{sample_id}.json"] = encode(sample)

    files[Path("data/catalog.json")] = encode(dict(samples=catalog))
    for asset in WEB.iterdir():
        if asset.is_file() and asset.suffix in (".js", ".css", ".html"):
            files[Path(asset.name)] = asset.read_bytes()
    html = files[Path("index.html")]
    if html.count(b"<html ") != 1:
        raise ValueError("Cannot mark the HTML root for hosted playback")
    files[Path("index.html")] = html.replace(b"<html ", b'<html data-site="true" ', 1)

    # Only these files belong in a Sites artifact. Refuse unrelated leftovers
    # in a reused dist (for example local uploads) instead of publishing them.
    unexpected = [p.relative_to(output) for p in output.rglob("*")
                  if p.is_symlink() or (p.is_file() and p.relative_to(output) not in files)]
    if unexpected:
        raise ValueError(f"Unexpected files in {output}: {unexpected}. Build into a fresh output directory.")
    for name, content in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return len(samples), sum(len(s["variants"]) for s, _ in samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DIST, help="Static output directory")
    parser.add_argument("--with-prepared-hashes", action="store_true",
                        help="Encode verified local demo movies and include only the MP4 hashes for pairing")
    args = parser.parse_args()
    count, variants = build(args.output.resolve(), with_prepared_hashes=args.with_prepared_hashes)
    print(f"{args.output}: {count} samples / {variants} reconstructions")


if __name__ == "__main__":
    main()
