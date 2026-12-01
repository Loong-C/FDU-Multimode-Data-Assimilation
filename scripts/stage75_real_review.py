"""Evaluation-only review sheets from native TrackNetV2 labels and the source MP4."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from matplotlib import pyplot as plt

from badminton.reconstruct import ROOT


def native_track(movie, n):
    pixels = np.full((n, 2), np.nan)
    with (movie.parent.parent / "csv" / (movie.stem + "_ball.csv")).open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if int(row["Visibility"]) and float(row["X"]) > 0 and float(row["Y"]) > 0:
                pixels[int(row["Frame"])] = (float(row["X"]), float(row["Y"]))
    return pixels


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("movie", type=Path)
    cli.add_argument("--frames", type=int, nargs="+")
    args = cli.parse_args()
    cap = cv2.VideoCapture(str(args.movie))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    xy = native_track(args.movie, n)
    dest = ROOT / "data/work/stage75/review"
    dest.mkdir(parents=True, exist_ok=True)
    if args.frames:
        tiles = []
        for i in args.frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            if not ok:
                raise ValueError(f"Frame {i} unavailable")
            frame = cv2.resize(img[80:690, 280:1060], (360, 280))
            if np.isfinite(xy[i]).all():
                center = np.rint((xy[i] - [280,80]) * [360/780,280/610]).astype(int)
                cv2.circle(frame, center, 7, (170,255,255), 1)
            cv2.putText(frame, str(i), (8,24), cv2.FONT_HERSHEY_SIMPLEX, .7, (200,255,255), 2)
            tiles.append(frame)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[j:j+4]) for j in range(0,len(tiles),4)])
        cv2.imwrite(str(dest / f"{args.movie.stem}-frames.jpg"), sheet)
    else:
        fig, axes = plt.subplots(3,1, figsize=(15,8))
        for ax, indices in zip(axes, np.array_split(np.arange(n),3)):
            for col, color, label in ((0,"C0","x"),(1,"C1","y")):
                ax.plot(indices, xy[indices,col], ".-", ms=2, c=color, label=label)
            ax.set_xticks(np.arange(indices[0]//10*10,indices[-1]+1,10))
            ax.grid(alpha=.35)
            ax.legend()
        fig.tight_layout()
        fig.savefig(dest / f"{args.movie.stem}-native.png", dpi=110)
        plt.close(fig)
    cap.release()


if __name__ == "__main__":
    main()
