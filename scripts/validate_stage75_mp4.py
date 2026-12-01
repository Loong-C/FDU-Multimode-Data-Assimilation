"""Rerun the public raw MP4 entry point with an empty cache and compare its sealed trajectory."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from badminton.reconstruct import ROOT, write_json


def repeat(work):
    from badminton.joint_video import reconstruct_video
    from badminton.video_players import WEIGHTS
    from scripts.stage7_fetch_tracknet import DEFAULT_DIR
    domains = [ROOT/"data", ROOT/"results", ROOT/"configs", ROOT/"artifacts"]
    source = work/"input.mp4"
    def guard(event, args):
        if event != "open" or not isinstance(args[0], (str,bytes)):
            return
        if isinstance(args[0],bytes):
            from os import fsdecode
            path = Path(fsdecode(args[0])).resolve()
        else:
            path = Path(args[0]).resolve()
        if (any(path.is_relative_to(d) for d in domains) and not path.is_relative_to(work)
                and not path.is_relative_to(DEFAULT_DIR) and path != WEIGHTS):
            raise PermissionError(f"Unexpected file in raw-only repeat: {path}")
    original = cv2.VideoCapture
    def video_capture(path, *args, **kwargs):
        if Path(path).resolve() != source:
            raise ValueError("Video decoder requested an unexpected file")
        return original(path,*args,**kwargs)
    sys.addaudithook(guard)
    cv2.VideoCapture = video_capture
    reconstruct_video(source,work/"run",holdout=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--worker",type=Path)
    args = parser.parse_args()
    if args.worker:
        repeat(args.worker)
        return
    directory = ROOT/"data/work/stage75"
    directory.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=directory) as name:
        work = Path(name).resolve()
        shutil.copyfile(ROOT/"data/raw/bfmd/demo_victor.mp4",work/"input.mp4")
        subprocess.run([sys.executable,"-m","scripts.validate_stage75_mp4","--worker",str(work)],check=True)
        record = json.loads((work/"run/rally.json").read_text())
    files = ROOT/"results/stage75/real"
    reference = json.loads((files/"predictions/victor-holdout-audio.json").read_text())
    observed = json.loads((files/"observations/victor-holdout.json").read_text())
    fit = record["fit"]
    assert record["observations"]["candidates"] == observed["candidates_av"]
    for key in ("selected_indices","segment_status","terminal_kind","frame_status"):
        assert fit[key] == reference[key]
    for key in ("position_m","contact_times_s"):
        np.testing.assert_allclose(np.array(fit[key],float),np.array(reference[key],float),
                                   equal_nan=True,atol=1e-5,rtol=1e-7)
    write_json(ROOT/"results/stage75/mp4-validation.json",
               dict(passed=True,clip="victor",mode="holdout with full audio",frames=len(fit["times_s"]),
                    candidates=len(observed["candidates_av"]),selected=fit["selected_indices"],
                    terminal_kind=fit["terminal_kind"],source_sha256=observed["input_sha256"],
                    isolation="Fresh directory, renamed MP4, generic pretrained models. Python opens of other "
                              "research data/configs/results and OpenCV reads of other video paths guarded. "
                              "Native library/system reads beyond these guards are not traced."))


if __name__=="__main__":
    main()
