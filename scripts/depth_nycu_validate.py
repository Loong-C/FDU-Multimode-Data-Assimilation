"""Repeat left fitting in an isolated input tree, check interval calibration and replay."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from scripts.depth_nycu_fit import (OUT, RAW, digest, left_fits, protocols, read_json,
                                   train_priors, write_json)
from scripts.depth_nycu_score import calibrate_intervals, load_fits
from badminton.replay_nycu import nycu_samples


def copy_views(raw, destination, ids, views):
    for trial in ids:
        folder = destination / trial
        folder.mkdir(parents=True, exist_ok=True)
        for side in views:
            for suffix in (".cfg", ".avi", "_ball.csv"):
                filename = f"CameraReader{side}{suffix}"
                shutil.copyfile(raw / trial / filename, folder / filename)


def validate(raw, out):
    study, base = protocols()
    sealed = load_fits(out, study, base)
    with TemporaryDirectory(prefix="nycu-depth-validation-") as tmp:
        isolated = Path(tmp)
        copy_views(raw, isolated, study["drag_training"] + study["state_training"], "LR")
        copy_views(raw, isolated, study["interval_calibration"] + study["test"], "L")
        training = train_priors(isolated, study, base)
        assert digest(training) == sealed["training_sha"]
        assert digest(left_fits(isolated, study, base, training)) == sealed["fits_sha"]
        copy_views(raw, isolated, study["interval_calibration"], "R")
        calibrate_intervals(isolated, isolated, study, base, sealed)
        assert read_json(isolated / "intervals.json") == read_json(out / "intervals.json")

    scores = read_json(out / "scores.json")
    refs = read_json(out / "replay-references.json")
    verified = {}
    # Shared source adapter verifies the upstream left-label and camera hashes.
    for sample, path in nycu_samples(raw=raw.parents[1], include_depth=True):
        trial = sample["id"].split("-")[-1]
        if trial not in refs:
            continue
        assert sha256(path.read_bytes()).hexdigest() == sample["videoSha256"]
        times = sample["times"]
        np.testing.assert_array_equal(times, np.arange(len(times)) / 120)
        variants = {v["id"]: v for v in sample["variants"]}
        gt = np.full((len(times), 3), np.nan)
        for s in variants["stereo-reference"]["segments"]:
            for t, *p in s["points"]:
                gt[times.index(t)] = p
        checks = {}
        for window in study["fit_windows"]:
            for model in ("calibrated_fixed", "lab_state_shrinkage"):
                name = f"depth-{window}-{model}"
                pts = [p for s in variants[name]["segments"] for p in s["points"]]
                q = np.asarray(pts)
                ids = np.array([times.index(t) for t in q[:, 0]])
                r = scores["trials"][trial]["scores"][f"{window}/{window}/{model}"]["metrics"]
                d = q[:, 1:] - gt[ids]
                assert np.isfinite(d).all(axis=1).sum() == r["xyz_m"]["common"]
                sse = r["xyz_m"]["common_sse"]
                np.testing.assert_allclose(np.nansum(d**2), sse, atol=1e-7)
                np.testing.assert_allclose(r["ray_m"]["common_sse"] + r["transverse_m"]["common_sse"], sse)
                checks[name] = len(pts)
        verified[trial] = checks
    assert set(verified) == set(refs)
    write_json(out / "validation.json", dict(left_only_fit_recomputed_sha=sealed["fits_sha"],
        interval_calibration_reproduced_without_test_right=True, replay=verified))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW / "vicon_dataset")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    validate(args.raw, args.out)
