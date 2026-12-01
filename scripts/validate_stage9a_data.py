"""Verify Stage 9A broadcast and laboratory adapters against frozen frames and source clocks.

Run python -m scripts.validate_stage9a_data [--video] from the repository root.
"""
import argparse
from bisect import bisect_right
from contextlib import redirect_stderr
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from badminton.replay_data import ROOT, broadcast_samples
from badminton.replay_nycu import nycu_samples


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_video(movie, times, digest):
    import cv2
    assert sha256(movie.read_bytes()).hexdigest() == digest, movie.name
    capture = cv2.VideoCapture(str(movie))
    pts = []
    try:
        while capture.grab():
            pts.append(capture.get(cv2.CAP_PROP_POS_MSEC)/1000)
    finally:
        capture.release()
    np.testing.assert_allclose(times, pts, rtol=0, atol=.00051)


def verify_nycu(decode):
    samples = dict((s["id"], (s, movie)) for s, movie in nycu_samples())
    if decode:
        assert set(samples) == {"nycu-002", "nycu-004"}, "install both NYCU datasets for --video"
    for key, (sample, movie) in samples.items():
        variants = {v["id"]: v for v in sample["variants"]}
        times = sample["times"]
        assert sample["space"] == "lab" and len(times) == (88 if key == "nycu-002" else 76)
        np.testing.assert_allclose(times, np.arange(len(times))/120, rtol=0, atol=1e-12)
        assert all(m["kind"] == "apex" for v in variants.values() for m in v["markers"])
        if key == "nycu-002":
            mono = np.array(variants["stage6"]["segments"][0]["points"])
            stereo = np.array(variants["stereo-reference"]["segments"][0]["points"])
            np.testing.assert_array_equal(mono[:, 0], stereo[:, 0])
            rmse = np.sqrt(np.square((mono - stereo)[:, 1:]).sum(axis=1).mean())
            stored = read(ROOT/"results/stage6/nycu-stereo.json")
            fit = next(v for v in stored["trials"] if v["trial"] == "002")
            np.testing.assert_allclose(rmse, fit["a_fit_to_stereo_rmse_m"], rtol=0, atol=1e-10)
        else:
            assert set(variants) == {"stage65", "stage7a", "stage75"}
            fit = read(ROOT/"results/stage75/stereo.json")["left_fits"]["004"]["visual"]
            points = np.array(variants["stage75"]["segments"][0]["points"])
            np.testing.assert_array_equal(points[:, 0], times)
            np.testing.assert_array_equal(points[:, 1:], fit["position_m"])
            assert all(e["kind"] not in ("hit", "added", "terminal") for e in variants["stage75"]["events"])
        if decode:
            from badminton.replay_media import MediaCache
            verify_video(movie, times, sample["videoSha256"])
            # The held-out view shares the original frame clock exactly.
            right = movie.with_name("CameraReaderR.avi")
            with TemporaryDirectory() as temp:
                try:
                    MediaCache(temp).prepare(right, sample["videoSha256"])
                except ValueError as error:
                    assert "SHA-256" in str(error)
                else:
                    raise AssertionError(f"{key}: accepted the held-out movie as the fit view")
    if len(samples) == 2:
        # Exercise corrupt per-trial metadata without touching original experiments.
        with TemporaryDirectory() as temp:
            for sample, movie in samples.values():
                dest = Path(temp)/movie.parent.relative_to(ROOT/"data/raw")
                dest.mkdir(parents=True)
                for name in ("CameraReaderL.cfg", "CameraReaderL_ball.csv"):
                    shutil.copyfile(movie.parent/name, dest/name)
            for name in ("CameraReaderL.cfg", "CameraReaderL_ball.csv"):
                corrupt = Path(temp)/"nycu-stereo6/vicon_dataset/002"/name
                original = corrupt.read_bytes()
                corrupt.write_bytes(b"wrong metadata")
                log = StringIO()
                with redirect_stderr(log):
                    assert [s["id"] for s, _ in nycu_samples(temp)] == ["nycu-004"]
                assert name in log.getvalue() and "SHA-256" in log.getvalue()
                corrupt.write_bytes(original)
    print(f"{len(samples)}/2 local NYCU trials available and checked")


def source_frames(sample, variant):
    key, tag = variant["id"], sample["id"]
    if key in ("assisted7a", "independent65"):
        folder = ROOT/"results/stage7a/real"
        name = "joint_terminal" if key == "assisted7a" else "independent_65"
        with (folder/(tag+".csv")).open(encoding="utf-8-sig", newline="") as handle:
            rows = [r for r in csv.DictReader(handle) if r["variant"] == name]
        return ([float(r["t_s"]) for r in rows],
                [[float(r[k]) if r[k] else None for k in ("x_m","y_m","z_m")] for r in rows],
                [r["quality"] for r in rows], read(folder/(tag+".json"))["variants"][name]["contact_times_s"])
    stored = read(ROOT/variant["source"])
    fit = stored.get("fit", stored)
    if key.startswith("stage75-"):
        obs = read(ROOT/"results/stage75/real/observations"/f"{tag}-{key.split('-')[1]}.json")
        pool = obs["candidates_av"]
        assert len([e for e in variant["events"] if e["kind"] == "candidate"]) == len(pool)
        final = sorted((e for e in variant["events"] if e["kind"] in ("hit", "added")), key=lambda e:e["stroke"])
        assert [e["candidateId"] for e in final] == [pool[i]["id"] for i in fit["selected_indices"]]
        assert [e["time"] for e in final] == fit["contact_times_s"]
        assert all(e["kind"] == ("hit" if pool[i]["baseline"] else "added")
                   for e, i in zip(final, fit["selected_indices"]))
        dropped = {e["candidateId"] for e in variant["events"] if e["kind"] == "dropped"}
        if tag == "yonex":
            assert not dropped
        else:
            assert dropped == {c["id"] for i,c in enumerate(pool) if c["baseline"] and i not in fit["selected_indices"]}
    return fit["times_s"], fit["position_m"], fit["frame_status"], fit["contact_times_s"]


def verify_variant(s, v):
    times, raw, statuses, tau = source_frames(s, v)
    np.testing.assert_allclose(times, s["times"], atol=1e-6, rtol=0.)
    lookup = {t:i for i,t in enumerate(times)}
    points = {}
    for segment in v["segments"]:
        indices = []
        for t, x, y, z in segment["points"]:
            i = lookup[t]
            assert i not in points
            assert [x, y, z] == raw[i]
            assert segment["stroke"] == bisect_right(tau,t)
            points[i] = [x, y, z]
            indices.append(i)
        assert indices == list(range(indices[0], indices[-1]+1))
        if s["id"] == "match1_1_02_00":
            assert all(not indices[0] < right <= indices[-1] for right in (268,414))
    assert set(points) == {i for i,p in enumerate(raw) if all(x is not None for x in p)}
    starts = [r["start"] for r in v["intervals"]]
    for t, status in zip(times, statuses):
        interval = v["intervals"][bisect_right(starts,t)-1]
        assert interval["start"] <= t <= interval["end"] and interval["status"] == status
    for m in v["markers"]:
        assert all(np.isfinite(m["xyz"]))
        if m["kind"] == "landing":
            assert m["xyz"][2] == 0
        if m["kind"] == "net":
            assert m["xyz"][0] == 0
    return len(points)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--video", action="store_true", help="Decode all nine original MP4s and both NYCU left-camera AVIs")
    args = cli.parse_args()
    samples = dict((s["id"], (s,path)) for s,path in broadcast_samples())
    frames = variants = positions = 0
    for sample, path in samples.values():
        json.dumps(sample, allow_nan=False)
        if args.video:
            verify_video(path, sample["times"], sample["videoSha256"])
        frames += len(sample["times"])
        for variant in sample["variants"]:
            positions += verify_variant(sample, variant)
            variants += 1
    assisted = samples["bangkok_1_02_00"][0]["variants"][0]
    assert len(assisted["segments"]) == 22
    assert sum(s["quality"] == "conflict" for s in assisted["segments"]) == 2
    assert sum(len(s["points"]) for s in assisted["segments"]) == 663
    assert {m["kind"] for m in assisted["markers"]} == {"hit", "net", "apex", "landing"}
    gaps = samples["yonex"][0]
    assert all(not v["segments"] and not v["markers"] for v in gaps["variants"])
    assert all(r["status"] == "camera_rejected" for v in gaps["variants"] for r in v["intervals"])
    automatic = samples["match1_1_01_00"][0]["variants"][0]
    assert any(s["quality"] == "nonflight" and s["points"] for s in automatic["segments"])
    print(f"{len(samples)} original clips / {frames} frames / {variants} reconstructions / {positions} archived positions verified")
    verify_nycu(args.video)


if __name__ == "__main__":
    main()
