"""Independently decode NYCU stereo videos, reproject sealed states and check denominators."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from stage65_nycu_fetch import RAW, ROOT
from validate_nycu6 import load_view, stereo_references, integrate, rms


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired(raw, trial, config):
    left, right = [load_view(raw / trial, side) for side in ("L", "R")]
    np.testing.assert_array_equal(left.seconds, right.seconds)
    xyz, dlt, angle, forward = stereo_references(left, right)
    right_error = np.linalg.norm(right.project(xyz)-right.pixels, axis=1)
    left_cam = xyz @ left.extrinsic[:, :3].T + left.extrinsic[:, 3]
    focal = np.sqrt(left.K[0, 0]*left.K[1, 1])
    left_error = focal*np.linalg.norm(left_cam[:, :2]/left_cam[:, 2:] - left.normalized, axis=1)
    good = (left.seen & right.seen & forward & (angle >= config["reference_min_ray_angle_deg"]) &
            (np.maximum(left_error, right_error) <= config["reference_max_pair_reprojection_px"]))
    return left, right, xyz, dlt, good


def audit(raw, out):
    protocol_path = ROOT / "configs/stage65/nycu.json"
    config, independent, oracle = (read(p) for p in
                                   (protocol_path, out / "independent.json", out / "with-oracle.json"))
    fit_path = out / "blind-fits.json"
    trained, blind, oracle_fits = [read(p) for p in
                                   (out / "calibration.json", fit_path, out / "oracle-fits.json")]
    tests, training = config["test_trials"], config["calibration_trials"]
    if (set(tests) & set(training) or set(trained["training"]) != set(training) or
            any(sorted(mapping) != sorted(tests) for mapping in (blind, oracle_fits))):
        raise ValueError("Training/test isolation or denominator mismatch")
    for report in (independent, oracle):
        if (report["sealed_fit_sha256"] != sha256(fit_path.read_text(encoding="utf-8").encode()).hexdigest() or
                report["protocol_sha256"] != sha256(protocol_path.read_text(encoding="utf-8").encode()).hexdigest() or
                [r["trial"] for r in report["trials"]] != tests):
            raise ValueError("Changed protocol, test list or blinded fits")

    calibrated, decoded = [], 0
    for trial in training:
        left, _, mid, _, good = paired(raw, trial, config)
        t, pos = left.seconds[good], mid[good]
        decoded += 2*len(left.seconds)
        j = min(10, len(t)-1)
        velocity = (pos[j]-pos[0])/(t[j]-t[0])

        def residual(x):
            return (integrate(x[:6], np.exp(x[6]), t)-pos).ravel()

        fit = least_squares(residual, np.r_[pos[0] - t[0]*velocity, velocity, np.log(.217)])
        value = float(np.exp(fit.x[-1]))
        np.testing.assert_allclose(value, trained["training"][trial]["k_m_inv"], atol=2e-5, rtol=0)
        calibrated.append(value)
    np.testing.assert_allclose(np.mean(calibrated), trained["k_m_inv"], atol=2e-5, rtol=0)
    totals = {m: dict(b_n=0, ref_n=0, b_sse=0., stereo_sse=0., dlt_sse=0., failures=0)
              for m in config["methods"]}
    all_cfg_identical = True
    for trial in training + tests:
        for side in ("L", "R"):
            first = raw / training[0] / f"CameraReader{side}.cfg"
            other = raw / trial / first.name
            all_cfg_identical &= other.read_bytes() == first.read_bytes()
    for trial, original, diagnostic in zip(tests, independent["trials"], oracle["trials"]):
        left, right, xyz, dlt, good = paired(raw, trial, config)
        decoded += 2*len(left.seconds)
        for method in config["methods"]:
            row = diagnostic["scores"][method]
            if method == "oracle_robust":
                fit = oracle_fits[trial]["left_fit"]
            else:
                if row != original["scores"][method]:
                    raise ValueError("Scored monocular errors changed after oracle evaluation")
                fit = blind[trial][method]
                k = trained["k_m_inv"] if method == "transfer_robust" else config["default_drag_m_inv"]
                np.testing.assert_equal(fit["k_m_inv"], k)
            total = totals[method]
            np.testing.assert_equal([row["reference_valid"], row["right_visible"]], [good.sum(), right.seen.sum()])
            if fit["status"] != "ok":
                total["failures"] += 1
                continue
            predicted = integrate(fit["theta"], fit["k_m_inv"], left.seconds)
            depth = predicted @ right.extrinsic[2, :3] + right.extrinsic[2, 3]
            take = right.seen & (depth > 0.)
            bp = right.project(predicted[take])
            e_right, e_mid, e_dlt = bp-right.pixels[take], predicted[good]-xyz[good], predicted[good]-dlt[good]
            np.testing.assert_equal([row["right_scored"], row["reference_scored"]], [take.sum(), good.sum()])
            np.testing.assert_allclose(rms(e_right), row["right_rmse_px"], atol=.002, rtol=0)
            np.testing.assert_allclose(rms(e_mid), row["stereo_rmse_m"], atol=5e-5, rtol=0)
            total["b_n"] += int(take.sum())
            total["ref_n"] += int(good.sum())
            for name, errors in (("b_sse", e_right), ("stereo_sse", e_mid), ("dlt_sse", e_dlt)):
                total[name] += float(np.sum(errors**2))
    summary = {}
    for method, v in totals.items():
        b_rms = np.sqrt(v["b_sse"]/v["b_n"])
        spatial_rms = np.sqrt(v["stereo_sse"]/v["ref_n"])
        shipped = oracle["pooled"][method]
        np.testing.assert_equal([v["b_n"], v["ref_n"], v["failures"]],
                                [shipped["right_scored"], shipped["reference_scored"], shipped["failed_fits"]])
        np.testing.assert_allclose(b_rms, shipped["right_rmse_px"], atol=.002, rtol=0)
        np.testing.assert_allclose(spatial_rms, shipped["stereo_rmse_m"], atol=5e-5, rtol=0)
        summary[method] = dict(right_scored=v["b_n"], stereo_scored=v["ref_n"], right_rmse_px=float(b_rms),
                               stereo_midpoint_rmse_m=float(spatial_rms),
                               stereo_homogeneous_dlt_rmse_m=float(np.sqrt(v["dlt_sse"]/v["ref_n"])))
    result = dict(passed=True, decoded_native_video_frames=decoded, training_trials=len(training),
                  test_trials=len(tests), training_mean_k_m_inv=float(np.mean(calibrated)),
                  all_left_and_right_cfg_identical_across_all_trials=all_cfg_identical, independently_recomputed=summary,
                  method="Original native L/R videos and human labels; DOP853; solve published projection matrices for extrinsics; OpenCV distorted projection; independently intersect rays and compare with homogeneous DLT.")
    (out / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=ROOT / "results/stage65/nycu")
    args = parser.parse_args()
    audit(args.raw / "vicon_dataset", args.out)
