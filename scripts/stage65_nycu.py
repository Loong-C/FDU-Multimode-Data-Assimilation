"""Calibrate effective drag on three NYCU stereo flights and blind-fit the other 30 from L."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from nycu_stereo6 import ROOT, rmse, stream
from stage65_nycu_fetch import RAW
from badminton.posterior import PosteriorModel, fit_map, flight_states
from badminton.reconstruct import write_json
from badminton.stereo import triangulate


PROTOCOL = ROOT / "configs/stage65/nycu.json"
OUT = ROOT / "results/stage65/nycu"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lf_sha256(path):
    return sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def reference(path, config):
    left, ids, t, visible_l, uv_l = stream(path, "L")
    right, ids_r, t_r, visible_r, uv_r = stream(path, "R")
    np.testing.assert_array_equal(ids, ids_r)
    np.testing.assert_array_equal(t, t_r)
    xyz = np.full((len(t), 3), np.nan)
    excluded = Counter()
    for i in np.flatnonzero(visible_l & visible_r):
        try:
            xyz[i] = triangulate(left.ideal, right, left.rectify(uv_l[i]), uv_r[i],
                                 min_angle_deg=config["reference_min_ray_angle_deg"],
                                 max_pair_reprojection_px=config["reference_max_pair_reprojection_px"])[0]
        except ValueError as error:
            excluded[str(error)] += 1
    return t, xyz, right, visible_r, uv_r, dict(excluded)


def calibrate_k(t, xyz):
    valid = np.isfinite(xyz).all(axis=1)
    t, xyz = t[valid], xyz[valid]
    if len(t) < 5:
        raise ValueError("Fewer than five valid stereo pairs available for drag calibration")
    j = min(10, len(t)-1)
    velocity = (xyz[j]-xyz[0])/(t[j]-t[0])
    seed = np.r_[xyz[0] - t[0]*velocity, velocity, np.log(.217)]

    def residual(x):
        return (flight_states(x[:6], t, np.exp(x[-1]))[:, :3] - xyz).ravel()

    opt = least_squares(residual, seed, ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=800)
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError("Stereo drag fit failed: " + opt.message)
    return dict(k_m_inv=float(np.exp(opt.x[-1])), theta=opt.x[:6].tolist(),
                valid_reference=len(t), stereo_fit_rmse_m=rmse(opt.fun.reshape(-1, 3)))


def calibrate(raw, out, config):
    per_trial = {}
    for trial in config["calibration_trials"]:
        t, xyz, *_, excluded = reference(raw / trial, config)
        per_trial[trial] = dict(**calibrate_k(t, xyz), reference_exclusions=excluded)
    trained = dict(training=per_trial, k_m_inv=float(np.mean([v["k_m_inv"] for v in per_trial.values()])))
    write_json(out / "calibration.json", trained)
    return trained


def fit_left(path, k, scale, config):
    start = perf_counter()
    try:
        camera, _, t, seen, pixels = stream(path, "L")
        model = PosteriorModel(camera.ideal, t[seen], camera.rectify(pixels[seen]),
                               fixed_k=k, sigma_px=config["sigma_rectified_px"], robust_scale=scale)
        result = fit_map(model, max_nfev=1500)
        xyz = flight_states(result.x, t[seen], k)[:, :3]
        return dict(status="ok", theta=result.x.tolist(), k_m_inv=k, fit_points=int(seen.sum()),
                    left_native_rmse_px=rmse(camera.project(xyz) - pixels[seen]),
                    map_wall_s=perf_counter()-start)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        return dict(status="failed", reason=str(error), k_m_inv=k, map_wall_s=perf_counter()-start)


def blind_fit(raw, out, config, trained):
    test = config["test_trials"]
    if set(trained["training"]) != set(config["calibration_trials"]) or set(test) & set(trained["training"]):
        raise ValueError("Training/test flight membership changed")
    methods = {"fixed_gaussian": (config["default_drag_m_inv"], None),
               "fixed_robust": (config["default_drag_m_inv"], config["robust_scale"]),
               "transfer_robust": (trained["k_m_inv"], config["robust_scale"])}
    fits = {trial: {method: fit_left(raw / trial, k, scale, config)
                    for method, (k, scale) in methods.items()} for trial in test}
    write_json(out / "blind-fits.json", fits)


def score_trial(fit, t, xyz, right, visible, uv):
    ref = np.isfinite(xyz).all(axis=1)
    row = dict(status=fit["status"], right_visible=int(visible.sum()), right_missing=int((~visible).sum()),
               reference_valid=int(ref.sum()), reference_scored=0, right_scored=0,
               right_out_of_image=0, below_floor_frames=0, right_rmse_px=None, stereo_rmse_m=None)
    if fit["status"] != "ok":
        return row
    pos = flight_states(fit["theta"], t, fit["k_m_inv"])[:, :3]
    in_front = pos @ right.R[2] + right.t[2] > 0.
    take = visible & in_front
    if take.any():
        predicted = right.project(pos[take])
        inside = ((predicted >= 0) & (predicted < right.image_size)).all(axis=1)
        row.update(right_scored=int(take.sum()), right_out_of_image=int((~inside).sum()),
                   right_rmse_px=rmse(predicted - uv[take]))
    if ref.any():
        row.update(reference_scored=int(ref.sum()), stereo_rmse_m=rmse(pos[ref] - xyz[ref]))
    row.update(below_floor_frames=int((pos[:, 2] < -1e-8).sum()))
    return row


def pool(rows, method):
    scores = [r["scores"][method] for r in rows]
    counts = {key: sum(r[key] for r in scores) for key in
              ("right_visible", "right_missing", "right_scored", "right_out_of_image", "reference_valid",
               "reference_scored", "below_floor_frames")}
    pooled = {}
    for key, n, expected in (("right_rmse_px", "right_scored", "right_visible"),
                             ("stereo_rmse_m", "reference_scored", "reference_valid")):
        sse = sum(r[key]**2 * r[n] for r in scores if r[n])
        available = float(np.sqrt(sse/counts[n])) if counts[n] else None
        pooled["available_"+key] = available
        pooled[key] = available if counts[n] == counts[expected] else None
    return dict(**counts, **pooled, trials=len(rows), failed_fits=sum(r["status"] != "ok" for r in scores),
                trials_with_unscored_right=sum(r["right_visible"] > r["right_scored"] for r in scores))


def evaluate(raw, out, config, oracle):
    fits_path = out / "blind-fits.json"
    fits = read_json(fits_path)
    previous = read_json(out / "independent.json") if oracle else None
    blind_sha = lf_sha256(fits_path)
    if previous and previous["sealed_fit_sha256"] != blind_sha:
        raise ValueError("Frozen monocular states changed after independent scoring")
    by_trial = {r["trial"]: r for r in previous["trials"]} if previous else {}
    if set(fits) != set(config["test_trials"]):
        raise ValueError("Incomplete blinded result")
    rows, oracle_fits = [], {}
    calibration_cfg = [(raw / config["calibration_trials"][0] / f"CameraReader{s}.cfg").read_bytes()
                       for s in ("L", "R")]
    for trial in config["test_trials"]:
        path = raw / trial
        t, xyz, right, visible, uv, excluded = reference(path, config)
        if oracle:
            row = by_trial[trial]
            calibration = calibrate_k(t, xyz)
            fitted = fit_left(path, calibration["k_m_inv"], config["robust_scale"], config)
            oracle_fits[trial] = dict(stereo_calibration=calibration, left_fit=fitted)
            row["scores"]["oracle_robust"] = score_trial(fitted, t, xyz, right, visible, uv)
        else:
            cfg_match = [cfg == (path / f"CameraReader{s}.cfg").read_bytes()
                         for s, cfg in zip(("L", "R"), calibration_cfg)]
            row = dict(trial=trial, frames=len(t), calibration_cfg_identical_lr=cfg_match,
                       reference_exclusions=excluded, scores={})
            for method, fitted in fits[trial].items():
                row["scores"][method] = score_trial(fitted, t, xyz, right, visible, uv)
        rows.append(row)
    methods = config["methods"] if oracle else [m for m in config["methods"] if m != "oracle_robust"]
    report = dict(protocol=config["protocol"], hash_encoding="UTF-8 text with LF newlines",
                  protocol_sha256=lf_sha256(PROTOCOL),
                  sealed_fit_sha256=blind_sha, trials=rows, pooled={m: pool(rows, m) for m in methods})
    if oracle:
        write_json(out / "oracle-fits.json", oracle_fits)
    write_json(out / ("with-oracle.json" if oracle else "independent.json"), report)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = read_json(out / "with-oracle.json")
    trials = data["trials"]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10.5, 6), layout="constrained")
    x = np.arange(len(trials))
    style = {"fixed_robust": ("Fixed 0.217", "#aa5037", "o"),
             "transfer_robust": ("From flights 001–003", "#007d78", "s"),
             "oracle_robust": ("Same-flight stereo oracle", "#777387", "x")}
    for ax, field, ylabel, factor in zip(axes, ("right_rmse_px", "stereo_rmse_m"),
                                         ("Held-out R RMSE (px)", "Stereo reference RMSE (cm)"), (1., 100.)):
        for offset, (method, (name, color, marker)) in zip((-.18, 0, .18), style.items()):
            y = [r["scores"][method][field] for r in trials]
            ax.scatter(x+offset, [factor*v if v is not None else np.nan for v in y],
                       s=27, c=color, marker=marker, label=name)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.25)
    axes[0].legend(frameon=False, ncol=3)
    axes[-1].set_xticks(x[::2], [r["trial"] for r in trials[::2]])
    axes[-1].set_xlabel("Held-out NYCU laboratory flight")
    fig.savefig(out / "transfer.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW, help="directory containing vicon_dataset")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--phase", choices=["all", "calibrate", "fit", "score", "oracle"], default="all")
    args = parser.parse_args()
    raw, out, phase, config = args.raw / "vicon_dataset", args.out, args.phase, read_json(PROTOCOL)
    out.mkdir(parents=True, exist_ok=True)
    if phase in ("all", "calibrate"):
        calibrate(raw, out, config)
    if phase in ("all", "fit"):
        blind_fit(raw, out, config, read_json(out / "calibration.json"))
    if phase in ("all", "score"):
        evaluate(raw, out, config, oracle=False)
    if phase in ("all", "oracle"):
        evaluate(raw, out, config, oracle=True)
        plot(out)


if __name__ == "__main__":
    main()
