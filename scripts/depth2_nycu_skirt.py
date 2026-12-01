"""Test calibrated cork-to-bright-skirt geometry as a second raw-image observation."""

import argparse

import numpy as np
from scipy.optimize import least_squares

from badminton.depth2_nycu_model import DepthModel, states
from badminton.posterior import fit_map, soft_l1_residual
from scripts.depth2_nycu_develop import (
    DEV,
    OUT,
    RAW,
    ROOT,
    dev_input,
    pool,
    read_json,
    train,
    write_json,
)
from scripts.depth2_nycu_field import calibration_block, field_prior, score_field


def native_centroids(f):
    offsets = np.asarray(
        [[b["dx"], b["dy"]] if b is not None else [np.nan, np.nan] for b in f["blobs"]]
    )
    return np.round(f["uv"]) + offsets


def skirt_position(state, parameters):
    # Cropped bright skirt and the marked point may differ by a rigid offset along velocity and/or frame phase.
    length, dt = parameters[:2]
    vel = state[:, 3:]
    speed = np.maximum(np.linalg.norm(vel, axis=1, keepdims=True), 1e-5)
    return state[:, :3] + vel * (dt - length / speed)


def calibrate_photo(flights):
    inputs = []
    for f in flights:
        measured = native_centroids(f)
        good = np.isfinite(measured).all(axis=1)
        state = states(f["theta"], f["t"][good], f["k"])
        inputs.append((f["cam"], state, measured[good]))

    def residual(x):
        return np.concatenate(
            [
                (cam.project(skirt_position(s, x)) + x[2:] - uv).ravel()
                for cam, s, uv in inputs
            ]
        )

    fit = least_squares(
        residual,
        [0.04, 0, 0, 0],
        bounds=([0, -0.025, -5, -5], [0.12, 0.025, 5, 5]),
        loss="soft_l1",
        f_scale=1.5,
        x_scale=[0.05, 0.01, 1.0, 1.0],
        diff_step=1e-4,
    )
    r = residual(fit.x).reshape(-1, 2)
    s = 1.4826 * np.median(np.abs(r - np.median(r, axis=0)), axis=0)
    sv = np.linalg.svd(fit.jac * np.array([0.05, 0.01, 1.0, 1.0]), compute_uv=False)
    return dict(
        parameters=fit.x.tolist(),
        sigma_px=np.maximum(s, 1.0).tolist(),
        singular=sv.tolist(),
        available=len(r),
        target=sum(len(f["t"]) for f in flights),
        fraction_outside_5px=float(np.mean(np.linalg.norm(r, axis=1) > 5)),
    )


class SkirtModel(DepthModel):
    def __init__(self, f, prior, *, mode, photo, field=None, end=False, inflation=1.0):
        seen = f["seen"]
        field = field or dict(
            k=prior["k"], gamma=0.0, wind_xy=(0.0, 0.0), accel_xy=(0.0, 0.0)
        )
        super().__init__(
            f["cam"].ideal,
            f["t"][seen],
            f["rect"],
            sigma_px=2.5,
            fixed_k=field["k"],
            gamma=field["gamma"],
            wind_xy=field["wind_xy"],
            accel_xy=field["accel_xy"],
            end_height=(prior["end_mean"], prior["end_sd"]) if end else None,
        )
        self.native = f["cam"]
        self.measured = native_centroids(f)[seen]
        self.good = np.isfinite(self.measured).all(axis=1)
        self.photo = np.asarray(photo["parameters"])
        self.sigma = inflation * np.asarray(photo["sigma_px"])
        self.mode = mode

    def _evaluate(self, x, strict):
        residual = super()._evaluate(x, strict)
        if residual is None or not self.good.any():
            return residual
        theta, k = self.unpack(x)
        state = self._states(*theta[3:], k)[self.indices[self.good]].copy()
        state[:, :3] += theta[:3]
        p = skirt_position(state, self.photo)
        # Feasible flight solves operate in front of the camera. During optimization, keep invalid steps finite.
        camera_depth = p @ self.native.R[2] + self.native.t[2]
        safe = p + np.maximum(0.01 - camera_depth, 0.0)[:, None] * self.native.R[2]
        err = (
            self.native.project(safe) + self.photo[2:] - self.measured[self.good]
        ) / self.sigma
        ph = soft_l1_residual(err, 2.0)
        if self.mode == "replace":
            residual[: 2 * len(self.good)].reshape(-1, 2)[self.good] = ph
            return residual
        return np.r_[residual, ph.ravel()]


def fit_photo(f, prior, photo, method, field=None):
    mode = "replace" if method.startswith("replace") else "joint"
    use_field = field if "field" in method else None
    model = SkirtModel(
        f,
        prior,
        mode=mode,
        photo=photo,
        field=use_field,
        end="end" in method,
        inflation=np.sqrt(3.0) if "sparse" in method else 1.0,
    )
    try:
        result = fit_map(model, max_nfev=700)
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        return dict(status="failed", reason=str(exc))
    theta, k = model.unpack(result.x)
    return dict(
        status="ok",
        theta=theta.tolist(),
        k=float(k),
        gamma=model.gamma,
        wind_xy=list(model.wind_xy),
        accel_xy=list(model.accel_xy),
        variable_k=False,
        covariance=result.cov.tolist(),
        observed_centroids=int(model.good.sum()),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=type(RAW), default=RAW / "vicon_dataset")
    args = cli.parse_args()
    cfg = read_json(DEV)
    old = read_json(ROOT / "results/depth-study/nycu/training.json")["training"]
    fs = {
        k: dev_input(args.raw, k, OUT / "features-dev", old)
        for k in cfg["development_ids"]
    }
    fields = read_json(OUT / "field-development.json")
    methods = (
        "replace",
        "joint",
        "joint_sparse",
        "replace_field",
        "joint_field",
        "joint_sparse_field",
        "replace_field_end",
        "joint_field_end",
    )
    rows = {}
    for key, f in fs.items():
        rest = [v for k, v in fs.items() if k != key]
        p = train(rest, cfg)
        photo = calibrate_photo(rest)
        field = fields["folds"][key]["priors"]["accel_xy"]
        results = {}
        for method in methods:
            fit = fit_photo(f, p, photo, method, field)
            results[method] = dict(fit=fit, score=score_field(f, fit))
        rows[key] = dict(photo=photo, methods=results)
        print(key, flush=True)
    pooled = {
        m: pool([r["methods"][m]["score"] for r in rows.values()]) for m in methods
    }
    write_json(
        OUT / "skirt-development.json",
        dict(pooled=pooled, folds=rows, photo=calibrate_photo(list(fs.values()))),
    )
    print(pooled)


if __name__ == "__main__":
    main()
