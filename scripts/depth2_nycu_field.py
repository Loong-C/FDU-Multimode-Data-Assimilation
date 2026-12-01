"""Calibrate low-dimensional effective forces with stereo image residuals on development flights."""

import argparse

import numpy as np

from badminton.depth2_nycu_model import DepthModel, states
from badminton.posterior import fit_map
from scripts.depth2_nycu_develop import (
    DEV,
    OUT,
    RAW,
    ROOT,
    dev_input,
    digest,
    evaluate,
    pool,
    read_json,
    train,
    write_json,
)


PARAMS = ("log_k", "wind_x", "wind_y", "accel_x", "accel_y", "gamma")
MODELS = {
    "image_k": (0,),
    "wind_x": (0, 1),
    "wind_xy": (0, 1, 2),
    "accel_x": (0, 3),
    "accel_xy": (0, 3, 4),
    "image_power": (0, 5),
    "wind_x_power": (0, 1, 5),
}
# Training stabilizers in log(1/m), m/s, m/s, m/s², m/s² and dimensionless units.
SCALES = np.array([0.35, 1.0, 1.0, 0.5, 0.5, 0.5])


def predict(fit, t):
    return states(
        fit["theta"],
        t,
        fit["k"],
        fit.get("gamma", 0.0),
        fit.get("wind_xy", (0.0, 0.0)),
        fit.get("accel_xy", (0.0, 0.0)),
    )


def calibration_block(f):
    """At each published stereo calibration, eliminate six unique launch parameters from Jacobians."""
    theta = np.asarray(f["theta"])
    x = np.r_[theta, np.log(f["k"]), np.zeros(5)]

    def residual(x):
        pos = states(x[:6], f["t"], np.exp(x[6]), x[11], x[7:9], x[9:11])[:, :3]
        l = f["cam"].project(pos[f["seen"]]) - f["uv"][f["seen"]]
        r = f["right"].project(pos[f["right_seen"]]) - f["right_uv"][f["right_seen"]]
        return np.r_[l.ravel(), r.ravel()] / 2.5

    r = residual(x)
    columns = []
    for j, e in enumerate(np.eye(len(x))):
        delta = 2e-4 * max(1.0, abs(x[j]))
        columns.append(
            (residual(x + e * delta) - residual(x - e * delta)) / (2 * delta)
        )
    # A single linearized IRLS step. The shared correction is small; test ODEs are integrated nonlinearly.
    weight = (1 + (r / 2.0) ** 2) ** -0.25
    jac = np.column_stack(columns) * weight[:, None]
    r *= weight
    q = np.linalg.qr(jac[:, :6])[0]
    g = jac[:, 6:] - q @ (q.T @ jac[:, 6:])
    rr = r - q @ (q.T @ r)
    return g.T @ g, g.T @ (g @ x[6:] - rr)


def field_prior(blocks, methods, k_mean):
    hh, bb = map(sum, zip(*blocks))
    out = {}
    for name in methods:
        ii = list(MODELS[name])
        h = hh[np.ix_(ii, ii)]
        sv = np.sqrt(
            np.clip(np.linalg.eigvalsh(SCALES[ii, None] * h * SCALES[ii]), 0, None)
        )
        precision = SCALES[ii] ** -2
        mu = np.zeros(len(ii))
        mu[0] = np.log(k_mean)
        sel = np.linalg.solve(h + np.diag(precision), bb[ii] + precision * mu)
        v = np.zeros(6)
        v[ii] = sel
        out[name] = dict(
            k=float(np.exp(v[0])),
            wind_xy=v[1:3].tolist(),
            accel_xy=v[3:5].tolist(),
            gamma=float(v[5]),
            scaled_singular=sv.tolist(),
        )
    return out


def fit_field(f, p, cfg, *, end=None, shrink=None):
    t, seen = f["t"], f["seen"]
    opts = dict(fixed_k=p["k"])
    if shrink:
        opts.update(fixed_k=None, k_prior_median=p["k"], log_k_sd=shrink)
    model = DepthModel(
        f["cam"].ideal,
        t[seen],
        f["rect"],
        sigma_px=cfg["pixel_sigma"],
        wind_xy=p["wind_xy"],
        accel_xy=p["accel_xy"],
        gamma=p["gamma"],
        end_height=end,
        **opts
    )
    try:
        fit = fit_map(model, max_nfev=600)
    except (ArithmeticError, ValueError, RuntimeError) as e:
        return dict(status="failed", reason=str(e))
    theta, k = model.unpack(fit.x)
    return dict(
        status="ok",
        theta=theta.tolist(),
        k=float(k),
        gamma=p["gamma"],
        wind_xy=p["wind_xy"],
        accel_xy=p["accel_xy"],
        variable_k=shrink is not None,
        covariance=fit.cov.tolist(),
    )


def score_field(f, fit):
    if fit["status"] != "ok":
        return evaluate(f, fit)
    n = np.isfinite(f["ref"]).all(axis=1)
    pos = predict(fit, f["t"])[:, :3]
    er = pos[n] - f["ref"][n]
    d = f["ref"][n] - f["cam"].center
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    seen = f["right_seen"] & (pos @ f["right"].R[2] + f["right"].t[2] > 0.0)
    uv = f["right"].project(pos[seen]) - f["right_uv"][seen]
    return dict(
        n=int(n.sum()),
        nr=int(seen.sum()),
        target=int(n.sum()),
        target_r=int(f["right_seen"].sum()),
        sse=float(np.square(er).sum()),
        right_sse=float(np.square(uv).sum()),
        ray_sse=float(np.square((d * er).sum(axis=1)).sum()),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=type(RAW), default=RAW / "vicon_dataset")
    args = cli.parse_args()
    cfg = read_json(DEV)
    old = read_json(ROOT / "results/depth-study/nycu/training.json")["training"]
    flights = {
        key: dev_input(args.raw, key, OUT / "features-dev", old)
        for key in cfg["development_ids"]
    }
    blocks = {key: calibration_block(f) for key, f in flights.items()}
    rows = {}
    for key, f in flights.items():
        rest = [v for k, v in flights.items() if k != key]
        p = train(rest, cfg)
        priors = field_prior([b for k, b in blocks.items() if k != key], MODELS, p["k"])
        methods = {}
        for name, phys in priors.items():
            for suffix in ("", "_end"):
                fit = fit_field(
                    f, phys, cfg, end=(p["end_mean"], p["end_sd"]) if suffix else None
                )
                methods[name + suffix] = dict(fit=fit, score=score_field(f, fit))
        rows[key] = dict(priors=priors, methods=methods)
        print(key, flush=True)
    pooled = {
        m: pool([r["methods"][m]["score"] for r in rows.values()])
        for m in rows[key]["methods"]
    }
    priors = field_prior(
        list(blocks.values()), MODELS, np.mean([f["k"] for f in flights.values()])
    )
    write_json(
        OUT / "field-development.json", dict(pooled=pooled, folds=rows, priors=priors)
    )
    print(pooled)


if __name__ == "__main__":
    main()
