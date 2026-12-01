"""Calibrate a few effective physical coefficients against downstream monocular prediction errors."""

import numpy as np

from badminton.depth2_nycu_model import states
from scripts.depth2_nycu_develop import (
    DEV,
    OUT,
    RAW,
    ROOT,
    dev_input,
    fit_flight,
    pool,
    read_json,
    train,
    write_json,
)
from scripts.depth2_nycu_field import MODELS, SCALES, fit_field, predict, score_field


def projected_block(f, cfg):
    """Implicit Gauss–Newton derivative of a refitted mono state, checked in nonlinear held-out fits."""
    anchor = 1 / 7
    fit = fit_flight(f, "constant", dict(k=anchor), cfg)
    x = np.r_[fit["theta"], np.log(anchor), np.zeros(5)]

    def outputs(x):
        pos = states(x[:6], f["t"], np.exp(x[6]), x[11], x[7:9], x[9:11])[:, :3]
        l = (f["cam"].ideal.project(pos[f["seen"]]) - f["rect"]) / 2.5
        r = (
            f["right"].project(pos[f["right_seen"]]) - f["right_uv"][f["right_seen"]]
        ) / 2.5
        ref = np.isfinite(f["ref"]).all(axis=1)
        return (
            l.ravel(),
            r.ravel(),
            ((pos[ref] - f["ref"][ref]) / 0.04).ravel(),
            pos[-1, 2],
        )

    l, r, y, height = outputs(x)
    dl, dr, dy, dh = [], [], [], []
    for j, e in enumerate(np.eye(12)):
        step = 2e-4 * max(1.0, abs(x[j]))
        plus, minus = outputs(x + e * step), outputs(x - e * step)
        for dst, a, b in zip((dl, dr, dy, dh), plus, minus):
            dst.append((a - b) / (2 * step))
    jl = np.column_stack(dl) * (1 + (l / 2) ** 2)[:, None] ** -0.75
    from badminton.inverse import PRIOR_STD

    jl = np.vstack((jl, np.column_stack([np.diag(1 / PRIOR_STD), np.zeros((6, 6))])))
    if height < 0.001:
        jl = np.vstack((jl, np.array(dh) / 0.001))
    response = -np.linalg.lstsq(jl[:, :6], jl[:, 6:], rcond=None)[0]

    def block(cols, err):
        jac = np.column_stack(cols)
        g = jac[:, 6:] + jac[:, :6] @ response
        weights = (1 + (err / 2.0) ** 2) ** -0.25
        g *= weights[:, None]
        rhs = g @ x[6:] - weights * err
        return g.T @ g, g.T @ rhs

    hr, br = block(dr, r)
    hy, by = block(dy, y)
    # Right pixels and triangulation share labels: give each flight one weight, use each as an alternative criterion.
    return dict(right=(hr / len(r), br / len(r)), xyz=(hy / len(y), by / len(y)))


def calibrate_transfer(blocks, method, scope):
    h = sum(b[scope][0] for b in blocks)
    rhs = sum(b[scope][1] for b in blocks)
    ii = list(MODELS[method])
    hh = h[np.ix_(ii, ii)]
    # Each observation is one flight, not a full stack of independent calibration frames.
    prec = 0.25 / SCALES[ii] ** 2
    mean = np.zeros(len(ii))
    mean[0] = np.log(1 / 7)
    coeff = np.linalg.solve(hh + np.diag(prec), rhs[ii] + prec * mean)
    v = np.zeros(6)
    v[ii] = coeff
    return dict(
        k=float(np.exp(v[0])),
        wind_xy=v[1:3].tolist(),
        accel_xy=v[3:5].tolist(),
        gamma=float(v[5]),
    )


def main():
    cfg = read_json(DEV)
    old = read_json(ROOT / "results/depth-study/nycu/training.json")["training"]
    fs = {
        k: dev_input(RAW / "vicon_dataset", k, OUT / "features-dev", old)
        for k in cfg["development_ids"]
    }
    blocks = {k: projected_block(f, cfg) for k, f in fs.items()}
    pairs = [
        (m, s) for m in ("image_k", "wind_xy", "accel_xy") for s in ("right", "xyz")
    ]
    rows = {}
    for key, f in fs.items():
        others = [v for k, v in blocks.items() if key != k]
        fold = {}
        for m, s in pairs:
            phys = calibrate_transfer(others, m, s)
            fit = fit_field(f, phys, cfg)
            fold[m + "_" + s] = dict(phys=phys, fit=fit, score=score_field(f, fit))
        rows[key] = fold
        print(key, flush=True)
    pooled = {m: pool([r[m]["score"] for r in rows.values()]) for m in rows[key]}
    priors = {
        m + "_" + s: calibrate_transfer(list(blocks.values()), m, s) for m, s in pairs
    }
    write_json(
        OUT / "transfer-development.json",
        dict(folds=rows, pooled=pooled, priors=priors),
    )
    print(pooled)


if __name__ == "__main__":
    main()
