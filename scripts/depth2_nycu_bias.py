"""Use independent development stereo dynamics to measure a shared smooth left-pixel discrepancy."""

import numpy as np

from scripts.depth2_nycu_develop import (
    DEV,
    OUT,
    RAW,
    ROOT,
    dev_input,
    evaluate,
    fit_flight,
    pool,
    read_json,
    states,
    train,
    write_json,
)


def axes(f, mode):
    n = len(f["t"])
    if mode == "image":
        return np.broadcast_to(np.eye(2), (n, 2, 2))
    # Use only left observations for the axes. Smooth positions before differentiating.
    t = f["t"]
    xy = np.column_stack(
        [
            np.polyval(np.polyfit(t[f["seen"]], f["uv"][f["seen"], j], 3), t)
            for j in range(2)
        ]
    )
    tangent = np.gradient(xy, t, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    return np.stack([tangent, normal], axis=1)


def design(f, mode):
    tau = f["t"] / f["t"][-1]
    basis = np.polynomial.legendre.legvander(2 * tau - 1, 3)
    return np.einsum("ij,ikl->ilkj", basis, axes(f, mode)).reshape(len(tau), 2, 8)


def bias_vector(f, mode):
    st = states(f["theta"], f["t"], f["k"])
    delta = f["cam"].project(st[f["seen"], :3]) - f["uv"][f["seen"]]
    a = design(f, mode)[f["seen"]].reshape(-1, 8)
    # One coefficient estimate per flight, then pool with equal flight weight.
    return np.linalg.lstsq(a, delta.ravel(), rcond=None)[0]


def apply_bias(f, mode, coeff):
    uv = f["uv"].copy()
    uv += np.einsum("nij,j->ni", design(f, mode), coeff)
    return dict(f, uv=uv, rect=f["cam"].rectify(uv[f["seen"]]))


def main():
    cfg = read_json(DEV)
    old = read_json(ROOT / "results/depth-study/nycu/training.json")["training"]
    fs = {
        key: dev_input(RAW / "vicon_dataset", key, OUT / "features-dev", old)
        for key in cfg["development_ids"]
    }
    coeff = {
        key: {m: bias_vector(f, m) for m in ("image", "tangent")}
        for key, f in fs.items()
    }
    rows = {}
    for key, f in fs.items():
        rest = [v for k, v in fs.items() if k != key]
        prior = train(rest, cfg)
        methods = {}
        for mode in ("image", "tangent"):
            a = np.median([v[mode] for k, v in coeff.items() if k != key], axis=0)
            obs = apply_bias(f, mode, a)
            for opt in ("constant", "end_height"):
                fit = fit_flight(obs, opt, prior, cfg)
                methods[mode + "_" + opt] = dict(fit=fit, score=evaluate(f, fit))
        rows[key] = methods
    pooled = {m: pool([r[m]["score"] for r in rows.values()]) for m in rows[key]}
    write_json(
        OUT / "bias-development.json",
        dict(
            pooled=pooled,
            folds=rows,
            coefficients={
                m: np.median([v[m] for v in coeff.values()], axis=0).tolist()
                for m in ("image", "tangent")
            },
        ),
    )
    print(pooled)


if __name__ == "__main__":
    main()
