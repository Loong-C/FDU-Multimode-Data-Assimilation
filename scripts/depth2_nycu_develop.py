"""Flight-held-out development on 001–012 only, with geometric and archive-only controls."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from badminton.depth2_nycu_model import DepthModel, states, viewing
from badminton.posterior import fit_map
from scripts.depth_nycu_fit import (
    RAW,
    ROOT,
    digest,
    protocols,
    read_json,
    reference,
    stream,
    write_json,
)
from scripts.depth2_nycu_appearance import extract


OUT = ROOT / "results/depth2/nycu"
DEV = ROOT / "configs/depth2/nycu-development.json"
BASE = protocols()[1]


def left_input(raw, trial, cache=None):
    cam, _, t, seen, uv = stream(raw / trial, "L")
    file = cache / (trial + ".json") if cache else None
    if file and file.is_file():
        feat = read_json(file)
    else:
        feat = extract(raw / trial, t, seen, uv)
        if file:
            cache.mkdir(parents=True, exist_ok=True)
            write_json(file, feat)
    feature = {
        k: np.array([v[k] if v else np.nan for v in feat])
        for k in ("area_px", "small_px", "large_px")
    }
    return dict(
        key=trial,
        cam=cam,
        t=t,
        seen=seen,
        uv=uv,
        rect=cam.rectify(uv[seen]),
        feature=feature,
        blobs=feat,
    )


def power_profile(flight, theta0, k0):
    """Linearize the stereo optimum, profile out launch state by QR, retain two shared coefficients."""
    t, xyz = flight["t"], flight["ref"]
    valid = np.isfinite(xyz).all(axis=1)
    x = np.r_[theta0, np.log(k0), 0.0]

    def resid(x):
        return (states(x[:6], t[valid], np.exp(x[6]), x[7])[:, :3] - xyz[valid]).ravel()

    cols = []
    for j, row in enumerate(np.eye(8)):
        delta = 2e-4 * max(1.0, abs(x[j]))
        cols.append((resid(x + row * delta) - resid(x - row * delta)) / (2 * delta))
    j = np.column_stack(cols)
    q = np.linalg.qr(j[:, :6])[0]
    g = j[:, 6:] - q @ (q.T @ j[:, 6:])
    r = resid(x) - q @ (q.T @ resid(x))
    return g.T @ g, g.T @ (g @ x[6:] - r)


def dev_input(raw, trial, cache, old_cal):
    f = left_input(raw, trial, cache)
    t, xyz, right, right_seen, right_uv, _ = reference(raw / trial, BASE)
    f.update(ref=xyz, right=right, right_seen=right_seen, right_uv=right_uv)
    row = old_cal[trial]
    k, theta = row["k_m_inv"], np.array(row["theta"])
    st = states(theta, t, k)
    depth, tilt = viewing(st, f["cam"].ideal)
    resid = f["cam"].ideal.project(st[f["seen"], :3]) - f["rect"]
    resid -= np.median(resid, axis=0)
    f.update(
        k=k,
        theta=theta,
        profile=power_profile(f, theta, k),
        depth=depth,
        tilt=tilt,
        rho=np.sum(resid[:-1] * resid[1:]) / np.sum(resid**2),
    )
    return f


def make_blocks(valid, nblocks):
    rows = []
    for ids in np.array_split(np.arange(len(valid)), nblocks):
        ids = ids[valid[ids]]
        if len(ids) < 3:
            return None
        row = np.zeros(len(valid))
        row[ids] = 1 / len(ids)
        rows.append(row)
    return np.asarray(rows)


def train(flights, config, feature_key="area_px"):
    k = np.array([f["k"] for f in flights])
    prior = dict(
        k=float(k.mean()),
        log_mean=float(np.log(k).mean()),
        log_sd=float(np.std(np.log(k), ddof=1) * np.sqrt(1 + 1 / len(k))),
    )
    h = sum(f["profile"][0] for f in flights)
    rhs = sum(f["profile"][1] for f in flights)
    gamma = np.clip(np.linalg.solve(h, rhs)[1], *config["power_exponent_bounds"])
    logk = (rhs[0] - gamma * h[0, 1]) / h[0, 0]
    prior.update(
        power_k=float(np.exp(logk)),
        gamma=float(gamma),
        power_hessian=h.tolist(),
        rho=float(
            np.clip(np.median([f["rho"] for f in flights]), *config["ar_rho_bounds"])
        ),
    )
    ends = np.array([f["ref"][-1, 2] for f in flights])
    # Fit a measurement distribution; floor the SD by the native 120-Hz crossing quantization.
    end_sd = max(0.015, float(np.std(ends, ddof=1) * np.sqrt(1 + 1 / len(ends))))
    prior.update(end_mean=float(ends.mean()), end_sd=end_sd)
    prior["extent_key"] = feature_key
    prior["extent_exponent"] = config["size_exponents"][feature_key]
    for name in ("extent", "phase"):
        series, design = [], []
        for f in flights:
            size = log_extent(f, prior) if name == "extent" else np.zeros(len(f["t"]))
            real_range = np.linalg.norm(f["ref"] - f["cam"].center, axis=1)
            good = np.isfinite(size + real_range)
            # Pointwise independent features. The ground truth enters development only.
            z = np.log(real_range[good]) + size[good]
            series.append(z)
            design.append(
                np.column_stack(
                    [
                        np.ones(len(z)),
                        f["tilt"][good] if name == "extent" else np.zeros(len(z)),
                    ]
                )
            )
        y, x = np.concatenate(series), np.vstack(design)
        if name == "extent":
            coef = least_squares(
                lambda c: x @ c - y,
                np.linalg.lstsq(x, y, rcond=None)[0],
                loss="soft_l1",
                f_scale=0.10,
            ).x
        else:
            coef = np.array([y.mean(), 0.0])
        block_resid = []
        for f in flights:
            size = log_extent(f, prior) if name == "extent" else np.zeros(len(f["t"]))
            ref_range = np.linalg.norm(f["ref"] - f["cam"].center, axis=1)
            good = np.isfinite(size + ref_range)
            blocks = make_blocks(good, config["size_blocks"])
            if blocks is not None:
                r = np.log(ref_range) + size - coef[0] - coef[1] * f["tilt"]
                block_resid.append(blocks @ np.nan_to_num(r))
        block_resid = np.asarray(block_resid)
        mean = block_resid.mean(axis=0)
        cov = np.cov(block_resid.T) * (1 + 1 / len(block_resid))
        # Weak independent floor covers label-vs-image timing and compressed-video quantization.
        cov += np.eye(len(mean)) * 0.03**2
        prior[name] = dict(
            coefficients=coef.tolist(),
            block_bias=mean.tolist(),
            block_cov=cov.tolist(),
            loaded_flights=len(block_resid),
        )
    return prior


def log_extent(flight, prior):
    m = flight["feature"][prior["extent_key"]]
    return np.log(m) * prior["extent_exponent"] - np.log(flight["cam"].ideal.focal_px)


def size_measure(f, take, prior, config, method):
    key = "phase" if method == "phase_control" else "extent"
    raw = log_extent(f, prior)[take] if key == "extent" else np.zeros(take.sum())
    blocks = make_blocks(np.isfinite(raw), config["size_blocks"])
    if blocks is None:
        return None
    est = prior[key]
    z = np.nan_to_num(raw)
    for i, row in enumerate(blocks):
        z[row > 0] -= est["block_bias"][i]
    whiten = np.linalg.inv(np.linalg.cholesky(est["block_cov"]))
    return blocks, z, est["coefficients"], whiten


def fit_flight(f, method, prior, config, keep=None):
    seen = f["seen"]
    if method == "window_medoid":
        t = f["t"]
        frac = config["window_fraction"]
        masks = [seen, seen & (t <= frac * t[-1]), seen & (t >= (1 - frac) * t[-1])]
        fits = [fit_flight(f, "constant", prior, config, take) for take in masks]
        valid = [v for v in fits if v["status"] == "ok"]
        if not valid:
            return dict(status="failed", reason="All windows failed")
        paths = np.stack([states(v["theta"], t, v["k"])[:, :3] for v in valid])
        distances = np.sqrt(
            np.sum((paths[:, None] - paths[None]) ** 2, axis=3).mean(axis=2)
        )
        return dict(
            valid[np.argmin(distances.sum(axis=0))],
            window_disagreement_m=float(distances.max()),
        )
    take = seen if keep is None else keep
    opts = dict(fixed_k=prior["k"], sigma_px=config["pixel_sigma"])
    if method in ("speed_power", "power_end"):
        opts.update(fixed_k=prior["power_k"], gamma=prior["gamma"])
    if method in ("ar", "ar_end"):
        opts.update(rho=prior["rho"])
    if method in ("end_height", "end_shrink", "extent_end", "ar_end", "power_end"):
        opts.update(end_height=(prior["end_mean"], prior["end_sd"]))
    if method == "end_shrink":
        opts.update(
            fixed_k=None,
            k_prior_median=np.exp(prior["log_mean"]),
            log_k_sd=prior["log_sd"],
        )
    use_size = None
    if method in ("extent", "phase_control", "extent_end"):
        use_size = size_measure(f, take, prior, config, method)
        opts.update(size=use_size)
    model = DepthModel(
        f["cam"].ideal, f["t"][take], f["cam"].rectify(f["uv"][take]), **opts
    )
    try:
        fit = fit_map(model, max_nfev=600)
    except (RuntimeError, ArithmeticError, ValueError) as e:
        return dict(status="failed", reason=str(e))
    theta, k = model.unpack(fit.x)
    return dict(
        status="ok",
        theta=theta.tolist(),
        k=float(k),
        gamma=model.gamma,
        variable_k=model.fixed_k is None,
        covariance=fit.cov.tolist(),
        size_used=use_size is not None,
    )


def evaluate(f, fit):
    n3 = int(np.isfinite(f["ref"]).all(axis=1).sum())
    nr = int(f["right_seen"].sum())
    if fit["status"] != "ok":
        return dict(n=0, nr=0, target=n3, target_r=nr, sse=0.0, right_sse=0.0)
    pos = states(fit["theta"], f["t"], fit["k"], fit["gamma"])[:, :3]
    err = pos - f["ref"]
    visible = f["right_seen"] & (pos @ f["right"].R[2] + f["right"].t[2] > 0)
    right = f["right"].project(pos[visible]) - f["right_uv"][visible]
    depth = np.linalg.norm(f["ref"] - f["cam"].center, axis=1)
    ray = (f["ref"] - f["cam"].center) / depth[:, None]
    er = np.sum(err * ray, axis=1)
    return dict(
        n=n3,
        nr=int(visible.sum()),
        target=n3,
        target_r=nr,
        sse=float(np.nansum(err**2)),
        right_sse=float(np.sum(right**2)),
        ray_sse=float(np.nansum(er**2)),
    )


def pool(rows):
    n, nr = sum(r["n"] for r in rows), sum(r["nr"] for r in rows)
    return dict(
        n=n,
        nr=nr,
        trials=sum(r["n"] > 0 for r in rows),
        xyz=float(np.sqrt(sum(r["sse"] for r in rows) / n)) if n else None,
        right=float(np.sqrt(sum(r["right_sse"] for r in rows) / nr)) if nr else None,
    )


def development(raw, out, config):
    old = read_json(ROOT / "results/depth-study/nycu/training.json")["training"]
    ids = config["development_ids"]
    if ids != [f"{i:03}" for i in range(1, 13)]:
        raise ValueError("Development is restricted to 001–012")
    flights = {t: dev_input(raw, t, out / "features-dev", old) for t in ids}
    rows = {}
    for trial, f in flights.items():
        train_set = [v for key, v in flights.items() if key != trial]
        prior = train(train_set, config)
        methods = {}
        for m in config["candidates"]:
            fit = fit_flight(f, m, prior, config)
            methods[m] = dict(fit=fit, score=evaluate(f, fit))
        rows[trial] = dict(prior=prior, methods=methods)
        print("Development", trial, flush=True)
    pooled = {
        m: pool([r["methods"][m]["score"] for r in rows.values()])
        for m in config["candidates"]
    }
    write_json(
        out / "development.json",
        dict(config_sha=digest(config), ids=ids, flights=rows, pooled=pooled),
    )
    write_json(out / "priors.json", train(list(flights.values()), config))
    print(pooled, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=RAW / "vicon_dataset")
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    development(args.raw, args.out, read_json(DEV))
