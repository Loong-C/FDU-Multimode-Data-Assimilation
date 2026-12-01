"""Fit the same trajectory with final height as a directly bounded parameter, assessed by held-out date."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import numpy as np
from scipy.optimize import least_squares

from badminton.inverse import _seeds
from badminton.posterior import local_curvature
from scripts.depth2_nycu_external import (
    CourtModel,
    MODELS,
    OUT,
    PEOPLE,
    RAW,
    fit,
    get_reference,
    read_json,
    train_for_date,
    write_json,
)
from scripts.depth2_nycu_field import score_field
from scripts.depth2_nycu_develop import pool


EXTRA = (
    "fixed",
    "power",
    "robust",
    "foot_lag",
    "wrist_lag",
    "robust_foot_lag",
    "robust_wrist_lag",
    "robust_terminal",
    "robust_foot_lag_terminal",
    "robust_wrist_lag_terminal",
)


def fit_endpoint(f, people, prior, method):
    model = CourtModel(f, people, prior, method)
    lower, upper = model.lower.copy(), model.upper.copy()
    width = len(lower)
    # Final height only enforces nonpenetration. Initial height keeps its original domain and Gaussian prior.
    lower[2], upper[2] = 0.0, 30.0

    def decode(q):
        x = q.copy()
        theta, k = model.unpack(x)
        dz = model._states(*theta[3:], k)[model.indices[-1], 2]
        x[2] = q[2] - dz
        return x

    def residual(q):
        x = decode(q)
        return np.r_[
            model.residual(x),
            min(x[2] - model.lower[2], 0.0) / 0.0001,
            max(x[2] - model.upper[2], 0.0) / 0.0001,
        ]

    options = dict(x_scale=model.std, diff_step=1e-5, ftol=2e-9, xtol=2e-9, gtol=1e-7, max_nfev=500)
    valid = []
    for i, start in enumerate(_seeds(model.camera, model.times, model.uv)):
        x = start if width == 6 else np.r_[start, model.mean[-1] + (i - 1) * model.std[-1]]
        q = x.copy()
        q[2] = np.clip(model.final_height(x), 0.001, upper[2] - 0.001)
        opt = least_squares(residual, q, bounds=(lower, upper), **options)
        x = decode(opt.x)
        prob = model.log_prob(x)
        if opt.success and np.isfinite(prob):
            valid.append((prob, x))
    if not valid:
        return fit(f, people, prior, method)
    x = max(valid, key=lambda p: p[0])[1]
    theta, k = model.unpack(x)
    cov, _, _ = local_curvature(model, x)
    tr = np.eye(width)
    tr[:3, :3] = tr[3:6, 3:6] = model.lab_rotation.T
    return dict(
        status="ok",
        theta=(tr[:6, :6] @ theta).tolist(),
        k=float(k),
        gamma=model.gamma,
        variable_k=width == 7,
        accel_xy=model.physical_accel[:2].tolist(),
        wind_xy=[0.0, 0.0],
        covariance=(tr @ cov @ tr.T).tolist(),
        start_anchor=model.launch[0] if model.launch else None,
    )


def row(job):
    key, g, prior, people = job
    f = get_reference(RAW, key)
    out = {}
    for m in EXTRA:
        result = fit_endpoint(f, people, prior, m)
        out[m] = dict(fit=result, score=score_field(f, result))
    print("end-height coordinates", key, flush=True)
    return key, dict(group=g, methods=out)


def run(workers):
    dev = read_json(OUT / "external-training.json")
    people = read_json(PEOPLE)["trials"]
    priors = {g: train_for_date(dev, people, g) for g in range(3)}
    jobs = [(k, r["group"], priors[r["group"]], people[k]) for k, r in dev.items()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = dict(ex.map(row, jobs))
    pooled = {}
    for g in ["all", 0, 1, 2]:
        eligible = [r for r in rows.values() if g == "all" or r["group"] == g]
        pooled[str(g)] = {m: pool([r["methods"][m]["score"] for r in eligible]) for m in EXTRA}
    write_json(OUT / "external-endpoint-development.json", dict(priors=priors, pooled=pooled, trials=rows))
    print(pooled["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.workers)
