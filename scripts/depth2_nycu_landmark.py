"""Cross-fit a photometric landmark convention from development stereo and left object patches."""

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from scripts.depth2_nycu_develop import (
    DEV,
    OUT,
    RAW,
    ROOT,
    dev_input,
    pool,
    read_json,
    states,
    train,
    write_json,
)
from scripts.depth2_nycu_field import fit_field, score_field
from scripts.depth2_nycu_skirt import native_centroids


def descriptors(f, phase):
    n = len(f["t"])
    t = f["t"] * 120
    xy = np.column_stack(
        [np.interp(t, t[f["seen"]], f["uv"][f["seen"], j]) for j in range(2)]
    )
    window = min(21, n - (n + 1) % 2)
    vel = savgol_filter(xy, window, 3, deriv=1, axis=0)
    d = vel / np.maximum(np.linalg.norm(vel, axis=1, keepdims=True), 1.0)

    def feature(k):
        vec = np.array([b[k] if b else np.nan for b in f["blobs"]])
        valid = np.isfinite(vec)
        if not valid.any():
            return np.zeros(n)
        vec = np.interp(t, t[valid], vec[valid])
        return np.log(np.maximum(vec, 1.0))

    area = feature("area_px") - 4.5
    shape = feature("large_px") - feature("small_px")
    contrast = feature("contrast") - 4.0
    x = [
        np.ones(n),
        *vel.T / 5.0,
        *d.T,
        area,
        shape,
        contrast,
        *(d * area[:, None]).T,
        *(d * shape[:, None]).T,
    ]
    if phase:
        x.extend(np.polynomial.legendre.legvander(2 * t / t[-1] - 1, 3)[:, 1:].T)
    return np.column_stack(x)


def landmark_train(flights, phase):
    design, target = [], []
    for f in flights:
        a = descriptors(f, phase)
        obs = native_centroids(f)
        ok = np.isfinite(obs).all(axis=1)
        true = f["cam"].project(states(f["theta"], f["t"], f["k"])[:, :3])
        design.append(a[ok])
        target.append((true - obs)[ok])
    x, y = np.vstack(design), np.vstack(target)
    out = []
    for j in range(2):
        # A 2px coefficient prior for standardized features restricts correlations of speed and apparent shape.
        fun = lambda c: np.r_[(x @ c - y[:, j]) / 1.5, c / 2.0]
        opt = least_squares(fun, np.zeros(x.shape[1]), loss="soft_l1")
        out.append(opt.x)
    return np.array(out).T


def corrected(f, coef, phase, alpha):
    raw = native_centroids(f)
    valid = np.isfinite(raw).all(axis=1)
    adjusted = f["uv"].copy()
    corrected_raw = raw[valid] + descriptors(f, phase)[valid] @ coef
    adjusted[valid] += alpha * (corrected_raw - adjusted[valid])
    return dict(f, uv=adjusted, rect=f["cam"].rectify(adjusted[f["seen"]]))


def main():
    cfg = read_json(DEV)
    old = read_json(ROOT / "results/depth-study/nycu/training.json")["training"]
    fs = {
        k: dev_input(RAW / "vicon_dataset", k, OUT / "features-dev", old)
        for k in cfg["development_ids"]
    }
    fields = read_json(OUT / "field-development.json")
    rows = {}
    for key, f in fs.items():
        rest = [v for k, v in fs.items() if k != key]
        prior = train(rest, cfg)
        fold = {}
        for phase in (False, True):
            coef = landmark_train(rest, phase)
            for alpha in (0.25, 0.5, 1.0):
                obs = corrected(f, coef, phase, alpha)
                for physical in ("constant", "field", "field_end"):
                    field = (
                        fields["folds"][key]["priors"]["accel_xy"]
                        if "field" in physical
                        else dict(
                            k=prior["k"],
                            wind_xy=[0.0, 0.0],
                            accel_xy=[0.0, 0.0],
                            gamma=0.0,
                        )
                    )
                    fit = fit_field(
                        obs,
                        field,
                        cfg,
                        end=(
                            (prior["end_mean"], prior["end_sd"])
                            if "end" in physical
                            else None
                        ),
                    )
                    name = f"{'phase' if phase else 'kinematic'}_{alpha}_{physical}"
                    fold[name] = dict(fit=fit, score=score_field(f, fit))
        rows[key] = fold
        print(key, flush=True)
    pooled = {m: pool([r[m]["score"] for r in rows.values()]) for m in rows[key]}
    write_json(
        OUT / "landmark-development.json",
        dict(
            pooled=pooled,
            folds=rows,
            coefficients={
                str(p): landmark_train(list(fs.values()), p).tolist()
                for p in (False, True)
            },
        ),
    )
    print(pooled)


if __name__ == "__main__":
    main()
