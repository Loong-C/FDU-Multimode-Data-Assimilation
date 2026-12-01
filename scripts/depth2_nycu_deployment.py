"""Left-view deployment. All learned parameters must already be present in the sealed configuration."""

import numpy as np

from scripts.depth2_nycu_develop import fit_flight
from scripts.depth2_nycu_field import fit_field, predict
from scripts.depth2_nycu_landmark import corrected


def fit_method(f, method, trained, cfg):
    if method["kind"] == "baseline":
        return fit_flight(f, "constant", {"k": trained["baseline_k"]}, cfg)
    obs = f
    if "landmark" in method:
        landmark = method["landmark"]
        coef = np.asarray(trained["landmark"][str(landmark["phase"])])
        obs = corrected(f, coef, landmark["phase"], landmark["blend"])
    end = None
    if method.get("end"):
        end = (trained["end_mean"], trained["end_sd"])
    return fit_field(obs, trained["field"], cfg, end=end)


def compare_paths(nominal, alternative, f):
    target = len(f["t"])
    if nominal["status"] != "ok" or alternative["status"] != "ok":
        return dict(target=target, n=0)
    a = predict(nominal, f["t"])[:, :3]
    b = predict(alternative, f["t"])[:, :3]
    d = b - a
    rays = a - f["cam"].center
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    radial = np.sum(d * rays, axis=1)
    squared = np.sum(d**2, axis=1)
    return dict(
        target=target,
        n=len(d),
        sse=float(squared.sum()),
        radial_sse=float(np.square(radial).sum()),
        transverse_sse=float(np.square(d - radial[:, None] * rays).sum()),
        max_m=float(np.sqrt(squared.max())),
        measurement_start_m=float(np.sqrt(squared[0])),
        measurement_end_m=float(np.sqrt(squared[-1])),
    )


def perturb(f, name, amplitude, seed):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=2)
    direction /= np.linalg.norm(direction)
    n = len(f["t"])
    delta = np.zeros((n, 2))
    if name == "independent_jitter":
        delta = rng.normal(size=(n, 2))
        delta /= np.linalg.norm(delta, axis=1, keepdims=True)
    elif name == "whole_translation":
        delta[:] = direction
    elif name == "short_translation":
        delta[f["t"] <= 0.12] = direction
    elif name == "short_block":
        delta[n // 2 : n // 2 + max(3, round(0.12 * 120))] = direction
    else:
        raise ValueError(name)
    return f["uv"] + amplitude * delta
