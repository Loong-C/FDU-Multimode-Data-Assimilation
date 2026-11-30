"""Paired Stage 6.5 stress tests. Run from the repository root with python -m."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import os
from time import perf_counter

import numpy as np

from badminton.camera import look_at_camera
from badminton.flight import DEFAULT_DRAG, simulate
from badminton.forward import virtual_camera
from badminton.observations import ContactWindow, StrokeObservations
from badminton.posterior import fit_map, flight_states
from badminton.reconstruct import ROOT, write_json, write_rows


CONFIG = json.loads((ROOT / "configs/stage65/simulation.json").read_text(encoding="utf-8"))
LAUNCH = json.loads((ROOT / "configs/stage2-shots.json").read_text(encoding="utf-8"))["shots"]
OUT = ROOT / "results/stage65/simulation"
LABELS = ("clear", "trail", "partial")


def noise_scales():
    settings = CONFIG["error_generator"]
    return np.array([settings[k] for k in ("clear_sd_px", "trail_sd_parallel_perp_px", "partial_sd_px")])


@lru_cache(maxsize=1)
def calibrate_covariance():
    """Estimate two-coordinate error scatter in detector-reported local axes."""
    rng = np.random.default_rng(CONFIG["error_generator"]["calibration_seed"])
    return np.array([np.cov((rng.normal(size=(1500, 2)) * sd).T) for sd in noise_scales()])


@lru_cache(maxsize=8)
def reference(shot, k):
    launch = LAUNCH[shot]
    return simulate(launch["position_m"], launch["velocity_m_s"], k=k, dt=.001)


@dataclass
class Case:
    obs: StrokeObservations
    camera: object
    hold: np.ndarray
    feet: tuple
    # The following fields are evaluator-only and never passed into the fit.
    camera_b: object
    uv_b: np.ndarray
    xyz: np.ndarray
    k_true: float
    outside_segment: np.ndarray


def make_case(shot, scenario, seed):
    fps, horizon = CONFIG["fps"], CONFIG["shots"][shot]
    t = np.arange(round(horizon * fps) + 1) / fps
    frames = np.arange(len(t))
    hold = frames % 4 == CONFIG["replicates"].index(seed) % 4
    k = .145 if scenario in ("drag_mismatch", "mixed") else DEFAULT_DRAG
    shift = {"timing_early": .8, "timing_late": -.8, "mixed": .8}.get(scenario, 0.) / fps
    # If the annotated start is early and annotated stop is late, both
    # edge observations belong to adjacent flights. Reverse both for late.
    true_start, true_stop = shift, horizon - shift
    flight = reference(shot, k)
    duration = true_stop - true_start
    if duration > flight.time[-1]:
        raise ValueError("Reference passes the floor before the second contact")
    def position(tau):
        return np.stack([np.interp(tau, flight.time, axis) for axis in flight.position.T], axis=-1)
    xyz = position(np.clip(t-true_start, 0., duration))
    before, after = t < true_start, t > true_stop
    xyz[before] += (t[before]-true_start)[:, None] * [-11., 3., -4.]
    xyz[after] += (t[after]-true_stop)[:, None] * [-16., 4., 6.]

    a = replace(virtual_camera(), focal_px=820.)
    b = look_at_camera((3, 18, 8), (0, 0, 3), 800, (1280, 720))
    clean = a.project(xyz)
    streams = [np.random.default_rng(seq) for seq in
               np.random.SeedSequence([seed, list(LAUNCH).index(shot)]).spawn(6)]
    a_noise, b_noise, foot_noise, quality_rng, outlier_rng, gap_rng = streams
    errors = a_noise.normal(size=clean.shape)
    R = None
    if scenario in ("quality", "mixed"):
        # The simulated detector reports a quality class and trail orientation.
        # The reconstruction accesses only those metadata and a separate calibration.
        labels = quality_rng.choice(len(LABELS), len(t), p=[.55, .30, .15])
        angle = quality_rng.uniform(-np.pi, np.pi, size=len(t))
        cs, sn = np.cos(angle), np.sin(angle)
        rot = np.stack([cs, -sn, sn, cs], axis=-1).reshape(-1, 2, 2)
        errors = np.einsum("nij,nj->ni", rot, errors * noise_scales()[labels])
        R = rot @ calibrate_covariance()[labels] @ rot.transpose(0, 2, 1)
    else:
        errors *= 2.5
    uv = clean + errors
    if scenario in ("outliers", "mixed"):
        bad = outlier_rng.choice(len(t), max(2, round(.13*len(t))), replace=False)
        angle = outlier_rng.uniform(-np.pi, np.pi, len(bad))
        uv[bad] += np.stack([np.cos(angle), np.sin(angle)], axis=1) * 40.
    uv_b = b.project(xyz) + b_noise.normal(size=uv.shape)
    if any(np.any((pixels < 0) | (pixels >= cam.image_size)) for cam, pixels in ((a, uv), (b, uv_b))):
        raise ValueError("Simulated sensor does not frame the evaluation set")
    if scenario in ("gap", "mixed"):
        mask = ((frames >= len(t)//3) & (frames < len(t)//3 + len(t)//4)) | (gap_rng.random(len(t)) < .18)
        uv[mask & ~hold] = np.nan
    feet = position([0., duration])[:, :2] + foot_noise.normal(size=(2, 2))
    start, stop = [ContactWindow.from_frames(v, 1., fps, "simulated event") for v in (0., horizon)]
    obs = StrokeObservations(t, uv, start, stop, source="simulated detector", covariance_px2=R)
    return Case(obs, a, hold, feet, b, uv_b, xyz, k, before | after)


def make_model(case, variant):
    obs = case.obs
    if variant != "combined_quality":
        obs = StrokeObservations(obs.times_s, obs.uv, obs.start, obs.stop, source=obs.source)
    return obs.fit_model(case.camera, ~case.hold, boundary=variant in ("boundary", "combined", "combined_quality"),
                         robust=variant in ("robust", "combined", "combined_quality"),
                         player=case.feet[0], receiver=case.feet[1], fixed_k=DEFAULT_DRAG, sigma_px=2.5)


def midpoint_interval(fit, case, xyz):
    """Pointwise delta-method 90% intervals, conditional on camera, clock and k."""
    mid = len(xyz)//2
    t = [case.obs.times_s[mid]]
    steps = np.maximum(np.abs(fit.x), 1.) * 2e-5
    columns = []
    for delta, step in zip(np.diag(steps), steps):
        plus = flight_states(fit.x + delta, t, DEFAULT_DRAG)[0, :3]
        minus = flight_states(fit.x - delta, t, DEFAULT_DRAG)[0, :3]
        columns.append((plus-minus)/(2*step))
    jac = np.column_stack(columns)
    radius = 1.644853626951 * np.sqrt(np.diag(jac @ fit.cov @ jac.T))
    covered = np.abs(xyz[mid] - case.xyz[mid]) <= radius
    return int(covered.sum()), float(2*radius.mean())


def evaluate(shot_scenario_seed):
    shot, scenario, seed = shot_scenario_seed
    case = make_case(shot, scenario, seed)
    variants = list(CONFIG["models"])
    if scenario in ("quality", "mixed"):
        variants.append("combined_quality")
    rows = []
    for variant in variants:
        mask = case.hold
        row = dict(shot=shot, scenario=scenario, seed=seed, variant=variant, n_grid=len(mask),
                   n_hold=int(mask.sum()), n_missing=int(np.isnan(case.obs.uv[:, 0]).sum()),
                   n_adjacent=int(case.outside_segment.sum()), k_true=case.k_true, n_used=None,
                   a_sse=None, b_sse=None, xyz_sse=None, min_z=None, midpoint_covered_axes=None,
                   mean_midpoint_width90_m=None, params=None, error=None)
        tic = perf_counter()
        try:
            model = make_model(case, variant)
            fit = fit_map(model, max_nfev=1500)
            xyz = flight_states(fit.x, case.obs.times_s, DEFAULT_DRAG)[:, :3]
            da = case.camera.project(xyz[mask]) - case.obs.uv[mask]
            db = case.camera_b.project(xyz) - case.uv_b
            covered, width = midpoint_interval(fit, case, xyz)
            row.update(n_used=len(model.times), a_sse=float(np.sum(da**2)), b_sse=float(np.sum(db**2)),
                       xyz_sse=float(np.sum((xyz-case.xyz)**2)), min_z=float(xyz[:, 2].min()),
                       midpoint_covered_axes=covered, mean_midpoint_width90_m=width,
                       params=" ".join(map(str, fit.x)))
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            row["error"] = str(exc)
        row["seconds"] = perf_counter() - tic
        rows.append(row)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    failed = set()
    for row in rows:
        groups[row["scenario"], row["variant"]].append(row)
        if row["error"]:
            failed.add((row["shot"], row["scenario"], row["seed"]))
    summary = []
    for (scenario, variant), attempted in groups.items():
        common = [r for r in attempted if (r["shot"], scenario, r["seed"]) not in failed]
        metrics = {key: None for key in ("a_holdout_px", "b_px", "xyz_m")}
        if common:
            for key, sse, count in (("a_holdout_px", "a_sse", "n_hold"), ("b_px", "b_sse", "n_grid"),
                                    ("xyz_m", "xyz_sse", "n_grid")):
                metrics[key] = float(np.sqrt(sum(r[sse] for r in common)/sum(r[count] for r in common)))
        summary.append(dict(scenario=scenario, variant=variant, attempted=len(attempted),
                            failed=sum(bool(r["error"]) for r in attempted), common_scored=len(common),
                            midpoint_axes_covered=sum(r["midpoint_covered_axes"] for r in common),
                            midpoint_axes_total=3*len(common),
                            median_seconds=float(np.median([r["seconds"] for r in attempted])), **metrics))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    jobs = [(shot, scenario, seed) for shot in CONFIG["shots"] for scenario in CONFIG["scenarios"]
            for seed in CONFIG["replicates"]]
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for group in pool.map(evaluate, jobs) for row in group]
    write_rows(OUT / "fits.csv", rows)
    write_rows(OUT / "summary.csv", summarize(rows))
    write_json(OUT / "calibration.json", dict(seed=CONFIG["error_generator"]["calibration_seed"],
               residuals_per_class=1500, axes="detector local; rotated back to pixels per frame",
               synthetic_only=True, scatter_px2=dict(zip(LABELS, calibrate_covariance().tolist()))))


if __name__ == "__main__":
    main()
