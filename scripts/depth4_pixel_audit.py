"""Estimator-specific bounded pixel challenges using cold-refit derivatives.

The challenge is selected without 3D truth, from the derivative of the *whole*
estimator including initialization, noise-mixture weighting and bounded clocks.
Per-frame Euclidean pixel balls are used, not a global L2 input constraint.
Finite perturbations are always evaluated by an independent cold fit. Neither
the local derivative upper bound nor the searched examples certify nonlinear
worst-case stability.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT, create_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator, source_digest


METHODS = ("baseline", "feet_posture_white")


def predict(case, method, delta=None):
    changed = case if delta is None else replace(case, observations=replace(
        case.observations, uv=case.observations.uv + delta))
    fit = fit_estimator(method, changed)
    return fit, fit.predict(case.score_time)[0]


def bounded_direction(matrix, blocks):
    """Search the product of 2D balls, with an independently valid local bound."""
    _, singular, vectors = np.linalg.svd(matrix, full_matrices=False)
    rng = np.random.default_rng(620149)
    starts = [v.reshape(blocks, 2) for v in vectors[:4]]
    starts += [rng.normal(size=(blocks, 2)) for _ in range(8)]
    best = None
    records = []
    for initial in starts:
        value = initial / np.maximum(np.linalg.norm(initial, axis=1)[:, None], 1e-15)
        last = 0.
        for iteration in range(1000):
            output = matrix @ value.ravel()
            gradient = (matrix.T @ output).reshape(blocks, 2)
            update = gradient / np.maximum(np.linalg.norm(gradient, axis=1)[:, None], 1e-15)
            gain = float(np.linalg.norm(matrix @ update.ravel()))
            value = update
            if abs(gain-last) < 1e-12 * max(1., gain):
                break
            last = gain
        records.append(dict(local_gain_m_per_px=gain, iterations=iteration+1))
        if best is None or gain > best[0]:
            best = (gain, value.copy())
    # ||delta||_2 <= sqrt(number of input points) for unit per-point balls.
    spectral = float(singular[0] * np.sqrt(blocks))
    block_sum = float(sum(np.linalg.norm(matrix[:, 2*j:2*j+2], 2) for j in range(blocks)))
    if best[0] > min(spectral, block_sum) + 1e-9:
        raise AssertionError("Searched local response exceeds its mathematical upper bound")
    return best[1], dict(searched_local_gain_m_per_px=best[0],
        local_upper_bound_m_per_px=min(spectral, block_sum),
        spectral_upper_bound_m_per_px=spectral, block_sum_upper_bound_m_per_px=block_sum,
        restarts=records, singular_values_m_per_px=singular.tolist())


def source_direction(job):
    seed, method, step, output = job
    with threadpool_limits(limits=1):
        case = create_case(seed, "manual_clean")
        _, nominal = predict(case, method)
        if not np.isfinite(nominal).all():
            return dict(seed=seed, method=method, status="nominal_incomplete",
                        nominal_available=int(np.isfinite(nominal).all(axis=1).sum()))
        take = np.flatnonzero(case.fit_mask)
        jac = np.empty((nominal.size, 2*len(take)))
        convergence = []
        failures = []
        start = time.perf_counter()
        for column in range(jac.shape[1]):
            index, axis = take[column//2], column % 2
            shift = np.zeros_like(case.observations.uv)
            shift[index, axis] = step
            try:
                _, plus = predict(case, method, shift)
                _, minus = predict(case, method, -shift)
                derivative = (plus-minus).ravel()/(2*step)
                jac[:, column] = derivative
                if not np.isfinite(derivative).all():
                    failures.append(column)
                if column % 17 == 0:
                    _, half_plus = predict(case, method, shift/2)
                    _, half_minus = predict(case, method, -shift/2)
                    half = (half_plus-half_minus).ravel()/step
                    convergence.append(dict(column=column,
                        derivative_norm_m_per_px=float(np.linalg.norm(derivative)/np.sqrt(len(nominal))),
                        halving_rms_difference_m_per_px=float(np.linalg.norm(half-derivative)/np.sqrt(len(nominal))),
                        halving_relative_difference=float(np.linalg.norm(half-derivative)/max(np.linalg.norm(half),1e-15))))
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                jac[:, column] = np.nan
                failures.append(dict(column=column, reason=str(exc)))
        if failures:
            return dict(seed=seed, method=method, status="derivative_incomplete", failures=failures,
                        finite_difference_step_px=step, convergence=convergence)
        normalized = jac/np.sqrt(len(nominal))
        pixel, diagnostics = bounded_direction(normalized, len(take))
        shift = np.zeros_like(case.observations.uv)
        shift[take] = pixel
        Path(output).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(output)/f"jacobian-{seed}-{method}.npz", jacobian_m_per_px=jac,
                            score_time_s=case.score_time, observed_indices=take,
                            nominal_prediction_m=nominal, direction_px=shift)
        return dict(seed=seed, method=method, status="ok", elapsed_s=time.perf_counter()-start,
                    finite_difference_step_px=step, convergence=convergence,
                    observed_count=len(take), nominal_count=len(nominal), direction=shift.tolist(), **diagnostics)


def finite_challenge(job):
    seed, source, direction, methods = job
    with threadpool_limits(limits=1):
        case = create_case(seed, "manual_clean")
        base = {method: predict(case, method) for method in methods}
        rows = []
        changed_direction = np.asarray(direction)
        for amplitude in (1., 2., 3.):
            for sign in (-1., 1.):
                results = {}
                for method in methods:
                    try:
                        results[method] = predict(case, method, sign*amplitude*changed_direction)
                    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                        results[method] = (None, np.full_like(case.true_states[:, :3], np.nan))
                # Truth becomes accessible only in the subsequent scoring operation.
                truth = case.true_states[:, :3]
                ray = truth-case.true_camera.center
                ray /= np.linalg.norm(ray, axis=1)[:, None]
                common = np.logical_and.reduce([np.isfinite(p).all(axis=1) for _, p in
                                                [*base.values(), *results.values()]])
                for method, (fit, prediction) in results.items():
                    original_fit, original = base[method]
                    delta = prediction-original
                    own = np.isfinite(delta).all(axis=1)
                    n = int(common.sum())
                    radial = np.sum(delta[common]*ray[common], axis=1)
                    rows.append(dict(seed=seed, direction_source=source, method=method,
                        amplitude_px=amplitude, sign=int(sign), planned=len(truth), available=int(own.sum()), common=n,
                        maximum_pixel_change_px=float(np.max(np.linalg.norm(amplitude*changed_direction, axis=1))),
                        path_change_rms_m=float(np.linalg.norm(delta[common])/np.sqrt(n)) if n else None,
                        own_path_change_rms_m=float(np.linalg.norm(delta[own])/np.sqrt(own.sum())) if own.any() else None,
                        maximum_point_change_m=float(np.max(np.linalg.norm(delta[own], axis=1))) if own.any() else None,
                        radial_change_rms_m=float(np.linalg.norm(radial)/np.sqrt(n)) if n else None,
                        transverse_change_rms_m=float(np.sqrt(max(0.,np.sum(delta[common]**2)-radial@radial)/n)) if n else None,
                        nominal_truth_rmse_m=float(np.linalg.norm(original[common]-truth[common])/np.sqrt(n)) if n else None,
                        changed_truth_rmse_m=float(np.linalg.norm(prediction[common]-truth[common])/np.sqrt(n)) if n else None,
                        contact_change_m=np.linalg.norm(fit.launches[:, :3]-original_fit.launches[:, :3], axis=1).tolist() if fit else None,
                        prediction_m=prediction.tolist()))
        return rows


def plot(rows, output):
    fig = Figure(figsize=(11, 3.8), layout="constrained")
    seeds = sorted({row["seed"] for row in rows})
    axes = fig.subplots(1, len(seeds), squeeze=False).ravel()
    for ax, seed in zip(axes, seeds):
        for source in METHODS:
            for method in METHODS:
                values = [max(r["path_change_rms_m"] for r in rows if r["seed"] == seed and
                          r["direction_source"] == source and r["method"] == method and r["amplitude_px"] == a)
                          for a in (1, 2, 3)]
                label = ("Old" if method == "baseline" else "New") + ", " + (
                    "old" if source == "baseline" else "new") + " model challenge"
                ax.plot([1, 2, 3], values, "o-" if source == method else "o--", label=label)
        ax.set(title=f"Development rally {seed}", xlabel="Maximum per-point displacement (px)",
               ylabel="Path RMS change (m)", xticks=[1, 2, 3])
        ax.legend(fontsize=7)
    fig.savefig(output/"pixel-challenge.png", dpi=155)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[87001, 87012, 87018])
    parser.add_argument("--step", type=float, default=.1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reuse-directions", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT/"results/depth4/pixel-audit")
    args = parser.parse_args()
    if any(seed < 87001 or seed > 87024 for seed in args.seeds) or args.step <= 0:
        raise ValueError("Only development seeds and positive difference steps are allowed")
    files = ["scripts/depth4_pixel_audit.py", "scripts/depth2_evaluate.py", "badminton/depth2_cases.py",
             "badminton/depth2_rally.py", "badminton/rally.py"]
    before = {f: source_digest(ROOT/f) for f in files}
    args.out.mkdir(parents=True, exist_ok=True)
    if args.reuse_directions:
        import json
        directions = json.loads((args.out/"directions.json").read_text())
    else:
        directions = []
        jobs = [(seed, method, args.step, str(args.out)) for seed in args.seeds for method in METHODS]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(source_direction, jobs):
                directions.append(result)
                write_json(args.out/"directions.json", directions)
                print(result["seed"], result["method"], result["status"],
                      result.get("searched_local_gain_m_per_px"), flush=True)
    jobs = [(r["seed"], r["method"], r["direction"], METHODS) for r in directions if r["status"] == "ok"]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in pool.map(finite_challenge, jobs):
            rows.extend(group)
            write_json(args.out/"runs.json", rows)
    after = {f: source_digest(ROOT/f) for f in files}
    write_json(args.out/"protocol.json", dict(seeds=args.seeds, methods=METHODS, step_px=args.step,
        before=before, after=after, unchanged_during_run=before == after,
        selection="Whole-estimator central differences and 12-start block power iteration; observed inputs only.",
        scoring="Paired native score times; missing points counted. No test data or new hyperparameters.",
        scope="Development diagnostic. Bounds apply only to the local linearized estimator, not finite nonlinear refits."))
    if rows:
        plot(rows, args.out)
        for seed in args.seeds:
            for method in METHODS:
                selected = [r for r in rows if r["seed"] == seed and r["method"] == method and r["amplitude_px"] == 3]
                print(seed, method, "3px", max(r["path_change_rms_m"] for r in selected), flush=True)


if __name__ == "__main__":
    main()
