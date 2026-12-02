"""Fresh complete cold audit after native-refinement recovery; v1 archive stays intact."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.bvp_rally_v2 import fit_bvp_rally
from badminton.depth2_cases import ROOT
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest
from scripts.depth4_pixel_audit import bounded_direction
from scripts.depth7_sparse_view import metrics
from scripts.depth9_pixel_audit import case_for


CONFIG = ROOT/"configs/depth9/pixel-audit.json"
OUT = ROOT/"results/depth9/pixel-audit-v2"


def predict(seed, delta):
    case = case_for(seed)
    uv = case.observations.uv.copy()
    uv[case.fit_mask] += delta
    audit = {}
    fit = fit_bvp_rally(case.camera, replace(case.observations, uv=uv), case.fit_mask,
                        native_backend=True, audit=audit)
    return fit.predict(case.score_time)[0], audit["native_endpoint_recoveries"]


def column(job):
    seed, index, step, modulus = job
    case = case_for(seed)
    with threadpool_limits(limits=1):
        delta = np.zeros((int(case.fit_mask.sum()), 2))
        delta.ravel()[index] = step
        recoveries = []
        def evaluate(change):
            values, detail = predict(seed, change)
            if detail:
                recoveries.append(dict(pixel_delta=float(change.ravel()[index]), detail=detail))
            return values
        try:
            plus, minus = evaluate(delta), evaluate(-delta)
            derivative = (plus-minus).ravel()/(2*step)
            if not np.isfinite(derivative).all():
                return None, dict(column=index, error="nonfinite derivative from missing predictions"), recoveries
            check = None
            if index % modulus == 0:
                half = (evaluate(delta/2)-evaluate(-delta/2)).ravel()/step
                check = dict(column=index, halving_relative_change=float(np.linalg.norm(derivative-half)/max(np.linalg.norm(half), 1e-15)))
            return derivative, check, recoveries
        except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            return None, dict(column=index, error=str(exc)), recoveries


def finite(job):
    seed, direction, amplitude, sign, nominal = job
    case = case_for(seed)
    with threadpool_limits(limits=1):
        delta = sign*amplitude*np.array(direction)
        assert np.linalg.norm(delta, axis=1).max() <= amplitude+1e-9
        try:
            prediction, recoveries = predict(seed, delta)
            error = None
        except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            prediction = np.full_like(nominal, np.nan)
            error, recoveries = str(exc), []
        good = np.isfinite(prediction).all(axis=1)&np.isfinite(nominal).all(axis=1)
        difference = prediction[good]-nominal[good]
        ray = case.true_states[good, :3]-case.true_camera.center
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        radial = np.sum(difference*ray, axis=1)
        transverse = difference-radial[:, None]*ray
        result = dict(seed=seed, amplitude_px=amplitude, sign=sign, error=error,
            paired_available=int(good.sum()), maximum_input_pixel_change=float(np.linalg.norm(delta, axis=1).max()),
            path_change_m=float(np.linalg.norm(difference)/np.sqrt(good.sum())) if good.any() else None,
            maximum_point_change_m=float(np.linalg.norm(difference, axis=1).max()) if good.any() else None,
            los_change_m=float(np.sqrt(np.mean(radial**2))) if good.any() else None,
            transverse_change_m=float(np.linalg.norm(transverse)/np.sqrt(good.sum())) if good.any() else None,
            native_endpoint_recoveries=recoveries, **metrics(prediction, case))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    assert 1 <= args.workers <= 2
    seed = 87018
    cfg = read(CONFIG)
    files = ["scripts/depth9_bvp_v2_audit.py", "badminton/bvp_rally_v2.py", "scripts/depth9_pixel_audit.py",
        "configs/depth9/pixel-audit.json", "badminton/bvp_rally.py", "badminton/bvp_flight.py",
        "badminton/bvp_flight_native.py", "badminton/bvp_native.cpp", "badminton/depth2_rally.py",
        "badminton/rally.py", "badminton/depth2_cases.py"]
    before = {p:source_digest(ROOT/p) for p in files}
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, threadpool_limits(limits=1):
        case = case_for(seed)
        n = int(case.fit_mask.sum())
        nominal, nominal_recovery = predict(seed, np.zeros((n, 2)))
        assert np.isfinite(nominal).all()
        columns = list(pool.map(column, [(seed, j, cfg["finite_difference_step_px"], cfg["halving_modulus"]) for j in range(2*n)]))
        failures = [audit for derivative, audit, _ in columns if derivative is None]
        checks = [audit for derivative, audit, _ in columns if derivative is not None and audit is not None]
        recoveries = [dict(column=j, evaluations=detail) for j, (_, _, detail) in enumerate(columns) if detail]
        result = dict(seed=seed, scenario=cfg["scenario"], failures=failures, checks=checks,
            nominal=metrics(nominal, case), source_hashes=before, version="v2_native_refinement_recovery",
            numerical_backend="Native batch RK4; bit-identical to NumPy on the preceding verification inputs",
            nominal_recoveries=nominal_recovery, column_recoveries=recoveries,
            prior_failure_preserved="results/depth9/pixel-audit/87018.json")
        if failures:
            result.update(status="derivative_incomplete", records=[])
        else:
            jac = np.column_stack([d for d, _, _ in columns])
            direction, detail = bounded_direction(jac/np.sqrt(len(nominal)), n)
            records = list(pool.map(finite, [(seed, direction.tolist(), amp, sign, nominal)
                for amp in cfg["amplitudes_px"] for sign in cfg["signs"]]))
            archive = OUT/f"{seed}-jacobian.npz"
            np.savez_compressed(archive, jacobian=jac, nominal=nominal, direction=direction,
                                times_s=case.score_time, input_indices=np.flatnonzero(case.fit_mask))
            result.update(status="ok", direction=direction.tolist(), diagnostics=detail, records=records,
                          jacobian_sha256=sha256(archive.read_bytes()).hexdigest())
            print(seed, "v2 strong 3 px", max(r["path_change_m"] for r in records if r["amplitude_px"] == 3 and r["path_change_m"] is not None), flush=True)
        assert before == {p:source_digest(ROOT/p) for p in files}
        write_json(OUT/f"{seed}.json", result)


if __name__ == "__main__":
    main()
