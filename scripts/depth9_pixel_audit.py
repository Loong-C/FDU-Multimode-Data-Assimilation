"""Cold-estimator bounded-pixel audit of the BVP parameterization."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.bvp_rally import fit_bvp_rally
from badminton.depth2_cases import ROOT, create_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest
from scripts.depth4_pixel_audit import bounded_direction
from scripts.depth7_sparse_view import metrics


CONFIG = ROOT/"configs/depth9/pixel-audit.json"
OUT = ROOT/"results/depth9/pixel-audit"


@lru_cache(maxsize=3)
def case_for(seed):
    assert seed in read(CONFIG)["seeds"]
    return create_case(seed, "manual_clean")


def predict(seed, delta):
    case = case_for(seed)
    uv = case.observations.uv.copy()
    uv[case.fit_mask] += delta
    fit = fit_bvp_rally(case.camera, replace(case.observations, uv=uv), case.fit_mask)
    return fit.predict(case.score_time)[0]


def column(job):
    seed, index, step, modulus = job
    case = case_for(seed)
    with threadpool_limits(limits=1):
        delta = np.zeros((int(case.fit_mask.sum()), 2))
        delta.ravel()[index] = step
        try:
            plus, minus = predict(seed, delta), predict(seed, -delta)
            derivative = (plus-minus).ravel()/(2*step)
            if not np.isfinite(derivative).all():
                return None, dict(column=index, error="nonfinite derivative from missing predictions")
            check = None
            if index % modulus == 0:
                half = (predict(seed, delta/2)-predict(seed, -delta/2)).ravel()/step
                check = dict(column=index, halving_relative_change=float(np.linalg.norm(derivative-half)/max(np.linalg.norm(half), 1e-15)))
            return derivative, check
        except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            return None, dict(column=index, error=str(exc))


def finite(job):
    seed, direction, amplitude, sign, nominal = job
    case = case_for(seed)
    with threadpool_limits(limits=1):
        delta = sign*amplitude*np.array(direction)
        assert np.linalg.norm(delta, axis=1).max() <= amplitude+1e-9
        try:
            prediction = predict(seed, delta)
            error = None
        except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            prediction = np.full_like(nominal, np.nan)
            error = str(exc)
        good = np.isfinite(prediction).all(axis=1)&np.isfinite(nominal).all(axis=1)
        difference = prediction[good]-nominal[good]
        ray = case.true_states[good, :3]-case.true_camera.center
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        radial = np.sum(difference*ray, axis=1)
        transverse = difference-radial[:, None]*ray
        result = dict(seed=seed, amplitude_px=amplitude, sign=sign, error=error, paired_available=int(good.sum()),
            maximum_input_pixel_change=float(np.linalg.norm(delta, axis=1).max()),
            path_change_m=float(np.linalg.norm(difference)/np.sqrt(good.sum())) if good.any() else None,
            maximum_point_change_m=float(np.linalg.norm(difference, axis=1).max()) if good.any() else None,
            los_change_m=float(np.sqrt(np.mean(radial**2))) if good.any() else None,
            transverse_change_m=float(np.linalg.norm(transverse)/np.sqrt(good.sum())) if good.any() else None,
            **metrics(prediction, case))
        result["prediction_m"] = [[float(v) if np.isfinite(v) else None for v in p] for p in prediction]
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = read(CONFIG)
    files = ["configs/depth9/pixel-audit.json", "scripts/depth9_pixel_audit.py", "badminton/bvp_rally.py",
             "badminton/bvp_flight.py", "badminton/depth2_rally.py", "badminton/rally.py", "badminton/depth2_cases.py"]
    before = {s:source_digest(ROOT/s) for s in files}
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, threadpool_limits(limits=1):
        for seed in cfg["seeds"]:
            path = OUT/f"{seed}.json"
            if args.resume and path.exists():
                assert read(path)["source_hashes"] == before, "Refuse mixed numerical versions"
                continue
            case = case_for(seed)
            n = int(case.fit_mask.sum())
            nominal = predict(seed, np.zeros((n, 2)))
            assert np.isfinite(nominal).all(), "Nominal BVP lost predictions"
            columns = list(pool.map(column, [(seed, j, cfg["finite_difference_step_px"], cfg["halving_modulus"]) for j in range(2*n)]))
            failures = [audit for derivative, audit in columns if derivative is None]
            checks = [audit for derivative, audit in columns if derivative is not None and audit is not None]
            result = dict(seed=seed, scenario=cfg["scenario"], failures=failures, checks=checks,
                          nominal=metrics(nominal, case), source_hashes=before)
            if failures:
                result.update(status="derivative_incomplete", records=[])
            else:
                jac = np.column_stack([d for d, _ in columns])
                direction, detail = bounded_direction(jac/np.sqrt(len(nominal)), n)
                records = list(pool.map(finite, [(seed, direction.tolist(), amp, sign, nominal)
                    for amp in cfg["amplitudes_px"] for sign in cfg["signs"]]))
                archive = OUT/f"{seed}-jacobian.npz"
                np.savez_compressed(archive, jacobian=jac, nominal=nominal, direction=direction,
                                    times_s=case.score_time, input_indices=np.flatnonzero(case.fit_mask))
                result.update(status="ok", direction=direction.tolist(), diagnostics=detail, records=records,
                              jacobian_sha256=sha256(archive.read_bytes()).hexdigest())
                print(seed, "strong 3 px", max(r["path_change_m"] for r in records if r["amplitude_px"] == 3 and r["path_change_m"] is not None), flush=True)
            assert before == {s:source_digest(ROOT/s) for s in files}, "Source changed during experiment"
            write_json(path, result)


if __name__ == "__main__":
    main()
