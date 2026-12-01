"""Independent raw-pixel refits and a numerical dual certificate for the archived local FD map.

For A = J / sqrt(number of scored positions) and H = A.T @ A, any nonnegative
lambda with diag(lambda_i I_2) - H positive semidefinite gives
    ||A v||² <= sum(lambda_i ||v_i||²) <= sum(lambda_i)
on the product of unit Euclidean balls. This holds for every v, irrespective of
how its initial candidate was obtained. It applies to the stored linear map.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT, create_case
from badminton.depth2_rally import fit_depth2_rally
from badminton.flight import DEFAULT_DRAG
from badminton.rally import fit_rally
from badminton.reconstruct import write_json

OUT = ROOT / "results/depth4/pixel-audit"
METHODS = ("baseline", "feet_posture_white")
SEEDS = (87001, 87012, 87018)


def read(file):
    return json.loads((OUT / file).read_text(encoding="utf8"))


def local_bound(jac, direction):
    n = jac.shape[0] // 3
    a = jac / np.sqrt(n)
    h = a.T @ a
    u = direction.flatten()
    blocks = len(direction)
    primal = np.linalg.norm(a @ u)
    multipliers = np.linalg.norm((h @ u).reshape(blocks, 2), axis=1)
    d = np.diag(np.repeat(multipliers, 2)) - h
    eig = np.linalg.eigvalsh(d)
    min_eigenvalue = float(eig[0])
    rounding = 128 * np.finfo(float).eps * d.shape[0] * max(1.0, np.max(abs(eig)))
    shift = max(0.0, -min_eigenvalue) + rounding
    pd = d + np.eye(d.shape[0]) * shift
    factor = np.linalg.cholesky(pd)
    dual = float(np.sqrt(np.sum(multipliers + shift)))
    assert 0.0 <= dual - primal < 1e-7
    singular = np.linalg.svd(a, compute_uv=False)[0]
    global_l2_upper = np.sqrt(blocks) * singular
    column_upper = sum(np.linalg.norm(a[:, 2 * j : 2 * j + 2], 2) for j in range(blocks))
    return dict(
        primal_m_per_px=primal,
        dual_m_per_px=dual,
        dual_gap_m_per_px=dual - primal,
        original_min_eigenvalue_m2_px2=min_eigenvalue,
        safety_shift_m2_px2=shift,
        roundoff_padding_m2_px2=rounding,
        cholesky_residual_2norm_m2_px2=float(np.linalg.norm(pd - factor @ factor.T, 2)),
        spectral_upper_m_per_px=global_l2_upper,
        block_sum_upper_m_per_px=column_upper,
        range_lambda_m2_px2=[min(multipliers), max(multipliers)],
    )


def cold(observed, method, uv):
    o = replace(observed.observations, uv=uv)
    if method == "baseline":
        f = fit_rally(
            observed.camera,
            o,
            observed.fit_mask,
            estimate_times=True,
            fixed_k=DEFAULT_DRAG,
            use_terminal=False,
        )
    else:
        f = fit_depth2_rally(observed.camera, o, observed.fit_mask, fixed_k=DEFAULT_DRAG, method=method)
    return f.predict(observed.score_time)[0]


def verify_source(job):
    seed, source, expected, summary = job
    with threadpool_limits(limits=1):
        simulation = create_case(seed, "manual_clean")
        # Strip the simulator truth, contact states, seed and scoring owner before calling any estimator.
        obs = SimpleNamespace(
            camera=simulation.camera,
            observations=simulation.observations,
            fit_mask=simulation.fit_mask,
            score_time=simulation.score_time,
        )
        del simulation
        raw = np.array(obs.observations.uv, copy=True)
        name = f"jacobian-{seed}-{source}.npz"
        file = OUT / name
        with np.load(file) as z:
            j = z["jacobian_m_per_px"]
            ix = z["observed_indices"]
            direction = z["direction_px"]
            archived = z["nominal_prediction_m"]
            np.testing.assert_array_equal(z["score_time_s"], obs.score_time)
        np.testing.assert_array_equal(ix, np.flatnonzero(obs.fit_mask))
        assert j.shape == (3 * len(obs.score_time), 2 * len(ix))
        assert np.isfinite(raw[ix]).all()
        np.testing.assert_array_equal(direction[~obs.fit_mask], 0.0)
        np.testing.assert_array_equal(direction, summary["direction"])
        norms = np.linalg.norm(direction[ix], axis=1)
        np.testing.assert_allclose(norms, 1.0, rtol=0, atol=3e-15)
        proof = local_bound(j, direction[ix])
        np.testing.assert_allclose(
            [
                proof["primal_m_per_px"],
                proof["spectral_upper_m_per_px"],
                proof["block_sum_upper_m_per_px"],
            ],
            [
                summary["searched_local_gain_m_per_px"],
                summary["spectral_upper_bound_m_per_px"],
                summary["block_sum_upper_bound_m_per_px"],
            ],
            rtol=1e-12,
        )
        a = j / np.sqrt(len(obs.score_time))
        svd_unit = np.linalg.svd(a, full_matrices=False)[2][0].reshape(-1, 2)
        svd_unit /= np.linalg.norm(svd_unit, axis=1).max()
        old_file = ROOT / "results/depth2/simulation/weak-pixels-posture/directions.json"
        previous_dirs = json.loads(old_file.read_text(encoding="utf8"))
        previous_record = next(
            v for v in previous_dirs if v["seed"] == seed and v["scenario"] == "manual_clean"
        )
        legacy = np.asarray(previous_record["pixel_direction"])[ix]
        same_matrix = {}
        for label, v in (
            ("archived_old_gauss_newton_svd", legacy),
            ("current_fd_svd_scaled_to_max_point_one", svd_unit),
            ("current_per_point_product_of_balls", direction[ix]),
        ):
            same_matrix[label] = dict(
                local_gain_m_per_px=float(np.linalg.norm(a @ v.ravel())),
                input_max_per_point_px=float(np.linalg.norm(v, axis=1).max()),
                input_rms_per_point_px=float(np.linalg.norm(v) / np.sqrt(len(ix))),
            )
        nominal = {m: cold(obs, m, raw.copy()) for m in METHODS}
        np.testing.assert_allclose(nominal[source], archived, rtol=2e-7, atol=2e-8)
        cols = {}
        for col in (2, 39, 64):
            h = 0.025
            ds = np.zeros_like(raw)
            ds[ix[col // 2], col % 2] = h
            fd = (cold(obs, source, raw + ds) - cold(obs, source, raw - ds)).ravel() / (2 * h)
            denom = np.linalg.norm(fd)
            cols[str(col)] = dict(
                input_index=int(ix[col // 2]),
                axis="uv"[col % 2],
                step_px=h,
                relative_l2_difference=float(np.linalg.norm(fd - j[:, col]) / max(denom, 1e-15)),
                absolute_rms_difference_m_per_px=float(
                    np.linalg.norm(fd - j[:, col]) / np.sqrt(len(obs.score_time))
                ),
            )
        directional = []
        linear = (j @ direction[ix].ravel()).reshape(-1, 3)
        previous = None
        for step in (0.05, 0.025):
            plus = cold(obs, source, raw + step * direction)
            minus = cold(obs, source, raw - step * direction)
            deriv = (plus - minus) / (2 * step)
            assert np.isfinite(deriv).all()
            relative = np.linalg.norm(deriv - linear) / np.linalg.norm(deriv)
            directional.append(
                dict(
                    step_px=step,
                    central_gain_m_per_px=np.linalg.norm(deriv) / np.sqrt(len(deriv)),
                    fd_vs_stored_jacobian_vector_relative_l2=relative,
                    fd_vs_stored_jacobian_vector_rms_m_per_px=np.linalg.norm(deriv - linear)
                    / np.sqrt(len(deriv)),
                    change_from_previous_step_relative_l2=(
                        np.linalg.norm(deriv - previous) / np.linalg.norm(deriv)
                        if previous is not None
                        else None
                    ),
                )
            )
            previous = deriv
        replay = []
        scoring_reference = None
        for amp in (1, 2, 3):
            for sign in (-1, 1):
                changed = raw.copy()
                for i in ix:
                    # Assign each coordinate from the original observation. Reuse no shifted buffer.
                    changed[i, 0] = raw[i, 0] + sign * amp * direction[i, 0]
                    changed[i, 1] = raw[i, 1] + sign * amp * direction[i, 1]
                actual = changed[ix] - raw[ix]
                radii = np.linalg.norm(actual, axis=1)
                np.testing.assert_allclose(radii, amp, rtol=0, atol=3e-13)
                np.testing.assert_array_equal(changed[~obs.fit_mask], raw[~obs.fit_mask])
                fitted = {m: cold(obs, m, changed.copy()) for m in METHODS}
                common = np.logical_and.reduce(
                    [np.isfinite(x).all(1) for x in (*nominal.values(), *fitted.values())]
                )
                if scoring_reference is None:
                    # Obtain reference values for score checks after the cold estimator calls.
                    ref = create_case(seed, "manual_clean")
                    truth = ref.true_states[:, :3]
                    ray = truth - ref.true_camera.center
                    scoring_reference = truth, ray / np.linalg.norm(ray, axis=1)[:, None]
                truth, ray = scoring_reference
                for m in METHODS:
                    saved = expected[m, amp, sign]
                    assert int(common.sum()) == saved["common"]
                    np.testing.assert_array_equal(
                        np.isfinite(fitted[m]), np.isfinite(np.array(saved["prediction_m"], float))
                    )
                    residual = fitted[m][common] - nominal[m][common]
                    rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
                    discrepancy = float(
                        np.nanmax(abs(np.asarray(saved["prediction_m"], float) - fitted[m]))
                    )
                    radial = np.sum(residual * ray[common], axis=1)
                    transverse = residual - radial[:, None] * ray[common]
                    independently_scored = np.array(
                        [
                            np.sqrt(np.mean(radial**2)),
                            np.sqrt(np.mean(np.sum(transverse**2, axis=1))),
                            np.sqrt(np.mean(np.sum((nominal[m][common] - truth[common]) ** 2, axis=1))),
                            np.sqrt(np.mean(np.sum((fitted[m][common] - truth[common]) ** 2, axis=1))),
                        ]
                    )
                    archived_scores = [
                        saved[k]
                        for k in (
                            "radial_change_rms_m",
                            "transverse_change_rms_m",
                            "nominal_truth_rmse_m",
                            "changed_truth_rmse_m",
                        )
                    ]
                    score_error = float(np.max(abs(independently_scored - archived_scores)))
                    assert score_error < 2e-6
                    np.testing.assert_allclose(rms, saved["path_change_rms_m"], rtol=2e-7, atol=2e-8)
                    assert discrepancy < 2e-6
                    replay.append(
                        dict(
                            target=m,
                            amplitude_px=amp,
                            sign=sign,
                            common=int(common.sum()),
                            path_change_rms_m=rms,
                            published_rms_m=saved["path_change_rms_m"],
                            absolute_rms_difference_m=abs(rms - saved["path_change_rms_m"]),
                            max_abs_radial_transverse_and_truth_rmse_error_m=score_error,
                            max_abs_coordinate_difference_m=discrepancy,
                            applied_pixel_norm_range=[min(radii), max(radii)],
                            applied_concatenated_l2_px=float(np.linalg.norm(actual)),
                        )
                    )
        np.testing.assert_array_equal(raw, obs.observations.uv)
        return dict(
            seed=seed,
            source=source,
            npz_sha256=sha256(file.read_bytes()).hexdigest(),
            matrix_sha256_le_float64_c_order=sha256(
                np.asarray(j, dtype="<f8").tobytes(order="C")
            ).hexdigest(),
            matrix_shape=list(j.shape),
            planned=len(obs.score_time),
            observed=len(ix),
            unit_pixel_radii=[min(norms), max(norms)],
            norm_of_concatenated_unit_direction=float(np.linalg.norm(direction)),
            linear_certificate=proof,
            independently_differenced_columns=cols,
            directional_finite_differences=directional,
            finite_refits=replay,
            direction_comparison_on_identical_matrix=same_matrix,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    protocol = read("protocol.json")
    assert tuple(protocol["seeds"]) == SEEDS and tuple(protocol["methods"]) == METHODS
    assert protocol["before"] == protocol["after"] and protocol["unchanged_during_run"]
    for name, h in protocol["before"].items():
        source = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        assert sha256(source).hexdigest() == h
    directions = read("directions.json")
    runs = read("runs.json")
    jobs = []
    for seed in SEEDS:
        for method in METHODS:
            records = [r for r in directions if (r["seed"], r["method"]) == (seed, method)]
            assert (
                len(records) == 1
                and records[0]["status"] == "ok"
                and records[0]["finite_difference_step_px"] == protocol["step_px"]
            )
            rows = {
                (r["method"], int(r["amplitude_px"]), r["sign"]): r
                for r in runs
                if r["seed"] == seed and r["direction_source"] == method
            }
            assert len(rows) == 12
            jobs.append((seed, method, rows, records[0]))
    assert len(runs) == 72
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(verify_source, jobs))
    write_json(
        OUT / "independent-audit.json",
        dict(
            scope="Development synthetic scenarios; numerical certificate only for the archived FD matrix on unit per-observation 2D balls.",
            input="Only camera, observations, fit mask and fixed source score times passed to the direct cold estimators. Matrix column 2*j+axis belongs to training frame observed_indices[j].",
            output="RMS per 3D position; divide flattened position norm by sqrt(number of scored times). Refit each amplitude and both signs with both methods.",
            certificate="For H=(J/sqrt(n)).T@(J/sqrt(n)), form lambda_j=norm((Hu)_j). Add a single nonnegative safety shift so diag((lambda_j+shift) I2)-H passes numerical Cholesky. sqrt(sum(lambda_j+shift)) upper-bounds all locally linear unit per-pixel inputs.",
            nonlinear="Finite results are realized examples, not a global upper bound for the nonlinear estimator or a truth-accuracy guarantee.",
            finite_refits=sum(len(r["finite_refits"]) for r in records),
            matrices=records,
        ),
    )
    print(
        "Verified",
        len(records),
        "FD matrices and",
        sum(len(r["finite_refits"]) for r in records),
        "cold finite refits.",
    )


if __name__ == "__main__":
    main()
