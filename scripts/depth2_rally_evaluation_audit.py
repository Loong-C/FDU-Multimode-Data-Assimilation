"""Independent development-only checks of the sealed simulation and spatial-oracle scoring."""

from collections import Counter, defaultdict
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT, create_case
from badminton.flight import DEFAULT_DRAG
from badminton.rally import _RallyProblem
from badminton.reconstruct import write_json
from scripts import depth2_anchor_challenge as anchor
from scripts.depth2_decide import conformal_radius, interval_coverage, paired_interval
from scripts.depth2_evaluate import read
from scripts.depth2_stability import summarize as summarize_stability


DEV = ROOT / "results/depth2/rally"
ORACLE = ROOT / "results/depth2/simulation/anchor-challenge-oracle"
ARMS = ("baseline", "feet_posture_white")


def anchor_derivatives():
    """Capture the actual oracle solver callbacks, then test every column of its added rows."""
    case = create_case(87001, "manual_clean")
    problem = _RallyProblem(case.camera, case.observations, case.fit_mask, True, "fixed",
                            DEFAULT_DRAG, False, True, None)
    point = np.array([2.2, -.3, 2.])
    measurements = read(ORACLE / "measurements.json")
    recorded = next(row for row in measurements if row["seed"] == 87001)
    times = [item["time_s"] for item in recorded["measurements"]]
    # The published table has measurements on strokes 1 and 3 only. Also test
    # a fixed interior time on stroke 2 so every supported ownership branch is exercised.
    times.append(float(np.mean(problem.nominal[1:])))
    results = []
    for at in times:
        for axes in (np.arange(3), np.array([2])):
            def check(fun, x0, jac, **kwargs):
                x = x0.copy()
                x[problem.tv:problem.kv] += [.003, -.004]
                expected = np.empty((len(axes), len(x)))
                residual = fun(x)
                analytic = jac(x)[-len(axes):]
                for j in range(len(x)):
                    step = 1e-5 * max(abs(x[j]), .01)
                    shift = np.zeros_like(x)
                    shift[j] = step
                    expected[:, j] = (fun(x+shift)[-len(axes):] -
                                      fun(x-shift)[-len(axes):]) / (2*step)
                error = analytic-expected
                relative = np.linalg.norm(error) / np.linalg.norm(expected)
                # Compare derivatives against the actual RK solver, including
                # segment transport and the contact-time columns.
                results.append(dict(time_s=at, dimensions=len(axes),
                                    residual_dimension=len(residual), columns=len(x),
                                    max_absolute=float(np.max(abs(error))),
                                    relative_frobenius=float(relative)))
                if relative > 2e-4:
                    raise AssertionError("Anchor Jacobian failed central differences")

            with patch.object(anchor, "least_squares", check):
                anchor.augmented_solver(problem, 1, at, point, axes, .2)
    oracle_rows = read(ORACLE / "runs.json")
    if any(r["available"] != r["planned"] for r in oracle_rows):
        raise AssertionError("Published arms use differing timestamp supports")
    return dict(finite_differences=results, published_rows=len(oracle_rows),
                published_all_rows_full_support=True)


def recheck_scores(rows):
    # Only drag_mismatch and combined change truth. A separate ODE regeneration
    # is used for each physics setting, and tallying uses persisted predictions.
    groups = defaultdict(dict)
    for row in rows:
        assert 87001 <= row["seed"] <= 87024
        groups[row["seed"], row["scenario"]][row["method"]] = row
    seed_sums = defaultdict(lambda: np.zeros(3))
    coverage = defaultdict(Counter)
    truths = {}
    max_sse_diff = 0.
    for (seed, scenario), arms in groups.items():
        key = seed, scenario in ("drag_mismatch", "combined")
        if key not in truths:
            truths[key] = create_case(seed, "drag_mismatch" if key[1] else "manual_clean")
        case = truths[key]
        positions = case.true_states[:, :3]
        times = case.score_time
        rays = positions-case.true_camera.center
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        pred = [np.array([p if p is not None else [np.nan]*3 for p in arms[m]["prediction_m"]])
                for m in ARMS]
        common = np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in pred])
        pooled = seed_sums[seed]
        pooled[2] += common.sum()
        for i, (method, p) in enumerate(zip(ARMS, pred)):
            row = arms[method]
            assert row["common"]["available"] == common.sum()
            assert row["planned"] == len(times)
            matches = np.isfinite(p).all(axis=1)
            assert row["available"] == matches.sum()
            diff = p-positions
            for name, take in (("common", common), ("common_short", common & (case.owner == 1))):
                n = row[name]["available"]
                assert n == int(take.sum())
                radius = np.einsum("ij,ij->i", diff[take], rays[take])
                for field, value in (("xyz", (diff[take]**2).sum()), ("radial", (radius**2).sum())):
                    max_sse_diff = max(max_sse_diff, abs(value-row[name][field+"_sse"]))
            pooled[i] += (diff[common]**2).sum()
            if scenario in ("occlusion", "combined"):
                hidden = (times > case.true_contact_times[1]+.06) & (times < case.true_contact_times[1]+.19)
                stats = coverage[scenario, method]
                stats.update(dict(planned=len(times), issued=int(matches.sum()),
                                  hidden_planned=int(hidden.sum()), hidden_issued=int((hidden & matches).sum()),
                                  hidden_common=int((hidden & common).sum()),
                                  hidden_common_sse=float((diff[hidden & common]**2).sum()),
                                  hidden_own_sse=float((diff[hidden & matches]**2).sum()),
                                  hidden_exclusive_sse=float((diff[hidden & matches & ~common]**2).sum())))
    if max_sse_diff > 1e-8:
        raise AssertionError("Persisted common-frame scores conflict with independent reconstruction")
    # Resample whole seeds with all correlated scenarios inside each cluster.
    pooled = np.array(list(seed_sums.values()))
    idx = np.random.default_rng(224719).integers(len(pooled), size=(10000, len(pooled)))
    a, b, n = pooled[idx].sum(axis=1).T
    limits = np.quantile(np.sqrt(b/n)-np.sqrt(a/n), [.025, .975])
    decision = paired_interval(rows, ARMS[1])
    np.testing.assert_allclose(limits, [decision["low_m"], decision["high_m"]], atol=1e-10)
    return dict(arms=len(rows), grouped_rallies=len(groups), seeds=len(seed_sums),
                max_sse_disagreement=max_sse_diff, paired_bootstrap=decision,
                coverage=[dict(scenario=s, method=m, **counts) for (s, m), counts in coverage.items()])


def check_interval_convention():
    # Artificial scalar errors only. The increasing sequence makes ranking
    # exact and a single missing prediction distinguishes issued from planned coverage.
    rows = []
    for i in range(40):
        for residuals in ([i, i+.5], [i+1., None if i == 39 else 0.]):
            finite = [x for x in residuals if x is not None]
            rows.append(dict(seed=i, method="mock", planned=2, available=len(finite),
                             max_range_error_m=max(finite), radial_errors_m=residuals))
    calibration = conformal_radius(rows, "mock")
    assert calibration["rank"] == 37 and calibration["radius_m"] == 37
    wide = interval_coverage(rows, "mock", 100.)
    assert wide["covered"] == 159 and wide["planned"] == 160 and wide["complete_seeds"] == 39
    # An entirely unissued seed has no finite conformity score in the implemented target.
    rows += [dict(seed=40, method="mock", planned=2, available=0,
                  max_range_error_m=None, radial_errors_m=[None, None])]
    assert conformal_radius(rows, "mock")["n_seeds"] == 40
    return dict(source="deterministic synthetic score fixture, no benchmark outcomes",
                calibration=calibration, wide_interval_evaluation=wide,
                entirely_missing_seed_excluded_from_calibration=True)


def nonempty_stability(rows):
    block = [r for r in rows if r["pattern"] == "short_block"]
    records = []
    for name, group in (("all", block), ("changed_input_only", [r for r in block if r["shifted_input_count"]])):
        for summary in summarize_stability(group):
            records.append(dict(group=name, **{field: summary[field] for field in (
                "scenario", "method", "amplitude_px", "rallies", "common", "available", "planned",
                "p90_own_rally_change_m", "xyz_rms_m")}))
    histogram = Counter((r["scenario"], r["shifted_input_count"]) for r in block
                        if r["amplitude_px"] == 2 and r["method"] == "baseline")
    return dict(shifted_training_point_counts=[dict(scenario=s, points=p, seeds=n)
                                               for (s,p),n in sorted(histogram.items())],
                estimates=records)


def main():
    with threadpool_limits(limits=1):
        result = dict(phase="development only", jacobian=anchor_derivatives(),
                      scoring=recheck_scores(read(DEV / "proposed-development/runs.json")),
                      interval_fixture=check_interval_convention(),
                      short_block=nonempty_stability(read(DEV / "stability-candidate/runs.json")))
    write_json(DEV / "evaluation-audit.json", result)
    print("Checked", result["scoring"]["arms"], "development arms and",
          len(result["jacobian"]["finite_differences"]), "anchor Jacobians", flush=True)


if __name__ == "__main__":
    main()
