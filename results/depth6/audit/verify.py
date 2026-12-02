"""Audit Stage 6 from archived observations and outputs; never refit a trajectory."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from badminton.depth6_wings import wing_case
from badminton.flight import GRAVITY

OUT = ROOT / "results/depth6"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    raw = path.read_bytes()
    if path.suffix not in (".png", ".npz"):
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def seals():
    checked = {}
    for topic in ("wings", "wing-mixture"):
        manifest = read(OUT / topic / "manifest.json")
        for name, expected in manifest["source_hashes"].items():
            checked[ROOT / name] = expected
        for name, expected in manifest["result_hashes"].items():
            checked[OUT / topic / name] = expected
    for name, expected in read(OUT / "audio/theory.json")["digests_lf_sha256"].items():
        checked[ROOT / name] = expected
    for name, expected in read(OUT / "wings/audit.json")["matrix_sha256"].items():
        checked[OUT / "wings/full-direction" / name] = expected
    checked[ROOT / "scripts/depth6_wing_drag_information.py"] = read(OUT / "wing-logk-information.json")[
        "source_sha256"
    ]
    for path, expected in checked.items():
        assert digest(path) == expected, path
    additions = [
        *OUT.rglob("*.json"),
        *OUT.rglob("*.csv"),
        *OUT.rglob("*.png"),
        ROOT / "configs/depth4/rally-drag.json",
        ROOT / "configs/stage2-shots.json",
        ROOT / "configs/depth2/selection.json",
        ROOT / "results/depth2/nycu/external-training.json",
        ROOT / "scripts/depth6_audio.py",
        ROOT / "scripts/depth6_audio_inventory.py",
        ROOT / "scripts/depth2_evaluate.py",
        ROOT / "badminton/depth_information.py",
        ROOT / "badminton/camera.py",
        ROOT / "badminton/flight.py",
        ROOT / "badminton/inverse.py",
        ROOT / "badminton/court.py",
        ROOT / "badminton/forward.py",
        ROOT / "badminton/posterior.py",
    ]
    return {
        "verified_existing": {p.relative_to(ROOT).as_posix(): h for p, h in sorted(checked.items())},
        "supplemental_snapshot": {
            p.relative_to(ROOT).as_posix(): digest(p)
            for p in sorted(set(additions) - set(checked))
            if p.parent != OUT / "audit"
        },
    }


def variational(c, durations, j):
    # Propagate exact first variations in physical coordinates, including d(v')/dlog(k).
    k = c.true_drag[j]

    def rhs(time, state):
        v = state[3:6]
        speed = np.linalg.norm(v)
        D = state[6:].reshape(6, 7)
        jac = -k * (speed * np.eye(3) + np.outer(v, v) / speed)
        dacc = jac @ D[3:]
        drag_acc = -k * speed * v
        dacc[:, -1] += drag_acc
        return np.r_[v, drag_acc + [0.0, 0.0, -GRAVITY], np.vstack((D[3:], dacc)).ravel()]

    initial = np.r_[c.true_launches[j], np.eye(6, 7).ravel()]
    integ = solve_ivp(
        rhs, (0.0, durations[j]), initial, method="DOP853", dense_output=True, atol=2e-12, rtol=2e-12
    )
    assert integ.success
    used = c.fit_mask & (c.owner == j)
    camera = c.true_camera
    A = []
    for state, cov in zip(
        integ.sol(c.score_time[used] - c.true_contact_times[j]).T, c.observations.covariance_px2[used]
    ):
        pc = camera.R @ state[:3] + camera.t
        q = pc[:2] / pc[2]
        perspective = np.column_stack((np.eye(2), -q)) @ camera.R / pc[2]
        radial = (1 + camera.k1 * (q @ q)) * np.eye(2) + 2 * camera.k1 * np.outer(q, q)
        D = state[6:].reshape(6, 7)
        A.extend(
            np.linalg.solve(np.linalg.cholesky(cov), camera.focal_px * radial @ perspective @ D[:3])
        )
    A = np.array(A)
    state = integ.sol(durations[j] if j == 0 else 0.0)
    ray = state[:3] - camera.center
    g = (ray / np.linalg.norm(ray)) @ state[6:].reshape(6, 7)[:3]
    # Use the Schur complement instead of deriving the target SD from an SVD.
    b, l = A[:, :6], A[:, 6]
    regress = np.linalg.lstsq(b, l, rcond=None)[0]
    var_l = 1.0 / np.sum((l - b @ regress) ** 2)
    fixed_var = np.linalg.norm(np.linalg.lstsq(b.T, g[:6], rcond=None)[0]) ** 2
    slope = g[6] - g[:6] @ regress
    sigma_prior = read(ROOT / "configs/depth4/rally-drag.json")["within_log_sd"]
    return {
        "fixed": np.sqrt(fixed_var),
        "free": np.sqrt(fixed_var + slope**2 * var_l),
        "informed": np.sqrt(fixed_var + slope**2 / (1.0 / var_l + 1.0 / sigma_prior**2)),
        "logk": np.sqrt(var_l),
        "corr": slope * np.sqrt(var_l / (fixed_var + slope**2 * var_l)),
        "singular": np.linalg.svd(A * np.array([1, 1, 1, 10, 10, 10, 0.1]), compute_uv=False),
    }


def acquisition():
    frozen = read(OUT / "wings/acquisition-information.json")
    fisher = read(OUT / "wing-logk-information.json")["rows"]
    cases = {}
    counts = defaultdict(lambda: np.zeros((2, 3), int))
    metrics = []
    visible_difference = 0
    native_count = 0
    guard_differences = []
    max_sigma = 0.0
    for r in frozen:
        seed, pressure, view, scale = (r[k] for k in ("seed", "scenario", "view", "scale"))
        c, periods, _ = wing_case(seed, pressure, scale, view)
        uv = c.observations.uv
        noisy_in = np.all((0 <= uv) & (uv < c.camera.image_size), axis=1)
        truth_uv = c.true_camera.project(c.true_states[:, :3])
        ideal_in = np.all((0 <= truth_uv) & (truth_uv < c.camera.image_size), axis=1)
        visible_difference += int(np.count_nonzero(noisy_in != ideal_in))
        native_count += len(uv)
        frame = np.rint(c.score_time * 25).astype(int)
        train = noisy_in & (frame % 5 != 0)
        t = c.score_time
        t1, t2 = c.true_contact_times[1:]
        if pressure == "combined":
            train &= ~((t > t1 + 0.06) & (t < t1 + 0.19))
        annotated = train.copy()
        for contact in c.observations.contacts[1:]:
            annotated &= np.abs(t - contact.time_s) > .026
        train &= (np.abs(t - t1) > 0.026) & (np.abs(t - t2) > 0.026)
        np.testing.assert_array_equal(c.fit_mask, train)
        guard_differences.append(int(np.count_nonzero(annotated != train)))
        mid = c.owner == 1
        key = (seed, pressure, view)
        mid_data = [uv[mid], train[mid], t[mid] - t1, c.true_states[mid], c.observations.feet_xy_m]
        if key not in cases:
            cases[key] = mid_data
        for actual, first in zip(mid_data, cases[key]):
            np.testing.assert_allclose(actual, first, atol=1e-9, rtol=0.0)
        for h, j in enumerate((0, 2)):
            sel = c.owner == j
            a = [int(sel.sum()), int(np.sum(sel & noisy_in)), int(np.sum(sel & train))]
            g = r["geometry"][j]
            assert a == [g["native"], g["in_image"], g["training"]]
            counts[(pressure, view, scale)][h] += a
            if seed != 87001 or pressure != "manual_clean":
                continue
            s = variational(c, periods, j)
            ref = next(
                x for x in fisher if x["view"] == view and x["scale"] == scale and x["wing"] == j + 1
            )
            old = np.r_[
                ref["fixed"]["los_sd_m"],
                ref["free"]["los_sd_m"],
                ref["calibrated_prior"]["los_sd_m"],
                ref["free"]["logk_sd"],
                ref["free"]["los_logk_correlation"],
            ]
            actual = np.array([s[k] for k in ("fixed", "free", "informed", "logk", "corr")])
            max_sigma = max(max_sigma, float(np.max(abs(actual / old - 1))))
            np.testing.assert_allclose(actual, old, rtol=3e-6)
            np.testing.assert_allclose(s["singular"], ref["free"]["singular_values"], rtol=3e-6)
            assert np.sum(s["singular"] > 1e-8 * s["singular"][0]) == ref["free"]["rank"] == 7
            metrics.append(
                {
                    "view": view,
                    "scale": scale,
                    "wing": j + 1,
                    **{k: float(v) for k, v in s.items() if k != "singular"},
                }
            )
    return {
        "worlds": len(frozen),
        "paired_middle_groups": len(cases),
        "total_native_frames_across_design_cells": native_count,
        "true_vs_annotated_guard_changed_frames": sum(guard_differences),
        "true_vs_annotated_guard_changed_worlds": sum(x>0 for x in guard_differences),
        "center_visibility_disagrees_with_noiseless": visible_difference,
        "native_inframe_train": {f"{p}/{v}/{s}": n.tolist() for (p, v, s), n in counts.items()},
        "independent_variation_and_schur": metrics,
        "max_rel_delta_sd_and_corr": max_sigma,
    }


def short_score():
    raw = []
    for label, path in (("manual", "nominal.json"), ("exact", "exact-clock-oracle.json")):
        for r in read(OUT / "wings" / path):
            raw.append(dict(clock=label, **r))
    max_abs = 0.0
    denominators = {}
    verified = 0
    for entry in csv.DictReader((OUT / "wings/short-matched.csv").open(encoding="utf8", newline="")):
        v, p, m = (entry[k] for k in ("view", "scenario", "method"))
        rows = [r for r in raw if r["view"] == v and r["scenario"] == p]
        errors, planned, own = [], 0, 0
        for seed in sorted({r["seed"] for r in rows}):
            groups = [
                r
                for r in rows
                if r["seed"] == seed and (r["method"] != "feet_white" or m == "feet_white")
            ]
            pts = [r["short_xyz_and_los_squared"] for r in groups]
            sel = [all(x[i] is not None for x in pts) for i in range(len(pts[0]))]
            chosen = next(
                r["short_xyz_and_los_squared"]
                for r in groups
                if r["clock"] == entry["clock"]
                and r["method"] == m
                and r["scale"] == float(entry["scale"])
            )
            planned += len(sel)
            own += sum(x is not None for x in chosen)
            errors.extend(val for val, keep in zip(chosen, sel) if keep)
        assert (planned, own, len(errors)) == tuple(
            int(entry[k])
            for k in ("short_planned", "short_own", "short_cross_duration_and_clock_common")
        )
        rmse = np.sqrt(np.mean(errors, axis=0))
        expected = [float(entry[k]) for k in ("short_xyz_rmse_m", "short_los_rmse_m")]
        max_abs = max(max_abs, float(np.max(abs(rmse - expected))))
        denominators[f"{v}/{p}"] = [len(errors), planned]
        verified += 1
    assert max_abs < 1e-12
    return {
        "verified_csv_rows": verified,
        "denominators": denominators,
        "max_absolute_rmse_difference_m": max_abs,
    }


def normalized_mixture():
    cfg = read(ROOT / "configs/depth4/rally-drag.json")
    prior = cfg["within_log_sd"] ** 2 * np.eye(3) + cfg["between_log_sd"] ** 2 * np.ones((3, 3))
    # Relative to the fixed branch: three extra parameter scales (.35 each)
    # and the normalized prior. The three additional factors of 2*pi cancel.
    volume = 3 * np.log(0.35) - 0.5 * np.linalg.slogdet(prior)[1]
    weights = read(OUT / "wing-mixture/weights.json")
    max_error = max_const = 0.0
    for r in weights:
        model_log = []
        for model in ("fixed", "slab"):
            x = r[model]
            branches = x["branches"]
            b = [
                z["raw_scaled_log_mass"]
                + z["physical_volume_and_prior_log_constant"]
                - z["pixel_covariance_log_normalizer"]
                for z in branches
            ]
            model_log.append(float(np.logaddexp(*b) - np.log(2)))
            np.testing.assert_allclose(model_log[-1], x["log_evidence"], rtol=0, atol=5e-14)
        weight = 1 / (1 + np.exp(model_log[0] - model_log[1]))
        max_error = max(max_error, abs(weight - r["slab_probability"]))
        dc = (
            r["slab"]["branches"][0]["physical_volume_and_prior_log_constant"]
            - r["fixed"]["branches"][0]["physical_volume_and_prior_log_constant"]
        )
        max_const = max(max_const, abs(dc - volume))
    examples = read(OUT / "wing-mixture/normalization-audit.json")[
        "analytic_one_dimensional_log_bayes_factors"
    ]
    diff = []
    for e in examples:
        y, tau, sigma = (e[k] for k in ("y", "tau", "noise"))

        def integrand(z):
            return np.exp(-0.5 * ((y - tau * z) / sigma) ** 2 - 0.5 * z * z) / np.sqrt(2 * np.pi)

        area = quad(integrand, -np.inf, np.inf, epsabs=1e-13)[0]
        diff.append(abs(np.log(area) + 0.5 * (y / sigma) ** 2 - e["computed"]))
    assert max(max_error, max_const, *diff) < 1e-10
    return {
        "worlds": len(weights),
        "maximum_weight_difference": max_error,
        "added_evidence_constant": volume,
        "maximum_difference_constant": max_const,
        "maximum_difference_numerical_quadrature_log_bayes": max(diff),
    }


def audio():
    cfg = read(ROOT / "configs/depth6/audio.json")
    archive = read(OUT / "audio/theory.json")["sets"]
    result = {}
    for mode, name in cfg["input_pairs"].items():
        pairs = read(ROOT / name)
        result[mode] = {}
        for budget in cfg["budgets_px"]:
            pair = pairs[str(budget)]
            models = list(pair["clocks_and_launches"].values())
            record = archive[mode][str(budget)]
            gaps = []
            for row in record["mic_independent_bounds"]:
                i, j = (event - 1 for event in row["events"])
                intervals = []
                for m in models:
                    x = np.array(m["launches"])[:, :3]
                    tau = m["clock"]
                    mid = 1000 * (tau[j] - tau[i])
                    rad = 1000 * np.linalg.norm(x[j] - x[i]) / cfg["speed_of_sound_m_per_s"]
                    intervals.append([mid - rad, mid + rad])
                a, b = sorted(intervals)
                gap = max(0.0, b[0] - a[1])
                np.testing.assert_allclose(
                    intervals, row["possible_lag_outer_intervals_excluding_noise_ms"], atol=2e-10, rtol=0
                )
                np.testing.assert_allclose(gap, row["guaranteed_arrival_lag_gap_ms"], atol=2e-10, rtol=0)
                if gap:
                    for z in row["worst_binary_error_upper_using_lag_only"]:
                        assert abs(ndtr(-gap / (2 * np.sqrt(2) * z["sigma_ms"])) - z["upper"]) < 1e-12
                gaps.append(gap)
            result[mode][str(budget)] = {"gaps_ms_12_13_23": gaps, "max_per_onset_ms": max(gaps) / 4}
    return result


if __name__ == "__main__":
    output = {
        "hashes": seals(),
        "visibility_and_fisher": acquisition(),
        "short_score": short_score(),
        "mixture": normalized_mixture(),
        "audio": audio(),
    }
    result = Path(__file__).with_name("summary.json")
    result.write_text(
        json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    print(result)
