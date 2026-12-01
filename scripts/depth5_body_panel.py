"""Fixed 24-seed development panel for hard net and body domains with raw noisy foot proxies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import create_case, SCENARIOS
from badminton.reconstruct import write_json
from scripts.depth2_stability import perturb
from scripts.depth5_passage_audit import OUT, fit_one, assess, body_slacks, MARGIN


METHOD = "feet_posture_white"
ARMS = ("published", "free_map", "hard_map", "body_hard_map")
SEEDS = tuple(range(87001, 87025))
DEST = OUT / "development"


def score_input(case):
    fits = {}
    details = {}
    for arm in ARMS:
        free = details.get("free_map") or {}
        # A local minimum also satisfies the constrained optimality conditions
        # when every extra inequality is already satisfied in the interior.
        free_inside = (
            free.get("status") == "ok"
            and all(free["normal_returns_valid"])
            and min(free["normal_return_net_clearances_m"]) >= MARGIN
            and free["minimum_height_m"] >= 0
        )
        reuse = (
            arm in ("hard_map", "body_hard_map")
            and free_inside
            and (arm == "hard_map" or min(free["body_slack_m"]) >= 0)
        )
        try:
            f = fits["free_map"] if reuse else fit_one(case, METHOD, arm, fits.get("published"))
            d = assess(case, f, arm)
            pred = f.predict(case.score_time)[0]
            if arm.endswith("hard_map") and d["status"] != "ok":
                # An unverified global return/body claim gets zero accepted
                # coverage; still return the solver status and original label.
                pred = np.full_like(pred, np.nan)
            d["reused_feasible_stationary_solution"] = bool(reuse)
        except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as exc:
            f = None
            pred = np.full((len(case.score_time), 3), np.nan)
            d = dict(status="fit_exception", message=str(exc))
        fits[arm] = f
        details[arm] = d
        d["prediction"] = pred
    return details


def worker(job):
    seed, scenario = job
    if seed not in SEEDS or scenario not in SCENARIOS:
        raise ValueError("Only the 24 development rallies and existing stress conditions are permitted")
    with threadpool_limits(limits=1):
        case = create_case(seed, scenario)
        patterns = (
            ("nominal", "independent_jitter", "whole_translation")
            if scenario in ("manual_clean", "combined")
            else ("nominal",)
        )
        rows = []
        nominal = None
        truth = case.true_states[:, :3]
        ray = truth - case.true_camera.center
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        # Audit only. Domain slacks evaluated at the hidden truth are never passed to fitting.
        true_margin = body_slacks(case.true_launches[:, :3], case.observations.feet_xy_m, case.camera)[0]
        for pattern in patterns:
            changed = case if pattern == "nominal" else perturb(case, pattern, 3)[0]
            fits = score_input(changed)
            if nominal is None:
                nominal = fits
            common = np.logical_and.reduce(
                [np.isfinite(v["prediction"]).all(axis=1) for ref in (fits, nominal) for v in ref.values()]
            )
            for arm, v in fits.items():
                pred = v["prediction"]
                delta = pred - nominal[arm]["prediction"]
                own = np.isfinite(pred).all(axis=1)
                diff = pred - truth
                data = {k: w for k, w in v.items() if k not in ("prediction", "available", "planned")}
                rows.append(
                    dict(
                        seed=seed,
                        scenario=scenario,
                        pattern=pattern,
                        arm=arm,
                        **data,
                        planned=len(pred),
                        available=int(own.sum()),
                        common=int(common.sum()),
                        spatial_sse=float(np.sum(diff[common] ** 2)),
                        short_ray_sse=float(
                            np.sum(
                                np.sum(
                                    diff[common & (case.owner == 1)] * ray[common & (case.owner == 1)],
                                    axis=1,
                                )
                                ** 2
                            )
                        ),
                        short_n=int(np.sum(common & (case.owner == 1))),
                        shift_sse=float(np.sum(delta[common] ** 2)),
                        shift_ray_sse=float(np.sum(np.sum(delta[common] * ray[common], axis=1) ** 2)),
                        hidden_truth_body_slacks_m=true_margin.tolist()
                    )
                )
        return rows


def summarize(rows):
    grouping = {}
    for r in rows:
        grouping.setdefault((r["arm"], r["pattern"]), []).append(r)
    res = []
    for (arm, pattern), g in grouping.items():
        common = sum(r["common"] for r in g)
        valid = [r for r in g if r["common"]]
        res.append(
            dict(
                arm=arm,
                pattern=pattern,
                n_rallies_scenarios=len(g),
                available=sum(r["available"] for r in g),
                planned=sum(r["planned"] for r in g),
                common=common,
                full_rally_count=sum(r["available"] == r["planned"] for r in g),
                accuracy_rms_m=float(np.sqrt(sum(r["spatial_sse"] for r in g) / common)),
                short_ray_rms_m=float(
                    np.sqrt(sum(r["short_ray_sse"] for r in g) / sum(r["short_n"] for r in g))
                ),
                shift_rms_m=float(np.sqrt(sum(r["shift_sse"] for r in g) / common)),
                shift_rally_p90_m=float(
                    np.quantile([np.sqrt(r["shift_sse"] / r["common"]) for r in valid], 0.9)
                ),
                shift_rally_max_m=float(max(np.sqrt(r["shift_sse"] / r["common"]) for r in valid)),
                known_returns_satisfied=sum(sum(r.get("normal_returns_valid", [])) for r in g),
                known_returns_planned=2 * len(g),
            )
        )
    return res


def report(rows):
    write_json(DEST / "summary.json", summarize(rows))
    nominal = [r for r in rows if r["pattern"] == "nominal"]
    truths = [r for r in nominal if r["arm"] == "free_map" and r["scenario"] == "manual_clean"]
    nominal_slacks = np.array([r["hidden_truth_body_slacks_m"] for r in truths])
    condition = {}
    for scenario in SCENARIOS:
        group = [r for r in nominal if r["arm"] == "free_map" and r["scenario"] == scenario]
        margins = np.array([r["hidden_truth_body_slacks_m"] for r in group])
        condition[scenario] = dict(
            rallies=len(group),
            outside_rallies=int(np.sum(np.min(margins, axis=1) < 0)),
            outside_contacts=int(np.sum(margins < 0)),
            minimum_slack_m=float(np.min(margins)),
        )
    pair = {}
    for pattern in ("nominal", "independent_jitter", "whole_translation"):
        subset = [r for r in rows if r["pattern"] == pattern]
        n = np.array(
            [sum(r["common"] for r in subset if r["seed"] == s and r["arm"] == "free_map") for s in SEEDS]
        )
        rng = np.random.default_rng(501978)
        sample = rng.integers(0, len(SEEDS), size=(5000, len(SEEDS)))
        pair[pattern] = {}
        for metric in ("spatial_sse", "shift_sse"):
            squared = {
                a: np.array(
                    [sum(r[metric] for r in subset if r["seed"] == s and r["arm"] == a) for s in SEEDS]
                )
                for a in ARMS
            }
            pair[pattern][metric] = {}
            for a in ARMS:
                dif = np.sqrt(squared[a][sample].sum(axis=1) / n[sample].sum(axis=1)) - np.sqrt(
                    squared["free_map"][sample].sum(axis=1) / n[sample].sum(axis=1)
                )
                pair[pattern][metric][a] = np.quantile(dif, [0.025, 0.975]).tolist()
    write_json(
        DEST / "domain-audit.json",
        dict(
            unique_manual_truth_rallies=len(truths),
            truth_violations=[
                dict(seed=r["seed"], slack_m=r["hidden_truth_body_slacks_m"])
                for r in truths
                if min(r["hidden_truth_body_slacks_m"]) < 0
            ],
            manual_truth_contacts=nominal_slacks.size,
            all_scenarios=condition,
            paired_seed_bootstrap_delta_from_free_map_95=pair,
            failed=[
                {k: r[k] for k in ("seed", "scenario", "pattern", "arm", "status", "planned", "available")}
                for r in rows
                if r["available"] != r["planned"]
            ],
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--report", action="store_true", help="regenerate paired seed and domain diagnostics")
    args = p.parse_args()
    if args.report:
        report(json.loads((DEST / "runs.json").read_text(encoding="utf8")))
        return
    DEST.mkdir(parents=True, exist_ok=True)
    write_json(
        DEST / "protocol.json",
        dict(
            seeds=SEEDS,
            scenarios=SCENARIOS,
            arms=ARMS,
            pressure={
                "manual_clean": ["independent_jitter", "whole_translation"],
                "combined": ["independent_jitter", "whole_translation"],
            },
            pressure_amplitude_px=3,
            body_radius_m=1.5,
            max_foot_height_m=0.35,
            net_margin_m=MARGIN,
            solver_budget=180,
            truth_used_only_for_scoring=True,
        ),
    )
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in pool.map(worker, [(s, c) for s in SEEDS for c in SCENARIOS]):
            rows.extend(group)
            if group[0]["scenario"] == "combined":
                print(group[0]["seed"], flush=True)
    write_json(DEST / "runs.json", rows)
    report(rows)


if __name__ == "__main__":
    main()
