"""Shared bounded-error stream for two jointly feasible 87001 reconstructions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import combinations
from types import SimpleNamespace
import json

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.depth5_passage_audit import OUT, SOURCE, assess, fit_one, body_slacks
from badminton.court import net_height
from badminton.depth2_cases import ROOT, reference_motion
from scipy.optimize import brentq
from scripts.depth5_physical_audit import create_case, rms, write_json, objective

PROTOCOL = json.loads((ROOT / "configs/depth5/feasible-pair.json").read_text(encoding="utf8"))


@dataclass(frozen=True)
class ObservedRally:
    camera: object
    observations: object
    fit_mask: np.ndarray
    score_time: np.ndarray


def observed_only(exact=False):
    generated = create_case(
        PROTOCOL["seed"], PROTOCOL["exact_scenario"] if exact else PROTOCOL["window_scenario"]
    )
    return ObservedRally(generated.camera, generated.observations, generated.fit_mask, generated.score_time)


def one(item):
    label, delta, exact = item
    with threadpool_limits(limits=1):
        case = observed_only(exact)
        changed = replace(
            case, observations=replace(case.observations, uv=case.observations.uv + np.asarray(delta))
        )
        initial = fit_one(changed, "feet_posture_white", "published")
        fit = fit_one(changed, "feet_posture_white", "body_hard_map", initial)
        geometry = assess(changed, fit, "body_hard_map", score_truth=False)
        geometry.pop("truth_rmse_m", None)
        if geometry["status"] != "ok":
            return dict(label=label, geometry=geometry)
        xyz = fit.predict(case.score_time)[0]
        return dict(
            label=label,
            xyz=xyz,
            uv=case.camera.project(xyz[case.fit_mask]),
            geometry=geometry,
            states=fit.launches.tolist(),
            k=fit.k.tolist(),
            clock=fit.contact_times_s.tolist(),
        )


def main(exact=False):
    case = observed_only(exact)
    dirs = json.loads((SOURCE / "directions.json").read_text(encoding="utf8"))
    jobs = [("nominal", np.zeros_like(case.observations.uv), exact)]
    for r in dirs:
        if r["seed"] == PROTOCOL["seed"] and r["method"] in PROTOCOL["direction_sources"]:
            for sign in PROTOCOL["signs"]:
                for amp in PROTOCOL[
                    "exact_fit_pixel_amplitudes" if exact else "window_fit_pixel_amplitudes"
                ]:
                    jobs.append(
                        (f"{r['method']}/{sign:+d}/{amp}", sign * amp * np.array(r["direction"]), exact)
                    )
    with ProcessPoolExecutor(max_workers=3) as pool:
        states = list(pool.map(one, jobs))
    pairs = []
    for a, b in combinations([s for s in states if "uv" in s], 2):
        d = a["xyz"] - b["xyz"]
        radius = float(0.5 * np.linalg.norm(a["uv"] - b["uv"], axis=1).max())
        pairs.append(
            dict(
                left=a["label"],
                right=b["label"],
                radius_px=radius,
                separation_rms_m=rms(d),
                largest_separation_m=float(np.linalg.norm(d, axis=1).max()),
            )
        )
    best = {}
    for budget in PROTOCOL["shared_stream_budget_px"]:
        viable = [p for p in pairs if p["radius_px"] <= budget]
        if not viable:
            best[budget] = None
            continue
        p = max(viable, key=lambda o: o["separation_rms_m"])
        a, b = [next(s for s in states if s["label"] == p[k]) for k in ("left", "right")]
        midpoint = (a["uv"] + b["uv"]) / 2
        errors = np.stack([np.linalg.norm(s["uv"] - midpoint, axis=1) for s in (a, b)])
        assert errors.max() <= budget + 1e-9
        best[budget] = dict(
            **p,
            there_are_admissible_pairs=len(viable),
            worst_case_error_lower_bound_m=0.5 * p["separation_rms_m"],
            max_pixel_errors_each=errors.max(axis=1).tolist(),
            common_midpoint_uv_px=midpoint.tolist(),
            largest_difference_midpoint_vs_original_noisy_px=float(
                np.linalg.norm(midpoint - case.observations.uv[case.fit_mask], axis=1).max()
            ),
        )
    for s in states:
        if "xyz" in s:
            del s["xyz"], s["uv"]
    write_json(
        OUT / ("feasible-pair-exact.json" if exact else "feasible-pair.json"),
        dict(
            seed=PROTOCOL["seed"],
            case=PROTOCOL["exact_scenario"] if exact else PROTOCOL["window_scenario"],
            states=states,
            pairs=pairs,
            best=best,
            input_train_times_s=case.score_time[case.fit_mask].tolist(),
            score_times_s=case.score_time.tolist(),
            same_foot_proxies_m=case.observations.feet_xy_m.tolist(),
            same_clock_windows_s=[[w.earliest_s, w.latest_s] for w in case.observations.contacts],
            note="Constructed shared pixels; finite family of feasible trajectories, with no truth in pair selection.",
        ),
    )


def exact_segments():
    """Densify only the four already fitted parameter segments, at one fixed exact clock."""
    base = json.loads((OUT / "feasible-pair-exact.json").read_text(encoding="utf8"))
    case = observed_only(True)
    original = next(s for s in base["states"] if s["label"] == "nominal")
    start = np.array(original["states"])
    clock = np.array(original["clock"])
    records = []
    visible = []
    world = []
    fractions = np.linspace(0, 1, 1 + PROTOCOL["exact_clock_interpolation_steps"])
    for rec in base["states"]:
        if rec["label"] == "nominal" or "states" not in rec:
            continue
        end = np.array(rec["states"])
        for w in fractions:
            if w == 0 and records:
                continue
            p = (1 - w) * start[0, :3] + w * end[0, :3]
            v = (1 - w) * start[:, 3:] + w * end[:, 3:]
            segment = []
            xyz = np.zeros((len(case.score_time), 3))
            valid = True
            for j, t in enumerate(clock):
                stop = clock[j + 1] if j < 2 else case.score_time[-1]
                state = np.r_[p, v[j]]
                segment.append(state.tolist())
                sol = reference_motion(state, stop - t, rec["k"][j])
                take = (np.searchsorted(clock, case.score_time, side="right") - 1) == j
                xyz[take] = sol(case.score_time[take] - t)[:3].T
                p = sol(stop - t)[:3]
                if min(p[2], state[2]) <= 0:
                    valid = False
                if j < 2:
                    side = np.sign(
                        case.observations.feet_xy_m[j, 0] - case.observations.feet_xy_m[j + 1, 0]
                    )
                    if side * state[0] <= 0 or side * p[0] >= 0:
                        valid = False
                    else:
                        net = sol(brentq(lambda dt: sol(dt)[0], 0, stop - t))
                        if not net[2] - net_height(net[1]) > 0.003:
                            valid = False
            margins = body_slacks(np.array(segment)[:, :3], case.observations.feet_xy_m, case.camera)[0]
            if not valid or min(margins) <= 1e-6:
                continue
            records.append(
                dict(
                    label=f"{rec['label']}@{w:.3f}" if w else "nominal",
                    states=segment,
                    clock=clock.tolist(),
                    k=rec["k"],
                )
            )
            visible.append(case.camera.project(xyz[case.fit_mask]))
            world.append(xyz)
    best = {}
    total = 0
    for a, b in combinations(range(len(records)), 2):
        total += 1
        radius = float(0.5 * np.linalg.norm(visible[a] - visible[b], axis=1).max())
        val = rms(world[a] - world[b])
        for budget in PROTOCOL["shared_stream_budget_px"]:
            if radius <= budget and val > best.get(budget, {}).get("separation_rms_m", -1.0):
                best[budget] = dict(
                    left=records[a]["label"],
                    right=records[b]["label"],
                    radius_px=radius,
                    separation_rms_m=val,
                    common_midpoint_uv_px=((visible[a] + visible[b]) / 2).tolist(),
                    largest_separation_m=float(np.linalg.norm(world[a] - world[b], axis=1).max()),
                )
    names = {"nominal"} | {p[k] for p in best.values() for k in ("left", "right")}
    write_json(
        OUT / "feasible-pair-exact-grid.json",
        dict(
            seed=PROTOCOL["seed"],
            case=PROTOCOL["exact_scenario"],
            generation="Interpolate first contact position and all launch velocities between the nominal and each of four precomputed exact-clock fits; propagate a new continuous rally.",
            fractions=fractions.tolist(),
            candidate_count=1 + 4 * (len(fractions) - 1),
            accepted_count=len(records),
            pair_count=total,
            states=[r for r in records if r["label"] in names],
            best=best,
        ),
    )


def verify(interior=False, exact=False, grid=False):
    """Read just the archived launch numbers and the common observations, then integrate afresh."""
    from matplotlib.figure import Figure
    from scipy.optimize import minimize_scalar

    data_file = (
        "feasible-pair-exact-grid.json"
        if grid
        else "feasible-pair-exact.json" if exact else "feasible-pair.json"
    )
    proof = json.loads((OUT / data_file).read_text(encoding="utf8"))
    case = observed_only(exact)
    if interior:
        nominal = next(r for r in proof["states"] if r["label"] == "nominal")
        position = np.array(nominal["states"])[0, :3].copy()
        v0 = np.array(nominal["states"])[:, 3:].copy()
        tau0 = np.array(nominal["clock"]).copy()
        epsilon = PROTOCOL["interior_fraction_toward_nominal"]
        paths = {}
        for record in proof["states"]:
            if "states" not in record:
                continue
            launch = np.array(record["states"])
            clock = (1 - epsilon) * np.array(record["clock"]) + epsilon * tau0
            pos = (1 - epsilon) * launch[0, :3] + epsilon * position
            vel = (1 - epsilon) * launch[:, 3:] + epsilon * v0
            xyz = np.empty((len(case.score_time), 3))
            states = []
            for j, t in enumerate(clock):
                stop = clock[j + 1] if j < 2 else case.score_time[-1]
                states.append(np.r_[pos, vel[j]].tolist())
                sol = reference_motion(states[-1], stop - t, record["k"][j])
                take = (np.searchsorted(clock, case.score_time, side="right") - 1) == j
                xyz[take] = sol(case.score_time[take] - t)[:3].T
                pos = sol(stop - t)[:3]
            record.update(clock=clock.tolist(), states=states)
            paths[record["label"]] = xyz
        for entry in proof["best"].values():
            if entry is None:
                continue
            a, b = paths[entry["left"]], paths[entry["right"]]
            uv = 0.5 * (case.camera.project(a[case.fit_mask]) + case.camera.project(b[case.fit_mask]))
            entry["common_midpoint_uv_px"] = uv.tolist()
            entry["separation_rms_m"] = rms(a - b)
    checks = {}
    for budget, entry in proof["best"].items():
        if not entry:
            continue
        observed = np.array(entry["common_midpoint_uv_px"])
        evidence = {}
        paths = []
        common = case.observations.uv.copy()
        common[case.fit_mask] = observed
        midpoint_case = replace(case, observations=replace(case.observations, uv=common))
        for name in (entry["left"], entry["right"]):
            record = next(x for x in proof["states"] if x["label"] == name)
            launch = np.array(record["states"])
            clock = np.array(record["clock"])
            k = np.array(record["k"])
            assert np.all(k == 0.217) and all(
                w.earliest_s <= t <= w.latest_s for t, w in zip(clock, case.observations.contacts)
            )
            xyz = np.zeros((len(case.score_time), 3))
            clearance = []
            seams = []
            margins = []
            minz = []
            final_cross = None
            for j, (tau, v) in enumerate(zip(clock, launch)):
                stop = clock[j + 1] if j < 2 else case.score_time[-1]
                sol = reference_motion(v, stop - tau, k[j])
                owner = np.searchsorted(clock, case.score_time, side="right") - 1
                take = owner == j
                xyz[take] = sol(case.score_time[take] - tau)[:3].T
                end = sol(stop - tau)[:3]
                minz.append(float(min(v[2], end[2])))
                foot = case.observations.feet_xy_m[j]
                slope = (case.camera.center[:2] - foot) / case.camera.center[2]
                distance = lambda h: np.linalg.norm(v[:3] - np.r_[foot + slope * h, 1.4 + h])
                # Independent scalar minimization, including both allowed endpoints.
                minim = minimize_scalar(distance, bounds=(0, 0.35), method="bounded")
                margins.append(1.5 - min(distance(0), distance(0.35), minim.fun))
                if j < 2:
                    seams.append(float(np.linalg.norm(end - launch[j + 1, :3])))
                    side = np.sign(
                        case.observations.feet_xy_m[j, 0] - case.observations.feet_xy_m[j + 1, 0]
                    )
                    assert side * v[0] > 0 and -side * end[0] > 0
                if end[0] * v[0] < 0:
                    at = sol(brentq(lambda t: sol(t)[0], 0, stop - tau))[:3]
                    clear = float(at[2] - net_height(at[1]))
                    if j < 2:
                        clearance.append(clear)
                    else:
                        final_cross = clear
            pixels = case.camera.project(xyz[case.fit_mask])
            radius = np.linalg.norm(pixels - observed, axis=1)
            assert (
                len(clearance) == 2
                and min(clearance) >= (0.003 if interior else 0.003 - 1e-4)
                and min(minz) > 0
                and min(margins) >= (0 if interior else -1e-4)
            )
            assert radius.max() <= int(budget) + 1e-6 and max(seams) < 1e-6
            fit = SimpleNamespace(launches=launch, contact_times_s=clock, k=k)
            evidence[name] = dict(
                maximum_shared_pixel_error_px=float(radius.max()),
                pixel_rmse_px=rms(pixels - observed),
                scored_training_frames=len(radius),
                maximum_seam_m=max(seams),
                minimum_height_m=min(minz),
                independent_body_slack_m=margins,
                net_clearances_m=clearance,
                unconfirmed_final_clearance_m=final_cross,
                selected_mixture_deviance_on_shared_input=objective(
                    midpoint_case, fit, "feet_posture_white"
                ),
            )
            paths.append(xyz)
        separation = rms(paths[0] - paths[1])
        assert abs(separation - entry["separation_rms_m"]) < 1e-6
        checks[budget] = dict(
            members=evidence,
            separation_rms_m=separation,
            minimax_lower_bound_m=separation / 2,
            max_single_time_separation_m=float(np.linalg.norm(paths[0] - paths[1], axis=1).max()),
        )
        if interior:
            checks[budget].update(
                common_midpoint_uv_px=observed.tolist(),
                clocks_and_launches={
                    r["label"]: dict(launches=r["states"], k=r["k"], clock=r["clock"])
                    for r in proof["states"]
                    if r["label"] in (entry["left"], entry["right"])
                },
                fraction_toward_nominal=PROTOCOL["interior_fraction_toward_nominal"],
            )
        if budget == "3" and interior and not grid:
            fig = Figure(figsize=(9.3, 3.6), layout="constrained")
            a, b = fig.subplots(1, 2)
            for path, name, color in zip(paths, ("Flight A", "Flight B"), ("#277284", "#a95b32")):
                a.plot(path[:, 0], path[:, 2], ".-", color=color, label=name, ms=3)
                err = np.linalg.norm(case.camera.project(path[case.fit_mask]) - observed, axis=1)
                b.plot(
                    case.score_time[case.fit_mask],
                    err,
                    "o",
                    color=color,
                    ms=3,
                    markerfacecolor="none" if name == "Flight B" else color,
                )
            a.plot([0, 0], [0, 1.524], "k-", lw=2)
            a.set(xlabel="Court length coordinate (m)", ylabel="Height (m)", title="Two feasible rallies")
            b.axhline(3, color="#444", ls="--", lw=1)
            b.set(
                xlabel="Shared observation time (s)",
                ylabel="Error to the same pixel (px)",
                title="Absolute errors coincide at every training time",
                ylim=(0, 3.25),
            )
            for ax in (a, b):
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(alpha=0.2)
            a.legend()
            fig.savefig(OUT / ("shared-pixels-exact.png" if exact else "shared-pixels.png"), dpi=160)
    stem = "strict-pair-certificate" if interior else "pair-certificate"
    suffix = "-exact-grid" if grid else "-exact" if exact else ""
    write_json(OUT / (stem + suffix + ".json"), checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exact", action="store_true", help="supply exact contact times and reuse the four 3-px directions"
    )
    parser.add_argument(
        "--verify", action="store_true", help="verify stored pairs without any candidate refits"
    )
    args = parser.parse_args()
    if not args.verify:
        main(args.exact)
    with threadpool_limits(limits=1):
        verify(exact=args.exact)
        verify(interior=True, exact=args.exact)
        if args.exact:
            exact_segments()
            verify(interior=True, exact=True, grid=True)
