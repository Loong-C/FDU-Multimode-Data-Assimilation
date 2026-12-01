"""Development-only accuracy and full-refit finite sensitivity for selective spatial regularization."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import create_case, ROOT, SCENARIOS
from badminton.depth4_stability import fit_stability_rally
from badminton.inverse import LOWER, UPPER
from badminton.posterior import flight_states
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator
from scripts.depth2_stability import perturb
from scripts.depth2_weak_pixels import amplified_direction


OUT = ROOT / "results/depth4/stability"
OLD = ("baseline", "feet_posture_white")
METHODS = (
    *OLD,
    "foot_iso",
    "foot_weak",
    "speed_all",
    "speed_end",
    "weak_and_speed",
    "gp07",
    "gp15",
    "gp30",
    "gp_mix",
    "affine15",
    "affine30",
    "reach_xy",
    "reach_xyz",
)
STRESS = (
    "whole_translation",
    "short_block",
    "short_translation",
    "independent_jitter",
    "weak_plus",
    "weak_minus",
)


def terminal_modes(args):
    """Exact competitors changing only final outgoing velocity; no foot or hit clock changes."""
    seed, scenario = args
    if not 87001 <= seed <= 87024:
        raise ValueError("Only the original development seed group is permitted")
    with threadpool_limits(limits=1):
        case = create_case(seed, scenario)
        fit = fit_estimator("feet_posture_white", case)
        if fit.segment_status[-1] != "ok":
            return dict(seed=seed, scenario=scenario, status=fit.segment_status[-1])
        t = case.observations.times_s
        use = t >= fit.contact_times_s[-1]
        observed = case.fit_mask[use]
        dt = t[use] - fit.contact_times_s[-1]
        state = fit.launches[-1]
        drag = fit.k[-1]

        def profile(v):
            pos = flight_states(np.r_[state[:3], v], dt, drag)[:, :3]
            return pos, case.camera.project(pos[observed])

        v = state[3:]
        _, uv = profile(v)
        numerical = [(profile(v + 0.001 * axis), profile(v - 0.001 * axis)) for axis in np.eye(3)]
        P = np.column_stack([((plus[0] - minus[0]) / 0.002).ravel() for plus, minus in numerical])
        A = np.column_stack([((plus[1] - minus[1]) / 0.002).ravel() for plus, minus in numerical])
        _, s, vt = np.linalg.svd(A, full_matrices=False)
        root = vt.T / np.maximum(s, 1e-10)
        _, _, modes = np.linalg.svd(P @ root, full_matrices=False)
        direction = root @ modes[0]
        direction /= np.linalg.norm(direction)
        rows = []
        for budget in (1.0, 2.0, 3.0):
            states = []
            velocities = []
            for sign in (-1.0, 1.0):
                lo, hi = 0.0, 80.0
                for _ in range(35):
                    amount = (lo + hi) / 2
                    changed = v + sign * amount * direction
                    xyz, pixels = profile(changed)
                    allowed = (
                        np.all(changed >= LOWER[3:])
                        and np.all(changed <= UPPER[3:])
                        and np.min(xyz[:, 2]) >= 0
                        and np.max(np.linalg.norm(pixels - uv, axis=1)) <= budget
                    )
                    if allowed:
                        lo = amount
                    else:
                        hi = amount
                velocities.append((v + sign * lo * direction).tolist())
                xyz, pixels = profile(velocities[-1])
                states.append((xyz, pixels))
            paths = [p for p, _ in states]
            pixels = [q for _, q in states]
            # Each signed alternative is within budget from the nominal
            # projected ball centers; they may be 2*budget apart from each other.
            midpoint = (pixels[0] + pixels[1]) / 2
            rows.append(
                dict(
                    amplitude_px=budget,
                    competing_launch_velocities_m_s=velocities,
                    max_difference_from_common_pixel_midpoint=float(
                        np.max(np.linalg.norm(pixels[0] - midpoint, axis=1))
                    ),
                    tail_separation_rms_m=float(np.linalg.norm(paths[0] - paths[1]) / np.sqrt(len(dt))),
                    tail_separation_peak_m=float(np.max(np.linalg.norm(paths[0] - paths[1], axis=1))),
                    rally_separation_rms_m=float(np.linalg.norm(paths[0] - paths[1]) / np.sqrt(len(t))),
                )
            )
        return dict(
            seed=seed,
            scenario=scenario,
            status="ok",
            tail_times=len(dt),
            observed_times=int(observed.sum()),
            launch_position_m=state[:3].tolist(),
            final_clock_s=float(fit.contact_times_s[-1]),
            drag_per_m=float(drag),
            unit_velocity_direction=direction.tolist(),
            rows=rows,
        )


def predict(case, method):
    try:
        fit = (
            fit_estimator(method, case)
            if method in OLD
            else fit_stability_rally(case.camera, case.observations, case.fit_mask, method)
        )
        return fit, fit.predict(case.score_time)[0], None
    except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as exc:
        return None, np.full((len(case.score_time), 3), np.nan), str(exc)


def metric(delta, mask):
    return float(np.sum(delta[mask] ** 2))


def worker(args):
    seed, scenario, methods, patterns, amps = args
    if not 87001 <= seed <= 87024:
        raise ValueError("Only the original development seed group is permitted")
    with threadpool_limits(limits=1):
        case = create_case(seed, scenario)
        fits = {m: predict(case, m) for m in methods}
        direction = None
        if any(p.startswith("weak_") for p in patterns):
            direction, _ = amplified_direction(case, fits["baseline"][0])
        ray = case.true_states[:, :3] - case.true_camera.center
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        results = []
        disk = {}
        if "disks" in patterns:
            if scenario != "manual_clean":
                raise ValueError("Pixel disk directions were constructed for manual_clean only")
            disk = {
                f"disk_{r['method']}_{sign}": s * np.asarray(r["direction"])
                for r in json.loads(
                    (ROOT / "results/depth4/pixel-audit/directions.json").read_text(encoding="utf8")
                )
                if r["seed"] == seed and r["status"] == "ok" and r["method"] in OLD
                for sign, s in (("plus", 1), ("minus", -1))
            }
            if len(disk) != 4:
                raise ValueError(f"Both sealed finite-difference disk directions are required for {seed}")
            for delta in disk.values():
                if (
                    delta.shape != case.observations.uv.shape
                    or not np.isfinite(delta).all()
                    or np.max(np.linalg.norm(delta, axis=1)) > 1.000001
                    or np.any(delta[~case.fit_mask])
                ):
                    raise ValueError("Disk perturbation exceeds the budget or touches a non-fitting frame")
        actual = [p for p in patterns if p != "disks"] + list(disk)
        for pat, amplitude in [("nominal", 0)] + [(p, a) for p in actual for a in amps]:
            if pat == "nominal":
                other = fits
            else:
                if pat in disk:
                    obs = case.observations
                    changed = replace(case, observations=replace(obs, uv=obs.uv + amplitude * disk[pat]))
                elif pat.startswith("weak_"):
                    obs = case.observations
                    uv = obs.uv + (1 if pat == "weak_plus" else -1) * amplitude * direction
                    changed = replace(case, observations=replace(obs, uv=uv))
                else:
                    changed, _ = perturb(case, pat, amplitude)
                other = {m: predict(changed, m) for m in methods}
            finite = lambda a: np.isfinite(a).all(axis=1)
            # Exact same scoring times for all methods and both input versions.
            mask = np.logical_and.reduce([finite(z[1]) for g in (fits, other) for z in g.values()])
            for m, (fit, pos, error) in other.items():
                change = pos - fits[m][1]
                diff = pos - case.true_states[:, :3]
                radial = (ray * diff).sum(axis=1)
                contacts = fit.launches[:, :3] - case.true_launches[:, :3] if fit is not None else None
                row = dict(
                    seed=seed,
                    scenario=scenario,
                    method=m,
                    pattern=pat,
                    amplitude_px=amplitude,
                    error=error,
                    planned=len(mask),
                    available=int(finite(pos).sum()),
                    common=int(mask.sum()),
                    own_available_nominal=int(finite(fits[m][1]).sum()),
                    short_n=int((mask & (case.owner == 1)).sum()),
                    tail_n=int((mask & (case.owner == 2)).sum()),
                    accuracy_sse=metric(diff, mask),
                    short_radial_sse=metric(radial, mask & (case.owner == 1)),
                    tail_sse=metric(diff, mask & (case.owner == 2)),
                    shift_sse=metric(change, mask),
                    tail_shift_sse=metric(change, mask & (case.owner == 2)),
                    shift_los_sse=metric((ray * change).sum(axis=1), mask),
                    peak_shift_m=(
                        float(np.max(np.linalg.norm(change[mask], axis=1))) if mask.any() else None
                    ),
                    contact_rmse_m=(
                        float(np.sqrt(np.sum(contacts**2) / len(contacts)))
                        if contacts is not None
                        else None
                    ),
                )
                if pat in disk:
                    row["direction_sha256_float64le"] = hashlib.sha256(
                        disk[pat].astype("<f8").tobytes()
                    ).hexdigest()
                results.append(row)
        return results


def summary(rows):
    grouped = {}
    for r in rows:
        key = (r["method"], r["pattern"], r["amplitude_px"])
        grouped.setdefault(key, []).append(r)
    out = []
    for (method, pat, amp), group in grouped.items():
        row = dict(method=method, pattern=pat, amplitude_px=amp)
        for f in ("available", "planned", "common", "short_n", "tail_n"):
            row[f] = sum(r[f] for r in group)
        for field, denom in (
            ("accuracy", "common"),
            ("short_radial", "short_n"),
            ("tail", "tail_n"),
            ("shift", "common"),
            ("tail_shift", "tail_n"),
            ("shift_los", "common"),
        ):
            values = [np.sqrt(r[field + "_sse"] / r[denom]) for r in group if r[denom]]
            row[field + "_rms_m"] = (
                float(np.sqrt(sum(r[field + "_sse"] for r in group) / row[denom])) if row[denom] else None
            )
            row[field + "_p90_m"] = float(np.quantile(values, 0.9)) if values else None
        peaks = [r["peak_shift_m"] for r in group if r["peak_shift_m"] is not None]
        row["peak_shift_m"] = max(peaks) if peaks else None
        out.append(row)
    return out


def derive_evidence():
    """Build a paired development summary and figures directly from the stored cold fits."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(study, name):
        return json.loads((OUT / study / (name + ".json")).read_text(encoding="utf8"))

    def by_seed(rows, method, key):
        return np.array(
            [
                sum(r[key] for r in rows if r["seed"] == seed and r["method"] == method)
                for seed in sorted({r["seed"] for r in rows})
            ]
        )

    nominal = {}
    for study in ["pilot", "reach-nominal", "gp-nominal", "affine-nominal", "mixture-nominal"]:
        rows = [r for r in read(study, "runs") if r["pattern"] == "nominal"]
        nominal[study] = {}
        reference = by_seed(rows, "feet_posture_white", "accuracy_sse")
        n = by_seed(rows, "feet_posture_white", "common")
        # All scenarios from a seed share one latent rally. Resample seeds as blocks.
        picks = np.random.default_rng(20261202).integers(0, len(n), size=(5000, len(n)))
        for line in summary(rows):
            method = line["method"]
            current = by_seed(rows, method, "accuracy_sse")
            den = n[picks].sum(axis=1)
            change = np.sqrt(current[picks].sum(axis=1) / den) - np.sqrt(reference[picks].sum(axis=1) / den)
            nominal[study][method] = {
                **line,
                "delta_from_selected_rmse_m": float(
                    np.sqrt(current.sum() / n.sum()) - np.sqrt(reference.sum() / n.sum())
                ),
                "delta_paired_seed_bootstrap_95_m": np.quantile(change, [0.025, 0.975]).tolist(),
                "n_seed": len(n),
            }
    disk = {}
    for study in ("disk-all", "mixture-disk"):
        rows = [r for r in read(study, "runs") if r["amplitude_px"] == 3]
        for method in sorted({r["method"] for r in rows}):
            for seed in sorted({r["seed"] for r in rows}):
                group = [r for r in rows if r["method"] == method and r["seed"] == seed]
                assert len(group) == 4
                worst = max(group, key=lambda r: r["shift_sse"] / r["common"])
                rms = lambda field: float(np.sqrt(worst[field + "_sse"] / worst["common"]))
                disk.setdefault(method, {})[seed] = dict(
                    pattern_at_maximum=worst["pattern"],
                    shift_rms_m=rms("shift"),
                    shift_ray_rms_m=rms("shift_los"),
                    truth_rmse_m_at_maximum=rms("accuracy"),
                    peak_shift_m_over_four=max(r["peak_shift_m"] for r in group),
                    available_over_four=sum(r["available"] for r in group),
                    common_over_four=sum(r["common"] for r in group),
                    planned_over_four=sum(r["planned"] for r in group),
                )
    terminal = {}
    for scenario in ("manual_clean", "combined"):
        group = [r for r in read("terminal-velocity", "geometry") if r["scenario"] == scenario]
        entries = []
        for amp in (1, 2, 3):
            selected = [
                v for r in group if r["status"] == "ok" for v in r["rows"] if v["amplitude_px"] == amp
            ]
            separation = [v["tail_separation_rms_m"] for v in selected]
            entries.append(
                dict(
                    amplitude_px=amp,
                    n=len(selected),
                    planned=len(group),
                    median_and_p90_tail_rms_m=np.quantile(separation, [0.5, 0.9]).tolist(),
                    largest_point_separation_m=max(v["tail_separation_peak_m"] for v in selected),
                )
            )
        terminal[scenario] = entries
    write_json(
        OUT / "evidence.json",
        dict(
            nominal=nominal,
            disk_3px=disk,
            terminal=terminal,
            disk_seeds=[87001, 87012, 87018],
            bootstrap_seed=20261202,
        ),
    )

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for i, seed in enumerate((87001, 87012, 87018)):
        ordered = ["feet_posture_white", "gp07", "gp15", "gp30"]
        x = [nominal["gp-nominal"][m]["accuracy_rms_m"] for m in ordered]
        y = [disk[m][seed]["shift_rms_m"] for m in ordered]
        a.plot(x, y, "o-", label=str(seed), color=["#1b6681", "#b8652e", "#617a32"][i])
        if i == 0:
            for xx, yy, label in zip(x, y, ["0", "0.7", "1.5", "3 px"]):
                a.annotate(label, (xx, yy), xytext=(4, 4), textcoords="offset points", fontsize=8)
    a.set(
        xlabel="Nominal 3D RMSE, 24 seeds / 2 scenarios (m)",
        ylabel="Worst 3 px rally shift, four refits (m)",
        title="Cost of downweighting smooth pixel errors",
    )
    a.legend(title="Development seed", fontsize=8)
    for i, (sc, vals) in enumerate(terminal.items()):
        q = np.array([r["median_and_p90_tail_rms_m"] for r in vals])
        x = [r["amplitude_px"] for r in vals]
        color = ["#1b6681", "#b8652e"][i]
        b.plot(x, q[:, 0], "o-", color=color, label=sc + " median")
        b.plot(x, q[:, 1], ":", color=color, label=sc + " P90")
    b.set(
        xlabel="Per-center radius from constructed midpoint (px)",
        ylabel="Competing terminal trajectories, RMS (m)",
        title="Same contact positions, different final velocities",
        xticks=[1, 2, 3],
        ylim=(0, None),
    )
    b.legend(fontsize=8)
    for ax in (a, b):
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "tradeoff.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=8)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--scenarios", choices=SCENARIOS, nargs="+", default=["manual_clean", "combined"])
    cli.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    cli.add_argument(
        "--patterns",
        choices=(*STRESS, "disks"),
        nargs="*",
        default=["independent_jitter", "weak_plus", "weak_minus"],
    )
    cli.add_argument("--seeds", nargs="+", type=int, help="explicit subset of the 24 development seeds")
    cli.add_argument("--amplitudes", type=int, choices=[1, 2, 3], nargs="+", default=[1, 3])
    cli.add_argument("--name", default="pilot")
    cli.add_argument("--geometry-only", action="store_true")
    cli.add_argument(
        "--reproduce", metavar="STUDY", help="load the exact saved arguments from a study folder"
    )
    cli.add_argument(
        "--report",
        action="store_true",
        help="regenerate evidence.json and tradeoff.png from the stored runs",
    )
    args = cli.parse_args()
    if args.report:
        derive_evidence()
        raise SystemExit
    if args.reproduce:
        if "/" in args.reproduce or "\\" in args.reproduce:
            cli.error("Select a study directory by name")
        saved = json.loads((OUT / args.reproduce / "protocol.json").read_text(encoding="utf8"))
        if saved["name"] != args.reproduce:
            cli.error("The study directory and saved run name disagree")
        args = argparse.Namespace(**saved)
    if not 1 <= args.count <= 24 or "baseline" not in args.methods:
        cli.error("Select 1–24 development seeds and include the frozen baseline")
    folder = OUT / args.name
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "protocol.json", vars(args))
    if args.geometry_only:
        jobs = [
            (seed, sc) for seed in (args.seeds or range(87001, 87001 + args.count)) for sc in args.scenarios
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            geometries = list(pool.map(terminal_modes, jobs))
        write_json(folder / "geometry.json", geometries)
        raise SystemExit
    seeds = args.seeds or range(87001, 87001 + args.count)
    jobs = [
        (seed, sc, args.methods, args.patterns, args.amplitudes) for seed in seeds for sc in args.scenarios
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for part in pool.map(worker, jobs):
            rows.extend(part)
            print(part[0]["seed"], part[0]["scenario"], flush=True)
    write_json(folder / "runs.json", rows)
    write_json(folder / "summary.json", summary(rows))
