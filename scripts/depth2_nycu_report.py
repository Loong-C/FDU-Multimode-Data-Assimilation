"""Compute gate decisions and development stratification from sealed artifacts; no tuning."""

import argparse

import numpy as np

from scripts.depth2_nycu_develop import DEV, OUT, RAW, ROOT, dev_input, pool, read_json, write_json
from scripts.depth2_nycu_appearance import from_images, read_images
from scripts.depth2_nycu_deployment import perturb
from scripts.depth2_nycu_holdout import as_input, check_seal, left_record
from scripts.depth2_nycu_landmark import corrected
from scripts.depth_nycu_fit import digest, stream


def development_groups(raw):
    c = read_json(DEV)
    old = read_json(ROOT / "results/depth-study/nycu/training.json")["training"]
    base, lm = read_json(OUT / "development.json"), read_json(OUT / "landmark-development.json")
    fs = {key: dev_input(raw, key, OUT / "features-dev", old) for key in c["development_ids"]}
    variables = dict(
        speed={k: np.linalg.norm(f["theta"][3:]) for k, f in fs.items()},
        tilt={k: float(np.mean(f["tilt"])) for k, f in fs.items()},
    )
    result = {}
    for var, vals in variables.items():
        middle = float(np.median(list(vals.values())))
        for greater in (False, True):
            ids = [k for k, v in vals.items() if (v > middle) == greater]
            summary = {}
            for m in ("constant", "extent", "phase_control", "raw_landmark_field"):
                rr = (
                    [lm["folds"][k]["kinematic_0.25_field"]["score"] for k in ids]
                    if m == "raw_landmark_field"
                    else [base["flights"][k]["methods"][m]["score"] for k in ids]
                )
                summary[m] = pool(rr)
            result[var + ("_high" if greater else "_low")] = dict(boundary=middle, ids=ids, methods=summary)
    return result


def roi_check(raw, locked):
    """Re-extract all native 2px test perturbations, compare effective corrected and requested center motion."""
    pro = locked["protocol"]
    options = pro["methods"][pro["primary"]]["landmark"]
    coeff = np.asarray(locked["trained"]["landmark"][str(options["phase"])])
    stats = {}
    for key in pro["test"]:
        record = left_record(key, locked)["scenarios"]["native"]
        cam, _, t, seen, uv = stream(raw / key, "L")
        frames = read_images(raw / key, t)
        orig = as_input(cam, t, seen, uv, from_images(frames, seen, uv), key)
        baseline = corrected(orig, coeff, options["phase"], options["blend"])["uv"]
        assert digest(orig["blobs"]) == record["nominal_roi_digest"]
        for j, pat in enumerate(pro["stress"]["patterns"]):
            moved = perturb(orig, pat, 2, pro["stress"]["direction_seed_base"] + 100 * int(key) + j)
            blobs = from_images(frames, seen, moved)
            assert digest(blobs) == record["changes"][pat]["2"]["roi_digest"]
            f = as_input(cam, t, seen, moved, blobs, key)
            effective = corrected(f, coeff, options["phase"], options["blend"])["uv"]
            take = np.linalg.norm(moved - uv, axis=1) > 0.5
            delta = effective - baseline
            part = stats.setdefault(pat, dict(n=0, requested_sse=0.0, effective_sse=0.0, stable_both=0))
            part["n"] += int(take.sum())
            part["requested_sse"] += float(np.square((moved - uv)[take]).sum())
            part["effective_sse"] += float(np.square(delta[take]).sum())
            both = np.array([a is not None and b is not None for a, b in zip(orig["blobs"], blobs)])
            part["stable_both"] += int((take & both).sum())
    for v in stats.values():
        v["requested_rms_px"] = float(np.sqrt(v["requested_sse"] / v["n"]))
        v["effective_rms_px"] = float(np.sqrt(v["effective_sse"] / v["n"]))
    return stats


def gates(locked, scores):
    name = locked["protocol"]["primary"]
    goal = locked["acceptance"]
    stability = locked["stability_acceptance"]
    candidate = scores["methods"][name]
    xy, r = (candidate["paired"][k] for k in ("xyz_m", "right_px"))
    band = candidate["interval"]
    ref = scores["methods"]["frozen"]
    physical = dict(
        xyz_ratio=xy["candidate"] / xy["baseline"],
        right_ratio=r["candidate"] / r["baseline"],
        common_xyz=xy["common"],
        common_right=r["common"],
        coverage=band["hit"] / band["target"],
        width_m=band["mean_width_m"],
        xyz_difference_95=xy["bootstrap95"],
        right_difference_95=r["bootstrap95"],
    )
    target_xyz = sum(row["methods"]["frozen"]["score"]["target"] for row in scores["trials"].values())
    target_right = sum(row["methods"]["frozen"]["score"]["target_r"] for row in scores["trials"].values())
    physical["checks"] = dict(
        xyz=physical["xyz_ratio"] <= goal["target_xyz_rmse_ratio"],
        right=physical["right_ratio"] <= goal["target_right_image_rmse_ratio"],
        full_coverage=xy["common"] == target_xyz and r["common"] == target_right,
        intervals=physical["coverage"] >= goal["minimum_pointwise_90_interval_coverage"],
        bootstrap=xy["bootstrap95"][1] < goal["improvement_bootstrap_upper_bound_m"],
    )
    sensitivity = {}
    for key, row in scores["finite_stability"].items():
        v, b = row[name], row["frozen"]
        amplitude = int(key.split("/")[-1])
        ratio = v["mean_square_change"] / b["mean_square_change"] if b["mean_square_change"] else None
        lim = stability.get(f"p90_rally_path_change_at_{amplitude}px_max_m")
        checks = dict(
            absolute=lim is None or v["p90_flight_rms_m"] <= lim,
            coverage=v["n"] >= b["n"] and v["n"] >= stability["available_fraction_min"] * v["target"],
            relative=(
                (ratio is not None and ratio <= stability["mean_squared_change_ratio_max"])
                or v["p90_flight_rms_m"] <= stability["small_p90_exception_m"]
            ),
        )
        sensitivity[key] = dict(
            p90=v["p90_flight_rms_m"], baseline_p90=b["p90_flight_rms_m"], ratio=ratio, checks=checks
        )
    return dict(
        accuracy=physical,
        finite_stability=sensitivity,
        accuracy_pass=all(physical["checks"].values()),
        stability_pass=all(all(row["checks"].values()) for row in sensitivity.values()),
    )


def plot(scores, audit):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    colors = {"frozen": "#788595", "raw_landmark_field": "#087e75", "terminal_assisted": "#b07228"}
    labels = {
        "frozen": "Frozen",
        "raw_landmark_field": "Raw + field",
        "terminal_assisted": "With terminal prior",
    }
    ids = list(scores["trials"])
    for m, color in colors.items():
        rows = [scores["trials"][k]["methods"][m]["score"] for k in ids]
        for ax, metric, n, scale in ((axes[0], "sse", "n", 100.0), (axes[1], "right_sse", "nr", 1.0)):
            ax.plot(
                ids,
                [scale * np.sqrt(r[metric] / r[n]) for r in rows],
                marker=".",
                lw=1.1,
                label=labels[m],
                color=color,
            )
    axes[0].set(ylabel="3D RMSE to stereo (cm)", xlabel="NYCU flight")
    axes[1].set(ylabel="Independent R RMSE (px)", xlabel="NYCU flight")
    for ax in axes[:2]:
        ax.tick_params(axis="x", rotation=50)
    axes[0].legend(fontsize=8)
    for pat, marker in zip(
        ("whole_translation", "short_translation", "short_block", "independent_jitter"), ("o", "v", "s", "d")
    ):
        for m, style in (("frozen", "--"), ("raw_landmark_field", "-")):
            yy = [
                100 * scores["finite_stability"][f"native/{pat}/{i}"][m]["p90_flight_rms_m"]
                for i in (1, 2, 3)
            ]
            axes[2].plot(
                [1, 2, 3],
                yy,
                style,
                marker=marker,
                lw=1.2,
                label=pat.replace("_", " ") if m != "frozen" else None,
                color={"o": "#30587c", "v": "#804381", "s": "#bf6b24", "d": "#008676"}[marker],
            )
    axes[2].set(
        xlabel="Center perturbation (px)",
        ylabel="P90 flight displacement (cm)",
        xticks=[1, 2, 3],
        title="Solid candidate / dashed frozen",
    )
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(OUT / "heldout.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=type(RAW), default=RAW / "vicon_dataset")
    args = parser.parse_args()
    lock = check_seal()
    sc = read_json(OUT / "scores.json")
    audit = gates(lock, sc)
    audit.update(development_groups=development_groups(args.raw), roi_2px=roi_check(args.raw, lock))
    write_json(OUT / "audit.json", audit)
    plot(sc, audit)
    print(audit["accuracy"], audit["stability_pass"])
