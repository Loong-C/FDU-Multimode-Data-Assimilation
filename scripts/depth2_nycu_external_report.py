"""Summarize independent external measurements and plot stability and accuracy on matched timestamps."""

import numpy as np

from scripts.depth2_nycu_external_confirm import DEST, locked
from scripts.depth2_nycu_develop import OUT, read_json, write_json
from scripts.depth2_nycu_report import gates
from scripts.depth2_nycu_holdout import paired
from scripts.depth2_nycu_field import predict


def event_influence(lock):
    """Use only already archived left fits and clocks to describe when the landing factor was active."""
    body = lock["protocol"]["unassisted_comparison"]
    development = read_json(OUT / "external-event-development.json")["trials"]
    rows = {}
    for key, meta in lock["index"].items():
        role, group = meta["role"], meta["group"]
        if role not in ("test", "dev") or key in lock["excluded"]:
            continue
        z = (
            read_json(DEST / "left" / (key + ".json"))["scenarios"]["native"]["nominal"][body]
            if role == "test"
            else development[key]["methods"][body]["fit"]
        )
        if z["status"] != "ok":
            continue
        prior = lock["priors"][str(group)]
        tm = (meta["frames"] - 1) / 120
        s = predict(z, [tm])[0]
        lower = prior["contact_marker_height_m"]
        upper = lower + max(-s[5], 0.0) / 120
        rows[key] = dict(
            role=role,
            group=group,
            association=z["start_anchor"],
            k=z["k"],
            end_height_m=float(s[2]),
            window_violation_m=float(max(0, lower - s[2], s[2] - upper)),
        )
    by_role = {}
    for role in ("dev", "test"):
        subset = [r for r in rows.values() if r["role"] == role]
        v = np.array([r["window_violation_m"] for r in subset])
        by_role[role] = dict(
            flights=len(v),
            violate_over_2cm=int((v > 0.02).sum()),
            violation_median_m=float(np.median(v)),
            max_violation_m=float(v.max()),
            association={
                str(k): sum(r["association"] == k for r in subset) for k in ("wrist", "foot", None)
            },
        )
    return dict(by_role=by_role, flights=rows)


def matched_ablations(report, main, body, seed):
    """Compare nested models within each observation budget on previously scored timestamps."""
    rows = list(report["trials"].values())
    out = {}
    for a, b in [
        ("frozen", "fixed"),
        ("fixed", "robust"),
        ("robust", body),
        ("fixed", body),
        ("frozen", body),
        ("fixed", "event"),
        ("robust", "robust_event"),
        (body, main),
        ("event", "robust_event"),
        ("robust_event", main),
        ("event", main),
    ]:
        for trial in rows:
            for name in (a, b):
                r = trial["methods"][name]["score"]
                if (r["n"], r["nr"]) != (r["target"], r["target_r"]):
                    raise ValueError("Cannot compare methods without archived pairwise timestamp masks")
        out[f"{a} -> {b}"] = paired(rows, b, a, 10000, seed)
    return out


def summarize():
    lock = locked()
    report = read_json(DEST / "scores.json")
    main = lock["protocol"]["primary"]
    body = lock["protocol"]["unassisted_comparison"]
    extra = gates(dict(lock, protocol=dict(lock["protocol"], primary=body)), report)
    budgets = [t["reference_noise"] for t in report["trials"].values()]
    detailed = {}
    for m in lock["protocol"]["methods"]:
        rr = [r["methods"][m]["score"] for r in report["trials"].values() if r["methods"][m]["score"]["n"]]
        alln = sum(q["n"] for q in rr)
        row = {
            k.replace("_sse", "_rmse_m"): float(np.sqrt(sum(q[k] for q in rr) / alln))
            for k in ("height_sse", "ray_sse", "transverse_sse")
        }
        for k in ("start_error_m", "end_error_m"):
            errors = [q[k] for q in rr if q[k] is not None]
            row[k] = dict(n=len(errors), rms=float(np.sqrt(np.mean(np.square(errors)))) if errors else None)
        n = sum(q["speed_n"] for q in rr)
        row.update(
            speed_rmse_mps=float(np.sqrt(sum(q["speed_sse"] for q in rr) / n)) if n else None,
            speed_frames=n,
            off_image_right=sum(q["right_outside"] for q in rr),
        )
        detailed[m] = row
    data = dict(
        unassisted=extra,
        metrics=detailed,
        matched_ablations=matched_ablations(report, main, body, lock["protocol"]["bootstrap_seed"]),
        left_event_activity=event_influence(lock),
        raw_frames=sum(v["frames"] for v in report["trials"].values()),
        right_missing=sum(v["right_missing"] for v in report["trials"].values()),
        reference_missing=sum(v["reference_missing"] for v in report["trials"].values()),
        reference_rms_m=float(
            np.sqrt(sum(v["sum_variance"] for v in budgets) / sum(v["n"] for v in budgets))
        ),
    )
    write_json(DEST / "diagnostics.json", data)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2), layout="constrained")
    style = {
        "frozen": ("Frozen", "#777e88"),
        "robust_event": ("Drag + landing", "#b57835"),
        body: ("Player + drag", "#4f79a0"),
        main: ("Player + drag + landing", "#087f69"),
    }
    for i, (m, (label, color)) in enumerate(style.items()):
        dd = report["methods"][m]["by_date"]
        for ax, field, ylabel in (
            (axes[0], "xyz", "3D RMSE (m)"),
            (axes[1], "right", "Independent right RMSE (px)"),
        ):
            xx = np.arange(3) + (i - 1.5) * 0.18
            ax.bar(xx, [dd[str(g)][field] for g in range(3)], 0.17, color=color, label=label)
            ax.set_xticks(range(3), ["May 9", "May 24", "June 16"])
            ax.set_ylabel(ylabel)
    axes[0].legend(fontsize=7)
    for m, (label, color) in style.items():
        if m not in lock["protocol"]["stress"]["methods"]:
            continue
        vals = []
        for amp in (1, 2, 3):
            vals.append(
                max(
                    r[m]["p90_flight_rms_m"]
                    for k, r in report["finite_stability"].items()
                    if k.endswith("/" + str(amp))
                )
            )
        axes[2].plot([1, 2, 3], vals, marker="o", lw=1.7, color=color, label=label)
    axes[2].set(
        xlabel="Finite center displacement (px)",
        ylabel="Worst pattern P90 path change (m)",
        xticks=[1, 2, 3],
    )
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(DEST / "external-comparison.png", dpi=170)
    plt.close(fig)
    print("Unassisted", extra["accuracy"], extra["stability_pass"])


if __name__ == "__main__":
    summarize()
