"""Summarize bounded-pixel refits without changing their experiment seal."""

import csv
import json

from matplotlib.figure import Figure
import numpy as np

from badminton.depth2_cases import ROOT, create_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import source_digest


OUT = ROOT/"results/depth4/pixel-audit"


def main():
    rows = json.loads((OUT/"runs.json").read_text())
    directions = json.loads((OUT/"directions.json").read_text())
    keys = sorted({(r["seed"], r["method"], r["amplitude_px"]) for r in rows})
    summary = []
    for seed, method, amplitude in keys:
        selected = [r for r in rows if (r["seed"], r["method"], r["amplitude_px"]) == (seed, method, amplitude)]
        worst = max(selected, key=lambda r: r["path_change_rms_m"])
        summary.append(dict(seed=seed, method=method, amplitude_px=amplitude,
            worst_searched_rms_m=worst["path_change_rms_m"], direction_source=worst["direction_source"],
            sign=worst["sign"], maximum_point_m=max(r["maximum_point_change_m"] for r in selected),
            radial_rms_of_worst_rms_m=worst["radial_change_rms_m"],
            transverse_rms_of_worst_rms_m=worst["transverse_change_rms_m"],
            nominal_truth_rmse_m=worst["nominal_truth_rmse_m"],
            perturbed_truth_rmse_m=worst["changed_truth_rmse_m"],
            repeated_planned=sum(r["planned"] for r in selected),
            repeated_available=sum(r["available"] for r in selected)))
    with (OUT/"summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    # A shared, observed-input challenge. Both methods see exactly the same
    # changed centers; truth is used only to draw the reference and score it.
    seed, source, sign, amplitude = 87001, "feet_posture_white", -1, 3
    direction = next(d for d in directions if d["seed"] == seed and d["method"] == source)
    case = create_case(seed, "manual_clean")
    t, center = case.score_time, case.true_camera.center
    fig = Figure(figsize=(12.5, 4), layout="constrained")
    axes = fig.subplots(1, 3)
    delta = np.asarray(direction["direction"])*sign*amplitude
    used = case.fit_mask
    axes[0].plot(t[used], delta[used, 0], "o-", ms=2.5, label="Horizontal")
    axes[0].plot(t[used], delta[used, 1], "o-", ms=2.5, label="Vertical")
    axes[0].plot(t[used], np.linalg.norm(delta[used], axis=1), ":", label="Vector magnitude")
    axes[0].set(xlabel="Time (s)", ylabel="Changed ball center (px)", ylim=(-3.25, 3.25),
                title="Every observed center moves at most 3 px")
    axes[0].legend(fontsize=8)
    truth_range = np.linalg.norm(case.true_states[:, :3]-center, axis=1)
    axes[1].plot(t, truth_range, "k-", lw=2, label="Truth")
    for method, label, color in (("baseline", "Old", "#c17137"), ("feet_posture_white", "New", "#247e9c")):
        archive = np.load(OUT/f"jacobian-{seed}-{method}.npz")
        nominal = archive["nominal_prediction_m"]
        row = next(r for r in rows if (r["seed"], r["direction_source"], r["method"], r["sign"], r["amplitude_px"])
                   == (seed, source, method, sign, amplitude))
        changed = np.asarray(row["prediction_m"])
        axes[1].plot(t, np.linalg.norm(nominal-center, axis=1), "--", c=color, label=f"{label}, nominal")
        axes[1].plot(t, np.linalg.norm(changed-center, axis=1), c=color, label=f"{label}, changed pixels")
        axes[2].plot(t, np.linalg.norm(changed-nominal, axis=1), c=color, label=label)
    axes[1].set(xlabel="Time (s)", ylabel="Distance from camera (m)", title="Both methods see the same pixel changes")
    axes[1].legend(fontsize=8)
    axes[2].set(xlabel="Time (s)", ylabel="3D position change (m)", title="Movement at identical video times")
    axes[2].legend(fontsize=8)
    for ax in axes:
        for clock in case.true_contact_times[1:]:
            ax.axvline(clock, c="#aaa", lw=.7, ls=":")
    fig.savefig(OUT/"87001-shared-input.png", dpi=165)
    write_json(OUT/"report-manifest.json", dict(
        sources={name:source_digest(ROOT/name) for name in ["scripts/depth4_pixel_report.py",
                  "badminton/depth2_cases.py"]},
        inputs={name:source_digest(OUT/name) for name in ["runs.json", "directions.json", "protocol.json"]},
        scope="Three development rallies, not independent validation; each finite refit uses original score timestamps.",
        table="Maximum over two independently constructed observed-input shapes and both signs; not a nonlinear global bound."))


if __name__ == "__main__":
    main()
