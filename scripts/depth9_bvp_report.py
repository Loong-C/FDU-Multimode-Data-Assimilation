"""Common-time comparisons and diagnostics for the endpoint-coordinate control."""
import csv

from matplotlib.figure import Figure
import numpy as np

from badminton.depth2_cases import ROOT, create_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest


OUT = ROOT/"results/depth9/bvp"


def array(row, count):
    return np.array([p if p is not None else [np.nan]*3 for p in row.get("prediction_m", [None]*count)])


def main():
    data = read(OUT/"development.json")
    details = []
    for scenario in ("manual_clean", "combined"):
        for seed in range(87001, 87025):
            case = create_case(seed, scenario)
            rows = [r for r in data["rows"] if r["seed"] == seed and r["scenario"] == scenario]
            predictions = {r["method"]:array(r, len(case.score_time)) for r in rows}
            common = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in predictions.values()])
            rays = case.true_states[:, :3]-case.true_camera.center
            rays /= np.linalg.norm(rays, axis=1)[:, None]
            short = common&(case.owner == 1)
            for row in rows:
                delta = predictions[row["method"]]-case.true_states[:, :3]
                radial = np.sum(delta*rays, axis=1)
                change = predictions[row["method"]]-predictions["feet_posture_white"]
                own = np.isfinite(change).all(axis=1)
                details.append(dict(seed=seed, scenario=scenario, method=row["method"],
                    planned=row["planned"], available=row["available"], common=int(common.sum()),
                    common_xyz_sse=float(np.sum(delta[common]**2)), common_radial_sse=float(np.sum(radial[common]**2)),
                    common_short_available=int(short.sum()), common_short_radial_sse=float(np.sum(radial[short]**2)),
                    paired_with_frozen=int(own.sum()), frozen_path_change_m=float(np.linalg.norm(change[own])/np.sqrt(own.sum())) if own.any() else None))
    common_rows = []
    for scenario in ("manual_clean", "combined"):
        for method in ("baseline", "feet_posture_white", "bvp_mixture", "bvp_mixture_net"):
            rows = [r for r in details if r["scenario"] == scenario and r["method"] == method]
            n = sum(r["common"] for r in rows)
            nshort = sum(r["common_short_available"] for r in rows)
            common_rows.append(dict(scenario=scenario, method=method, common_frames=n,
                own_available=sum(r["available"] for r in rows), planned=sum(r["planned"] for r in rows),
                common_xyz_rmse_m=float(np.sqrt(sum(r["common_xyz_sse"] for r in rows)/n)),
                common_radial_rmse_m=float(np.sqrt(sum(r["common_radial_sse"] for r in rows)/n)),
                common_short_radial_rmse_m=float(np.sqrt(sum(r["common_short_radial_sse"] for r in rows)/nshort)),
                p90_common_rally_rmse_m=float(np.quantile([np.sqrt(r["common_xyz_sse"]/r["common"]) for r in rows], .9)),
                maximum_path_change_from_frozen_m=max(r["frozen_path_change_m"] for r in rows)))
    with (OUT/"common-time-summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(common_rows[0]))
        writer.writeheader()
        writer.writerows(common_rows)
    evidence = read(OUT/"verification.json")
    files = ["scripts/depth9_bvp_report.py", "results/depth9/bvp/development.json", "results/depth9/bvp/verification.json"]
    write_json(OUT/"common-time-summary.json", dict(rows=common_rows, per_rally=details,
        source_hashes={p:source_digest(ROOT/p) for p in files}))
    fig = Figure(figsize=(11, 4), layout="constrained")
    a, b = fig.subplots(1, 2)
    labels = ("Original", "Frozen", "BVP", "BVP + soft net")
    methods = ("baseline", "feet_posture_white", "bvp_mixture", "bvp_mixture_net")
    x = np.arange(4)
    for scenario, offset, label in (("manual_clean", -.18, "Correct model; 1563 common times"),
                                    ("combined", .18, "Combined stress; 1525 common times")):
        rows = [next(r for r in common_rows if r["scenario"] == scenario and r["method"] == m) for m in methods]
        a.bar(x+offset, [r["common_xyz_rmse_m"] for r in rows], .34, label=label)
    a.set(xticks=x, xticklabels=labels, ylabel="Common-time 3D RMSE (m)", title="Coordinate change preserves the statistical model")
    a.legend(fontsize=8)
    x = np.arange(3)
    b.bar(x-.18, [r["original_scaled_condition_number"] for r in evidence["rows"]], .34, label="Launch coordinates")
    b.bar(x+.18, [r["endpoint_scaled_condition_number"] for r in evidence["rows"]], .34, label="Endpoint coordinates")
    b.set(xticks=x, xticklabels=[str(r["seed"]) for r in evidence["rows"]], ylabel="Scaled, whitened Jacobian condition number",
          title="Numerical conditioning improves, information does not")
    b.legend(fontsize=8)
    fig.savefig(OUT/"coordinate-control.png", dpi=160)


if __name__ == "__main__":
    main()
