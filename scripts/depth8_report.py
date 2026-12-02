"""Report all acquisition-design iterations, including failed surrogates."""
import csv
from hashlib import sha256
from importlib.metadata import version
import platform

from matplotlib.figure import Figure
import numpy as np

from badminton.depth2_cases import ROOT, create_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest


OUT = ROOT/"results/depth8"
DESIGNS = ("mean", "worst", "exchange", "bounded")
LABELS = ("Mean variance", "Greedy worst variance", "Exchange worst variance", "Bounded-response surrogate")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    inputs = [OUT/d/"runs.json" for d in ("view-design", "view-exchange", "bounded-design")]
    nominal, old_changes = [], []
    for path in inputs:
        data = read(path)
        nominal.extend(data["nominal"])
        old_changes.extend(data["changes"])
    audits = [read(OUT/d/"results.json") for d in ("view-challenge", "bounded-challenge")]
    plane = read(OUT/"direction-plane.json")
    challenge = [r for data in audits for r in data["records"]]+plane["records"]
    inputs += [OUT/d/"results.json" for d in ("view-challenge", "bounded-challenge", "bounded-set")]
    inputs += [OUT/"bounded-set/calibration.json", OUT/"direction-plane.json", OUT/"design-verification.json"]
    verified = 0
    for path in inputs:
        data = read(path)
        for name, digest in data.get("source_hashes", {}).items():
            assert source_digest(ROOT/name) == digest, (path, name, "source changed")
            verified += 1
        for name, digest in data.get("binary_sha256", {}).items():
            assert sha256((ROOT/name).read_bytes()).hexdigest() == digest, (path, name, "binary changed")
            verified += 1
    assert all(r["available"] == r["planned"] for r in [*nominal, *old_changes, *challenge])
    assert all(r["paired_available"] == r["planned"] for r in [*old_changes, *challenge])
    pooled = []
    for design in DESIGNS:
        for scenario in ("manual_clean", "combined"):
            rs = [r for r in nominal if r["design"] == design and r["scenario"] == scenario]
            assert len(rs) == 3
            n = sum(r["available"] for r in rs)
            pooled.append(dict(design=design, scenario=scenario, frames=n,
                xyz_rmse_m=float(np.sqrt(sum(r["xyz_sse"] for r in rs)/n)),
                los_rmse_m=float(np.sqrt(sum(r["los_sse"] for r in rs)/n)),
                short_los_rmse_m=float(np.sqrt(sum(r["short_los_sse"] for r in rs)/sum(r["short_available"] for r in rs)))))
    write_csv(OUT/"design-accuracy.csv", pooled)
    strong = []
    for design in DESIGNS:
        for source in ("left_only", "both_views"):
            for amp in (1, 2, 3):
                rs = [r for r in challenge if r["design"] == design and r["source"] == source and r["amplitude_px"] == amp]
                peak = max(rs, key=lambda r:r["maximum_point_change_m"])
                path = max(rs, key=lambda r:r["path_change_m"])
                strong.append(dict(design=design, source=source, amplitude_px=amp, evaluated_inputs=len(rs),
                    maximum_path_change_m=path["path_change_m"], maximum_point_change_m=peak["maximum_point_change_m"],
                    maximum_point_time_s=peak["maximum_point_time_s"], peak_source=peak["objective"]))
    write_csv(OUT/"design-stability.csv", strong)
    # Derive ray/transverse changes on the same truth-camera rays at all native times.
    case = create_case(87001, "manual_clean")
    rays = case.true_states[:, :3]-case.true_camera.center
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    original = {r["design"]:np.array(r["prediction_m"]) for r in nominal if r["seed"] == 87001 and r["scenario"] == "manual_clean"}
    decomposition = []
    for i, row in enumerate(challenge):
        delta = np.array(row["prediction_m"])-original[row["design"]]
        radial = np.sum(delta*rays, axis=1)
        transverse = delta-radial[:, None]*rays
        decomposition.append(dict(index=i, design=row["design"], source=row["source"], objective=row["objective"],
            amplitude_px=row["amplitude_px"], sign=row["sign"], angle_degrees=row.get("angle_degrees", ""),
            path_change_m=row["path_change_m"], point_change_m=row["maximum_point_change_m"],
            los_change_m=float(np.sqrt(np.mean(radial**2))), transverse_change_m=float(np.sqrt(np.mean(np.sum(transverse**2, axis=1)))),
            truth_xyz_rmse_m=float(np.sqrt(row["xyz_sse"]/row["available"]))))
    write_csv(OUT/"challenge-components.csv", decomposition)
    fig = Figure(figsize=(11, 7), layout="constrained")
    axes = fig.subplots(2, 2)
    x = np.arange(4)
    for scenario, offset, label in (("manual_clean", -.18, "Correct model"), ("combined", .18, "Combined stress")):
        rows = [next(r for r in pooled if r["design"] == d and r["scenario"] == scenario) for d in DESIGNS]
        axes[0, 0].bar(x+offset, [r["xyz_rmse_m"] for r in rows], width=.34, label=label)
        axes[0, 1].bar(x+offset, [r["short_los_rmse_m"] for r in rows], width=.34, label=label)
    for source, offset, label in (("left_only", -.18, "Left image errors"), ("both_views", .18, "Both images")):
        rows = [next(r for r in strong if r["design"] == d and r["source"] == source and r["amplitude_px"] == 3) for d in DESIGNS]
        axes[1, 0].bar(x+offset, [r["maximum_point_change_m"] for r in rows], width=.34, label=label)
        axes[1, 1].bar(x+offset, [r["maximum_path_change_m"] for r in rows], width=.34, label=label)
    titles = ("Truth accuracy: three development rallies", "Short-flight line-of-sight error",
              "3 px: largest point change found (one rally)", "3 px: largest path RMS change found (one rally)")
    for ax, title in zip(axes.ravel(), titles):
        ax.set(xticks=x, xticklabels=["Mean", "Worst greedy", "Worst exchange", "Bounded"], ylabel="Metres", title=title)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(OUT/"design-comparison.png", dpi=160)
    fig = Figure(figsize=(10, 5.5), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True)
    for design, label, color in (("mean", "Mean-variance selection", "C0"), ("bounded", "Bounded-response selection", "C1")):
        rs = [r for r in challenge if r["design"] == design and r["source"] == "both_views" and r["amplitude_px"] == 3]
        distance = np.array([np.linalg.norm(np.array(r["prediction_m"])-original[design], axis=1) for r in rs])
        top.plot(case.score_time, distance.max(axis=0), color=color, label=label)
        row = next(r for r in nominal if r["seed"] == 87001 and r["scenario"] == "manual_clean" and r["design"] == design)
        top.scatter(row["selection"]["times_s"], np.zeros(3), marker="|", s=100, color=color)
        direction = next(r for data in audits for r in data["directions"] if r["design"] == design
                         and r["source"] == "both_views" and r["objective"] == "maximum_point")
        bottom.plot(case.score_time, [r["gain_m_per_px"] for r in direction["per_time"]], color=color, label=label)
    top.set(ylabel="Point change (m)", title="Envelope of evaluated 3 px challenges; not an upper bound")
    bottom.set(xlabel="Native time (s)", ylabel="Local gain (m/px)", title="Full-estimator pointwise direction search")
    for ax in (top, bottom):
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(OUT/"design-time-response.png", dpi=160)
    summary = dict(pooled=pooled, strong=strong, coverage=dict(
        nominal_available=sum(r["available"] for r in nominal), nominal_planned=sum(r["planned"] for r in nominal),
        old_direction_available=sum(r["available"] for r in old_changes), old_direction_planned=sum(r["planned"] for r in old_changes),
        fresh_direction_available=sum(r["available"] for r in challenge), fresh_direction_planned=sum(r["planned"] for r in challenge)),
        source_digest_checks=verified, environment=dict(python=platform.python_version(),
            packages={p:version(p) for p in ("numpy", "scipy", "matplotlib", "threadpoolctl")}),
        interpretation="Development-only additional-view study. All failures retained. No original monocular acceptance claim; finite searches are lower bounds on worst-case response.")
    files = [*ROOT.glob("scripts/depth8_*.py"), *ROOT.glob("badminton/depth8_*.py"), *ROOT.glob("configs/depth8/*.json"), *inputs]
    files += [ROOT/p for p in ("badminton/depth7_sparse_view.py", "badminton/depth3_rally.py", "badminton/depth2_rally.py",
        "badminton/depth2_cases.py", "badminton/camera.py", "badminton/rally.py", "badminton/posterior.py",
        "badminton/flight.py", "configs/stage2-shots.json", "results/stage3/camera.json")]
    summary["source_hashes"] = {str(p.relative_to(ROOT)).replace("\\", "/"):source_digest(p) for p in files}
    write_json(OUT/"summary.json", summary)


if __name__ == "__main__":
    main()
