"""Visualize the distinction between an impact and later slowly moving pixels."""
from matplotlib.figure import Figure
import cv2
import numpy as np

from badminton.camera import Camera
from badminton.depth2_cases import ROOT
from badminton.depth9_ground import plane_point
from badminton.reconstruct import write_json
from scripts.depth2_broadcast_features import source
from scripts.depth2_evaluate import read, source_digest


OUT = ROOT/"results/depth9/ground"


def main():
    data = read(OUT/"kink/fuzhou_3_02_00.json")
    primary = data["variants"][0]
    anchor = primary["anchor"]
    auto, _, _, _ = source(data["tag"])
    automatic = np.array(auto["uv"], float)
    measurements = []
    for row in primary["rows"]:
        if row["points"] and np.isfinite(automatic[row["frame"]]).all():
            point = min(row["points"], key=lambda r:np.linalg.norm(np.array(r["uv"])-automatic[row["frame"]]))
            if np.linalg.norm(np.array(point["uv"])-automatic[row["frame"]]) <= 10.:
                measurements.append(dict(frame=row["frame"], time_s=row["time_s"], uv=point["uv"]))
    late = max(primary["persistent_clusters"], key=lambda r:r["last_time_s"])
    camera = Camera.from_dict(data["camera"])
    late_xyz = plane_point(camera, late["uv"], anchor["height_m"])
    pixel_gap = float(np.linalg.norm(np.array(late["uv"])-anchor["uv"]))
    spatial_gap = float(np.linalg.norm(late_xyz[:2]-anchor["xy_m"]))
    jac = np.column_stack([(plane_point(camera, np.array(anchor["uv"])+a, anchor["height_m"])-
                           plane_point(camera, np.array(anchor["uv"])-a, anchor["height_m"]))/2 for a in np.eye(2)])
    fig = Figure(figsize=(10, 4.2), layout="constrained")
    left, right = fig.subplots(1, 2)
    points = np.array([r["uv"] for r in measurements])
    left.plot(points[:, 0], points[:, 1], color=".65", linewidth=.8)
    scatter = left.scatter(points[:, 0], points[:, 1], c=[r["time_s"] for r in measurements], s=25, cmap="viridis")
    left.scatter(*anchor["uv"], marker="*", color="red", s=130, label="First-impact fit")
    left.scatter(*late["uv"], marker="x", color="black", s=80, label="Late cluster; not accepted as rest")
    left.annotate(f"{pixel_gap:.1f} px / {spatial_gap:.2f} m apart", xy=late["uv"], xytext=(880, 569),
                  arrowprops=dict(arrowstyle="->"), fontsize=9)
    left.set(xlim=(880, 940), ylim=(575, 520), xlabel="Native u (px)", ylabel="Native v (px)",
             title="Late slow motion is not the first impact")
    left.legend(fontsize=8, loc="upper left")
    fig.colorbar(scatter, ax=left, label="Video time (s)")
    profile = primary["impact"]["time_profile"]
    right.plot([r["time_s"] for r in profile], [r["relative_chi_square"] for r in profile], ".-")
    right.axvline(anchor["time_s"], color="red", linestyle="--", label="Selected kink")
    right.set(xlabel="Candidate impact time (s)", ylabel="Relative profile statistic",
              title="Working image profile; not calibrated coverage")
    right.legend(fontsize=8)
    right.grid(alpha=.2)
    fig.savefig(OUT/"impact-versus-late-cluster.png", dpi=160)
    negative = read(OUT/"kink/fuzhou_3_07_05.json")
    false_cluster = next(r for r in negative["variants"][1]["persistent_clusters"] if r["accepted_as_persistent_foreground"])
    _, _, _, movie = source(negative["tag"])
    cap = cv2.VideoCapture(str(movie))
    panels = []
    x, y = np.rint(false_cluster["uv"]).astype(int)
    for index in [false_cluster["preterminal_matching_frames"][0], false_cluster["frames"][0], false_cluster["frames"][-1]]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        assert ok
        patch = cv2.resize(frame[max(0, y-40):y+41, max(0, x-40):x+41], (324, 324))
        cv2.drawMarker(patch, (160, 160), (0, 0, 255), cv2.MARKER_CROSS, 16, 1)
        cv2.putText(patch, f"frame {index}", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
        panels.append(patch)
    cap.release()
    cv2.imwrite(str(OUT/"negative-persistence-crops.jpg"), np.concatenate(panels, axis=1))
    files = ["scripts/depth9_ground_report.py", "results/depth9/ground/kink/fuzhou_3_02_00.json",
             "results/depth9/ground/kink/fuzhou_3_07_05.json", "results/depth9/ground/stability/summary.json"]
    write_json(OUT/"interpretation.json", dict(ground_impact_anchor=anchor, late_cluster=late,
        impact_to_late_cluster_pixel_gap=pixel_gap, projected_ground_xy_gap_m=spatial_gap,
        ground_projection_singular_values_m_per_px=np.linalg.svd(jac[:2], compute_uv=False).tolist(),
        false_persistent_cluster=false_cluster, guide_stability=read(OUT/"stability/summary.json"),
        source_hashes={s:source_digest(ROOT/s) for s in files},
        scope="One usable ground-impact candidate on historical development video; no independent 3D truth. Late cluster is not sufficiently settled. Neither centroid jitter nor profile curvature is an accuracy guarantee."))


if __name__ == "__main__":
    main()
