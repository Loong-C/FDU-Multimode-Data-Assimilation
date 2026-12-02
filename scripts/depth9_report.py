"""Report Depth9 on matched timestamps; no sealed data or new fitted parameters."""
import csv
from collections import defaultdict
from hashlib import sha256

import numpy as np
from matplotlib.figure import Figure

from badminton.camera import Camera
from badminton.depth2_cases import ROOT, create_case
from badminton.reconstruct import write_json
from scripts.depth2_broadcast_features import OUT as FEATURES, source
from scripts.depth2_evaluate import read, source_digest


OUT = ROOT/"results/depth9"
INPUTS = []


def load(relative):
    INPUTS.append(relative)
    return read(ROOT/relative)


def table(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def active_times(tag, times):
    feature = load(str((FEATURES/"features"/f"{tag}.json").relative_to(ROOT)).replace("\\", "/"))
    return (times >= feature["contacts"][0]["time_s"]-1e-7)&(times <= feature["terminal"]["time_s"]+1e-7)


def changes(rows, nominal, key):
    """Same timestamp intersection across all compared methods at each offset."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["tag"], row["pattern"], tuple(row["offset_px"]))].append(row)
    result = []
    for (tag, pattern, offset), group in groups.items():
        times = np.array(group[0]["times_s"])
        active = active_times(tag, times)
        valid = active.copy()
        auto, archive, _, _ = source(tag)
        INPUTS.append(str(archive.relative_to(ROOT)).replace("\\", "/"))
        camera = Camera.from_dict(auto["camera"])
        for row in group:
            original = nominal[(tag, row["method"])]
            np.testing.assert_array_equal(times, row["times_s"])
            np.testing.assert_array_equal(times, original["times_s"])
            valid &= np.isfinite(np.array(row["position_m"], float)).all(axis=1)
            valid &= np.isfinite(np.array(original["position_m"], float)).all(axis=1)
        for row in group:
            original = nominal[(tag, row["method"])]
            p = np.array(row["position_m"], float)
            p0 = np.array(original["position_m"], float)
            delta = p[valid]-p0[valid]
            # Broadcast clips lack truth: axes use each nominal estimate's ray.
            ray = p0[valid]-camera.center
            ray /= np.linalg.norm(ray, axis=1)[:, None]
            radial = np.sum(delta*ray, axis=1)
            perp = delta-radial[:, None]*ray
            if key == "rgb":
                packet_path = OUT/"rgb"/("local-followup" if pattern != "whole_translation" else "")/f"{tag}.npz"
                INPUTS.append(str(packet_path.relative_to(ROOT)).replace("\\", "/"))
                with np.load(packet_path) as packet:
                    method_index = list(packet["method"]).index(row["method"].removesuffix("_boundary"))
                    mask = packet["training_mask"]&active
                    feature = read(FEATURES/"features"/f"{tag}.json")
                    mask &= times >= feature["contacts"][0]["latest_s"]
                    output_delta = packet["prediction_uv"][method_index, row["offset_index"], mask]-packet["prediction_uv"][method_index, 0, mask]
                    output_delta = output_delta[np.isfinite(output_delta).all(axis=1)]
                output_norm = np.linalg.norm(output_delta, axis=1)
            else:
                # Ground-fit shifts retained 2D factors directly, while its RGB anchor stays fixed.
                output_norm = np.array([np.linalg.norm(offset)])
            result.append(dict(study=key, tag=tag, method=row["method"], pattern=pattern,
                offset_u_px=offset[0], offset_v_px=offset[1], amplitude_px=float(np.linalg.norm(offset)),
                perturbation_target="raw_detector_guides_before_RGB" if key == "rgb" else "retained_2D_factors_with_fixed_RGB_anchor",
                maximum_output_pixel_change=float(output_norm.max()),
                common_frames=int(valid.sum()), planned_frames=int(active.sum()),
                own_available=int(np.sum(active&np.isfinite(p).all(axis=1))),
                path_change_m=float(np.linalg.norm(delta)/np.sqrt(valid.sum())),
                maximum_point_change_m=float(np.linalg.norm(delta, axis=1).max()),
                los_change_m=float(np.sqrt(np.mean(radial**2))),
                transverse_change_m=float(np.linalg.norm(perp)/np.sqrt(valid.sum()))))
    return result


def broadcast():
    center_rows = [r for clip in load("results/depth9/rgb/pilot.json")["rows"] for r in clip["scores"]]
    centers = []
    for row in center_rows:
        centers.append(dict(tag=row["tag"], method=row["method"], subset=row["subset"],
            available=row["available"], full_panel=row["planned"],
            rmse_px=float(np.sqrt(row["sse"]/row["available"])), maximum_error_px=row["maximum_error_px"]))
    for method in sorted({r["method"] for r in center_rows}):
        selected = [r for r in center_rows if r["method"] == method and r["subset"] == "all_common"]
        count = sum(r["available"] for r in selected)
        centers.append(dict(tag="pooled_development", method=method, subset="all_common", available=count,
            full_panel=sum(r["planned"] for r in selected), rmse_px=float(np.sqrt(sum(r["sse"] for r in selected)/count)),
            maximum_error_px=max(r["maximum_error_px"] for r in selected)))
    table("rgb-center-summary.csv", centers)
    rgb_nominal = load("results/depth9/rgb/fit-nominal.json")["rows"]
    ground_rows = load("results/depth9/ground-fit/runs.json")["rows"]
    ground_nominal = [r for r in ground_rows if r["pattern"] == "original"]
    nominal_rows = []
    for study, rows in (("rgb", rgb_nominal), ("ground", ground_nominal)):
        for row in rows:
            key = "panel" if study == "rgb" else "heldout"
            # Verify identical held-out reference timestamps across arms.
            indices = "scored_frames" if study == "rgb" else "heldout_frames"
            peers = [r for r in rows if r["tag"] == row["tag"]]
            assert all(r[indices] == row[indices] for r in peers)
            nominal_rows.append(dict(study=study, tag=row["tag"], method=row["method"],
                heldout_rmse_px=float(np.sqrt(row["heldout_sse"]/row[f"{key}_available"])),
                heldout_available=row[f"{key}_available"], heldout_planned=row[f"{key}_planned"],
                source_available=row["source_available"], source_planned=row["source_planned"]))
    table("broadcast-nominal.csv", nominal_rows)
    challenge = [r for r in load("results/depth9/rgb/fit-challenge.json")["rows"] if r["pattern"] == "whole_translation"]
    # Replace limited cache-splice probes by complete local direction re-extraction.
    challenge += load("results/depth9/rgb/local-followup/fit-challenge.json")["rows"]
    nominal = {(r["tag"], r["method"]):r for r in rgb_nominal}
    shifts = changes(challenge, nominal, "rgb")
    nominal = {(r["tag"], r["method"]):r for r in ground_nominal}
    shifts += changes([r for r in ground_rows if r["pattern"] != "original"], nominal, "ground")
    table("broadcast-pixel-changes.csv", shifts)
    grouped = defaultdict(list)
    for r in shifts:
        grouped[(r["study"], r["tag"], r["method"], r["pattern"], r["amplitude_px"])].append(r)
    maxima = []
    for (study, tag, method, pattern, amp), values in grouped.items():
        maxima.append(dict(study=study, tag=tag, method=method, pattern=pattern, amplitude_px=amp,
            maximum_path_change_m=max(r["path_change_m"] for r in values),
            maximum_point_change_m=max(r["maximum_point_change_m"] for r in values),
            minimum_common_frames=min(r["common_frames"] for r in values), planned_frames=values[0]["planned_frames"]))
    table("broadcast-pixel-summary.csv", maxima)
    fig = Figure(figsize=(10, 8), layout="constrained")
    axes = fig.subplots(2, 2)
    for j, tag in enumerate(("fuzhou_3_02_00", "fuzhou_3_07_05")):
        for i, pattern in enumerate(("whole_translation", "short_translation_full_reextract")):
            ax = axes[i, j]
            for method, label in (("old_rgb_half", "Previous RGB"), ("streak_0.5", "Streak 50%"),
                                  ("streak_0.5_boundary", "Streak + event weights")):
                selected = sorted((r for r in maxima if r["study"] == "rgb" and r["tag"] == tag and r["method"] == method
                                   and r["pattern"] == pattern), key=lambda r:r["amplitude_px"])
                ax.plot([r["amplitude_px"] for r in selected], [r["maximum_path_change_m"] for r in selected], "o-", label=label)
            ax.set(title=tag+(" / all guides" if i == 0 else " / short segment"),
                   xlabel="Raw detector-guide displacement (px)", ylabel="Maximum tested path RMS change (m)", xticks=[1, 2, 3])
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
    fig.suptitle("Actual RGB re-extraction; fixed image content; finite translations only\nRemeasured centers can move > 3 px; no independent 3D truth or worst-direction guarantee")
    fig.savefig(OUT/"rgb-trajectory-stability.png", dpi=160)
    return dict(center=centers, nominal=nominal_rows, changes=maxima)


def pixel():
    rows, audits = [], []
    for version, seed in (("v1", 87001), ("v1", 87012), ("v1", 87018), ("v2", 87018)):
        folder = "pixel-audit" if version == "v1" else "pixel-audit-v2"
        data = load(f"results/depth9/{folder}/{seed}.json")
        planned_columns = 2*int(create_case(seed, "manual_clean").fit_mask.sum())
        audits.append(dict(seed=seed, estimator_version=version, status=data["status"], planned_columns=planned_columns,
            failed_columns=len(data["failures"]), failures=data["failures"],
            completed_finite_refits=len(data["records"]),
            largest_halving_relative_change=max(r["halving_relative_change"] for r in data["checks"])))
        if data["status"] != "ok":
            assert data["failures"] and not data["records"]
            continue
        packet = OUT/folder/f"{seed}-jacobian.npz"
        assert sha256(packet.read_bytes()).hexdigest() == data["jacobian_sha256"]
        INPUTS.append(str(packet.relative_to(ROOT)).replace("\\", "/"))
        for amp in (1, 2, 3):
            selected = [r for r in data["records"] if r["amplitude_px"] == amp]
            assert all(r["error"] is None and r["paired_available"] == r["planned"] for r in selected)
            worst = max(selected, key=lambda r:r["path_change_m"])
            peak = max(selected, key=lambda r:r["maximum_point_change_m"])
            rows.append(dict(seed=seed, estimator_version=version, amplitude_px=amp, sign=worst["sign"],
                path_change_m=worst["path_change_m"], maximum_point_change_m=peak["maximum_point_change_m"],
                maximum_point_sign=peak["sign"],
                los_change_m=worst["los_change_m"], transverse_change_m=worst["transverse_change_m"],
                available=worst["available"], planned=worst["planned"],
                nominal_true_rmse_m=float(np.sqrt(data["nominal"]["xyz_sse"]/data["nominal"]["available"])),
                worst_direction_true_rmse_m=float(np.sqrt(worst["xyz_sse"]/worst["available"]))))
    table("pixel-audit-summary.csv", rows)
    write_json(OUT/"pixel-audit-status.json", dict(audits=audits,
        note="Failed derivative runs remain listed. Missing directions are not zero sensitivity or passed cases."))
    fig = Figure(figsize=(10, 4.5), layout="constrained")
    axes = fig.subplots(1, 2)
    for seed in (87001, 87012, 87018):
        selected = [r for r in rows if r["seed"] == seed]
        if not selected:
            continue
        for ax, key in zip(axes, ("path_change_m", "maximum_point_change_m")):
            ax.plot([r["amplitude_px"] for r in selected], [r[key] for r in selected], "o-",
                    label=f"{seed} ({selected[0]['estimator_version']})")
    for ax, title in zip(axes, ("Entire-path RMS movement", "Largest individual point movement")):
        ax.set(title=title, xlabel="Maximum displacement per observed center (px)", ylabel="Movement after cold refit (m)", xticks=[1, 2, 3])
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("BVP with unchanged observations and statistical model\n"
                 "87018: v1 failed one derivative; independent v2 recovery audit shown")
    fig.savefig(OUT/"pixel-audit.png", dpi=160)
    seed = 87001
    data = read(OUT/f"pixel-audit/{seed}.json")
    archive = OUT/f"pixel-audit/{seed}-jacobian.npz"
    assert sha256(archive.read_bytes()).hexdigest() == data["jacobian_sha256"]
    INPUTS.append(str(archive.relative_to(ROOT)).replace("\\", "/"))
    with np.load(archive) as values:
        nominal, direction, times = values["nominal"], values["direction"], values["times_s"]
        case = create_case(seed, "manual_clean")
        np.testing.assert_array_equal(times, case.score_time)
        np.testing.assert_array_equal(values["input_indices"], np.flatnonzero(case.fit_mask))
    fig = Figure(figsize=(10, 7.5), layout="constrained")
    axes = fig.subplots(2, 2)
    worst = max((r for r in data["records"] if r["amplitude_px"] == 3), key=lambda r:r["path_change_m"])
    changed = np.array(worst["prediction_m"])
    truth = case.true_states[:, :3]
    for ax, dims, title in ((axes[0, 0], (0, 2), "Longitudinal position / height"), (axes[0, 1], (0, 1), "Court ground projection")):
        for points, label, style in ((truth, "Simulated truth", "k--"), (nominal, "Original input", "b-"), (changed, "Each center <= 3 px away", "r-")):
            ax.plot(points[:, dims[0]], points[:, dims[1]], style, label=label)
        ax.set(title=title, xlabel="x (m)", ylabel=("z (m)" if dims[1] == 2 else "y (m)"))
        ax.legend(fontsize=8)
    axes[1, 0].plot(times, np.linalg.norm(changed-nominal, axis=1))
    axes[1, 0].set(xlabel="Original score time (s)", ylabel="Point movement (m)", title="Same 64 evaluation times")
    uv = case.observations.uv[case.fit_mask]
    delta = 3*worst["sign"]*direction
    axes[1, 1].quiver(uv[:, 0], uv[:, 1], delta[:, 0], delta[:, 1], angles="xy", scale_units="xy", scale=.15, width=.004)
    axes[1, 1].set(xlabel="u (px)", ylabel="v (px)", title="Input displacement arrows enlarged 6.67x")
    axes[1, 1].invert_yaxis()
    for ax in axes.ravel():
        ax.grid(alpha=.2)
    fig.suptitle("Development seed 87001: better numerical coordinates retain the depth ambiguity")
    fig.savefig(OUT/"pixel-competition.png", dpi=160)
    return dict(rows=rows, derivative_checks=audits,
        scope="Candidate-specific finite search on three known hard development cases; lower bound on worst sensitivity, not a global upper bound or confidence interval.")


def main():
    summary = dict(broadcast=broadcast(), pixel=pixel())
    files = sorted(set(INPUTS+["scripts/depth9_report.py", "scripts/depth2_broadcast_features.py",
                              "badminton/depth2_cases.py", "badminton/camera.py"]))
    summary["source_hashes"] = {p:source_digest(ROOT/p) for p in files if not p.endswith(".npz")}
    summary["binary_raw_sha256"] = {p:sha256((ROOT/p).read_bytes()).hexdigest() for p in files if p.endswith(".npz")}
    write_json(OUT/"summary.json", summary)
    print("Wrote matched-time summaries and three figures without fitting or sealed inputs.")


if __name__ == "__main__":
    main()
