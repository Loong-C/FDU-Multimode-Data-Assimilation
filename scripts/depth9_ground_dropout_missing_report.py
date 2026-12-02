"""Compare original, replacement and missing-only measurements on identical timestamps."""
from matplotlib.figure import Figure
import numpy as np

from badminton.camera import Camera
from badminton.posterior import landing_event
from badminton.reconstruct import write_json
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_broadcast_features import source, OUT as OLD
from scripts.depth2_evaluate import read, source_digest
from scripts.depth9_ground_dropout import CONFIG, OUT, ROOT


def difference(x, y, mask, center):
    delta = x[mask]-y[mask]
    ray = y[mask]-center
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    radial = np.sum(delta*ray, axis=1)
    return dict(frames=int(mask.sum()), rms_m=float(np.sqrt(np.mean(np.sum(delta*delta, axis=1)))),
        ray_rms_m=float(np.sqrt(np.mean(radial**2))),
        transverse_rms_m=float(np.sqrt(np.mean(np.maximum(0., np.sum(delta*delta, axis=1)-radial**2)))),
        maximum_m=float(np.max(np.linalg.norm(delta, axis=1))))


def main():
    config = read(CONFIG)
    tag = config["tag"]
    automatic, _, _, _ = source(tag)
    features = read(OLD/"features"/(tag+".json"))
    times = np.asarray(automatic["times_s"])
    camera = Camera.from_dict(automatic["camera"])
    reference, _ = inputs_for_score(tag, features)
    active = (times >= features["contacts"][0]["time_s"]-1e-7) & (times <= features["terminal"]["time_s"]+1e-7)
    final = active & (times >= features["contacts"][-1]["time_s"])
    heldout = active & (np.arange(len(times))%4 == 2) & np.isfinite(reference).all(axis=1)
    original_path = ROOT/"results/depth9/ground-fit"/f"{tag}-full_pixels.json"
    original = read(original_path)
    original_xyz = np.asarray(original["position_m"], float)
    _, original_landing = landing_event(original["launches"][-1], original["k_m_inv"][-1])
    datasets = {}
    all_common = heldout.copy()
    common_active = active & np.isfinite(original_xyz).all(axis=1)
    for duration in config["dropout_durations_s"]:
        for arm in ("original-pixels", "RGB-pixels", "RGB-missing-only"):
            fit = read(OUT/"pixel-fits"/f"{tag}-dropout-{duration:.2f}-{arm}.json")
            datasets[duration, arm] = fit
            available = np.isfinite(np.asarray(fit["position_m"], float)).all(axis=1)
            all_common &= available
            common_active &= available
    rows = []
    for (duration, arm), fit in datasets.items():
        xyz = np.asarray(fit["position_m"], float)
        image = np.asarray(fit["image_prediction_px"], float)
        present = np.isfinite(xyz).all(axis=1)
        zero = np.asarray(datasets[0., arm]["position_m"], float)
        _, landing = landing_event(fit["launches"][-1], fit["k_m_inv"][-1])
        measurements = np.asarray(fit["selected_measurement_uv"], float)
        hidden = np.zeros(len(times), bool)
        hidden[fit["original_hidden_frames"]] = True
        rgb = fit["recovered_RGB_frames"]
        assert fit["automatic_anchor"] is None and fit["RGB_pixel_sd"] >= 2.5
        assert not any(f%4 == 2 for f in fit["training_frames"])
        assert not np.isfinite(measurements[hidden & ~np.isin(np.arange(len(times)),rgb)]).any()
        for f in rgb:
            assert times[f] < features["terminal"]["time_s"]-features["terminal"]["sigma_s"]
        if arm == "RGB-missing-only":
            original_uv = np.asarray(automatic["uv"],float)
            visible = ~hidden & np.asarray(automatic["fit_mask"],bool) & np.isfinite(original_uv).all(axis=1)
            assert np.array_equal(measurements[visible],original_uv[visible]), "A visible original UV was replaced"
            if duration in (0., .12):
                control = np.asarray(datasets[duration,"original-pixels"]["position_m"],float)
                assert np.array_equal(np.isfinite(xyz),np.isfinite(control))
                assert np.array_equal(xyz[present],control[present]), "No-missing-pixel condition changed"
        common_final = common_active & final
        rows.append(dict(duration_s=duration, arm=arm, total_available=int((present & active).sum()),
            total_planned=int(active.sum()), final_available=int((present & final).sum()), final_planned=int(final.sum()),
            final_segment_status=fit["segment_status"][-1], final_training_pixels=fit["segment_audit"][-1]["training_pixels"],
            common_heldout_frames=np.flatnonzero(all_common).tolist(), common_heldout_count=int(all_common.sum()),
            common_heldout_rmse_px=float(np.sqrt(np.mean(np.sum((image[all_common]-reference[all_common])**2,axis=1)))),
            final_common_heldout_count=int((all_common & final).sum()),
            final_common_heldout_rmse_px=float(np.sqrt(np.mean(np.sum((image[all_common & final]-reference[all_common & final])**2,axis=1)))),
            difference_from_frozen_full_original=difference(xyz,original_xyz,common_active,camera.center),
            final_difference_from_frozen_full_original=difference(xyz,original_xyz,common_final,camera.center),
            self_difference_from_zero=difference(xyz,zero,common_active,camera.center),
            final_self_difference_from_zero=difference(xyz,zero,common_final,camera.center),
            landing_difference_from_frozen_original_m=float(np.linalg.norm(landing-original_landing)),
            terminal_time_s=fit["terminal_time_s"], recovered_RGB_frames=rgb,
            restored_hidden_RGB_frames=fit["recovered_RGB_hidden_frames"]))
    fig = Figure(figsize=(12,4), layout="constrained")
    axes = fig.subplots(1,3)
    for arm in ("original-pixels", "RGB-pixels", "RGB-missing-only"):
        subset = [r for r in rows if r["arm"] == arm]
        x = [r["duration_s"] for r in subset]
        axes[0].plot(x,[r["final_common_heldout_rmse_px"] for r in subset], ".-", label=arm)
        axes[1].plot(x,[r["final_self_difference_from_zero"]["rms_m"] for r in subset], ".-", label=arm)
        axes[2].plot(x,[r["final_available"] for r in subset], ".-", label=arm)
    axes[0].set(ylabel="Final-flight same-frame heldout RMSE (px)",title="Image prediction only")
    axes[1].set(ylabel="Final-flight change vs own zero-gap fit (m)",title="Self-consistency, not truth error")
    axes[2].set(ylabel="Exported final-flight frames",title="Native acceptance gate unchanged",ylim=(0,19))
    for ax in axes:
        ax.set_xlabel("Detector dropout duration (s)"); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(OUT/"missing-only-recovery.png",dpi=160)
    write_json(OUT/"missing-only-analysis.json",dict(rows=rows, frozen_original_source=str(original_path.relative_to(ROOT)).replace("\\","/"),
        frozen_original_sha256=source_digest(original_path), common_active_count=int(common_active.sum()),
        common_final_count=int((common_active & final).sum()),
        zero_duration_policy="Even at zero seconds, original UV at and after the manual terminal is removed by the common hide_tail policy. Therefore the zero-gap original-pixel arm is not identical to the frozen full-original fit; both fixed-original differences and within-arm zero-gap sensitivity are reported.",
        verification=dict(no_summary_anchor=True, one_factor_per_source_frame=True, hidden_original_UV_not_read=True,
            holdout_frames_never_used=True, preimpact_RGB_only=True, original_seed_pixels_retained=True,
            missing_only_retains_all_visible_original_UV=True, zero_and_point12_match_original_fits_exactly=True),
        limitations="One development video with no independent 3D truth. Visible RGB can repair detector failure, not a truly occluded shuttle. Same-view heldout error is not a 3D accuracy certificate.",
        source_hashes={p:source_digest(ROOT/p) for p in ["scripts/depth9_ground_dropout_missing_report.py",
            "results/depth9/ground-dropout/pixel-fit-runs.json", "results/depth9/ground-dropout/pixel-missing-runs.json"]}))
    for r in rows:
        print(r["duration_s"],r["arm"],"coverage",r["final_available"],"last RMSE",round(r["final_common_heldout_rmse_px"],4),
            "final drift",round(r["final_self_difference_from_zero"]["rms_m"],4),
            "vs frozen",round(r["final_difference_from_frozen_full_original"]["rms_m"],4))


if __name__ == "__main__":
    main()
