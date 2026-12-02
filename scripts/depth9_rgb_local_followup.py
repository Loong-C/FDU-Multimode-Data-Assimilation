"""Recompute the full short-segment RGB dependency before cold trajectory fitting.

The original runner and original archives remain unchanged. Its fitting function
is reused in each isolated worker with a different input-cache directory. The
new pattern label routes the already localized full-frame packet through all
training frames; it does not splice just the originally shifted raw segment.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import Camera
from badminton.depth2_cases import ROOT
from badminton.depth9_rgb import line_distance
from badminton.reconstruct import write_json
from badminton.video_rally import read_shuttle
from scripts.depth2_broadcast_features import source, OUT as FEATURES
from scripts.depth2_evaluate import read, source_digest
from scripts.depth9_rgb_verify import image_direction, remeasure, selected_short_mask


PARENT = ROOT/"results/depth9/rgb"
OUT = PARENT/"local-followup"
PATTERN = "short_translation_full_reextract"
SOURCES = ["scripts/depth9_rgb_local_followup.py", "scripts/depth9_rgb_verify.py",
    "scripts/depth9_rgb_fit.py", "badminton/depth9_rgb.py", "configs/depth9/rgb.json",
    "configs/depth9/rgb-fit.json", "badminton/rally.py", "badminton/depth2_broadcast_pose.py"]


def hashes():
    return {p:source_digest(ROOT/p) for p in SOURCES}


def extract():
    cfg = read(ROOT/"configs/depth9/rgb.json")
    original_fit = read(ROOT/"configs/depth9/rgb-fit.json")
    before = hashes()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT/"protocol.json", dict(source_hashes=before, original_fit_config=original_fit,
        design="Same three methods, two development clips, signed x/y shifts of 1/2/3 px on the same selected short training segment. Recompute all native-frame orientation dependencies from the changed raw training centers. Keep background, image content, body features, manual events, camera and drag fixed. Cold-fit every condition.",
        scope="Repair the short-segment dependency in the development experiment. Neither an independent test nor a worst-direction robustness certificate."))
    records = []
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        for tag in cfg["development"]:
            auto, _, cache, video = source(tag)
            feature = read(FEATURES/"features"/f"{tag}.json")
            camera = Camera.from_dict(auto["camera"])
            times, original, _ = read_shuttle(cache/"shuttle/shuttle.csv")
            native = np.array(auto["view_mask"], bool)
            mask = np.array(auto["fit_mask"], bool)&native
            training = mask&np.isfinite(original).all(axis=1)
            affected, stroke, duration = selected_short_mask(times, mask, feature)
            with np.load(PARENT/f"{tag}.npz") as old:
                names = old["method"].tolist()
                offsets = old["offsets_px"].copy()
                previous = old["prediction_uv"].copy()
                background = old["background"].copy()
            # Every offset starts from the exact nominal packet. An unchanged
            # ROI and unchanged orientation provably have identical measurements.
            output = np.broadcast_to(previous[:, 0:1], previous.shape).copy()
            distance = line_distance(camera, background.shape)
            cap = cv2.VideoCapture(str(video))
            frames = {}
            def window_at(index):
                result = []
                for i in range(index-3, index+4):
                    if i not in frames:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                        ok, image = cap.read()
                        assert ok
                        frames[i] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    result.append(frames[i])
                return result
            details = []
            try:
                for k, shift in enumerate(offsets):
                    if k == 0:
                        continue
                    changed = original.copy()
                    changed[affected] += shift
                    touched = []
                    for index in np.flatnonzero(native&np.isfinite(original).all(axis=1)):
                        old_dir = image_direction(original, training, index)
                        new_dir = image_direction(changed, training, index)
                        old_dir /= max(np.linalg.norm(old_dir), 1e-12)
                        new_dir /= max(np.linalg.norm(new_dir), 1e-12)
                        orientation_changed = np.linalg.norm(new_dir-old_dir) > 1e-12
                        if not affected[index] and not orientation_changed:
                            continue
                        touched.append(dict(frame=int(index), raw_center_shifted=bool(affected[index]),
                                            direction_changed=bool(orientation_changed), used_for_fit=bool(training[index])))
                        # The original extraction has no seven-frame window at
                        # native edges and retains the raw input there.
                        if not 3 <= index < len(times)-3:
                            for m in range(len(names)):
                                output[m, k, index] = changed[index]
                            continue
                        measured = remeasure(window_at(index), background, distance, changed[index], new_dir, cfg)
                        for m, method in enumerate(names):
                            output[m, k, index] = measured[method]
                    comparison = previous[:, 0].copy()
                    comparison[:, affected] = previous[:, k, affected]
                    differences = []
                    for m, method in enumerate(names):
                        delta = np.linalg.norm(output[m, k, training]-comparison[m, training], axis=1)
                        changed_frames = np.flatnonzero(training)[delta > 1e-10]
                        differences.append(dict(method=method, maximum_training_pixel_difference=float(delta.max()),
                            rms_training_pixel_difference=float(np.sqrt(np.mean(delta**2))),
                            changed_training_frames=changed_frames.tolist(),
                            changed_training_frames_outside_raw_segment=[int(i) for i in changed_frames if not affected[i]]))
                    details.append(dict(offset_index=k, offset_px=shift.tolist(), revisited=touched, compared_to_old_splice=differences))
            finally:
                cap.release()
            np.testing.assert_array_equal(output[:, 0], previous[:, 0])
            np.savez_compressed(OUT/f"{tag}.npz", prediction_uv=output, method=np.array(names), offsets_px=offsets,
                times_s=times, training_mask=training, background=background, raw_shifted_mask=affected)
            records.append(dict(tag=tag, selected_short_stroke_index=stroke, duration_s=duration,
                shifted_raw_frames=np.flatnonzero(affected).tolist(), offsets=details,
                video_sha256=sha256(video.read_bytes()).hexdigest(),
                source_packet_sha256=sha256((PARENT/f"{tag}.npz").read_bytes()).hexdigest(),
                full_packet_sha256=sha256((OUT/f"{tag}.npz").read_bytes()).hexdigest()))
            print(tag, "complete local-image dependency replay finished", flush=True)
    assert before == hashes()
    write_json(OUT/"remeasurement.json", dict(rows=records, source_hashes=before))


def work(job):
    # Process-local path selection; the source file and other running processes
    # are unaffected. The original solver, weights and scoring remain identical.
    import scripts.depth9_rgb_fit as frozen
    previous = frozen.OUT
    frozen.OUT = OUT
    try:
        return frozen.work((*job, PATTERN))
    finally:
        frozen.OUT = previous


def fit(workers):
    protocol = read(OUT/"protocol.json")
    assert protocol["source_hashes"] == hashes()
    cfg = protocol["original_fit_config"]
    measurement = read(OUT/"remeasurement.json")
    jobs = []
    for clip in measurement["rows"]:
        tag = clip["tag"]
        assert sha256((OUT/f"{tag}.npz").read_bytes()).hexdigest() == clip["full_packet_sha256"]
        with np.load(OUT/f"{tag}.npz") as packet:
            offsets = packet["offsets_px"]
        for method in cfg["challenge_methods"]:
            for index, offset in enumerate(offsets):
                if np.linalg.norm(offset) in cfg["challenge_amplitudes_px"]:
                    jobs.append((tag, method, index))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(work, jobs))
    assert protocol["source_hashes"] == hashes()
    write_json(OUT/"fit-challenge.json", dict(pattern=PATTERN, config=cfg, rows=rows,
        source_hashes=hashes(), measurement_sha256=source_digest(OUT/"remeasurement.json")))


def report():
    fitted = read(OUT/"fit-challenge.json")
    assert fitted["source_hashes"] == hashes()
    original = read(PARENT/"fit-nominal.json")
    archived_path = PARENT/"fit-challenge.json"
    archived = read(archived_path) if archived_path.exists() else None
    per_fit = []
    for row in fitted["rows"]:
        nominal = next(r for r in original["rows"] if r["tag"] == row["tag"] and r["method"] == row["method"])
        p = np.array(row["position_m"], float)
        baseline = np.array(nominal["position_m"], float)
        times = np.array(row["times_s"])
        feature = read(FEATURES/"features"/f"{row['tag']}.json")
        active = (times >= feature["contacts"][0]["time_s"]-1e-7)&(times <= feature["terminal"]["time_s"]+1e-7)
        common = active&np.isfinite(p).all(axis=1)&np.isfinite(baseline).all(axis=1)
        delta = np.linalg.norm(p[common]-baseline[common], axis=1)
        record = dict(tag=row["tag"], method=row["method"], offset_index=row["offset_index"], offset_px=row["offset_px"],
            amplitude_px=float(np.linalg.norm(row["offset_px"])), paired_frames=int(common.sum()), planned_frames=int(active.sum()),
            path_rms_change_m=float(np.sqrt(np.mean(delta**2))), maximum_point_change_m=float(delta.max()),
            heldout_rmse_px=float(np.sqrt(row["heldout_sse"]/row["panel_available"])),
            heldout_available=row["panel_available"], heldout_planned=row["panel_planned"])
        if archived:
            old = next(r for r in archived["rows"] if r["tag"] == row["tag"] and r["method"] == row["method"]
                       and r["offset_index"] == row["offset_index"] and r["pattern"] == "short_translation")
            old_p = np.array(old["position_m"], float)
            paired = common&np.isfinite(old_p).all(axis=1)
            correction = np.linalg.norm(p[paired]-old_p[paired], axis=1)
            record.update(old_splice_common_frames=int(paired.sum()),
                old_splice_difference_rms_m=float(np.sqrt(np.mean(correction**2))),
                old_splice_difference_maximum_m=float(correction.max()))
        per_fit.append(record)
    summary = []
    for tag in fitted["config"]["development"]:
        for method in fitted["config"]["challenge_methods"]:
            for amplitude in fitted["config"]["challenge_amplitudes_px"]:
                rows = [r for r in per_fit if r["tag"] == tag and r["method"] == method and r["amplitude_px"] == amplitude]
                summary.append(dict(tag=tag, method=method, amplitude_px=amplitude,
                    maximum_path_rms_change_m=max(r["path_rms_change_m"] for r in rows),
                    maximum_point_change_m=max(r["maximum_point_change_m"] for r in rows)))
    write_json(OUT/"summary.json", dict(rows=per_fit, grouped=summary,
        old_splice_comparison_available=bool(archived),
        scope="Short local ROI perturbations with complete image-direction dependencies and frozen auxiliary features. No independent three-dimensional truth and no worst-direction certificate.",
        source_hashes=hashes()))
    print("Full short replay:", len(per_fit), "fits", sum(r["paired_frames"] for r in per_fit), "/",
          sum(r["planned_frames"] for r in per_fit), "paired native frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("extract", "fit", "report", "all"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.phase in ("extract", "all"):
        extract()
    if args.phase in ("fit", "all"):
        fit(args.workers)
    if args.phase in ("report", "all"):
        report()
