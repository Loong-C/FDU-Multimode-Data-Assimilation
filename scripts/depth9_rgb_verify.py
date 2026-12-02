"""Independent read-only checks of the Depth9 RGB pilot and nominal fits."""
from hashlib import sha256

import cv2
import numpy as np
from scipy.optimize import least_squares as scipy_least_squares
from threadpoolctl import threadpool_limits

from badminton.camera import Camera
from badminton.depth2_cases import ROOT
import badminton.depth9_rgb as rgb
from badminton.reconstruct import write_json
from badminton.video_rally import read_shuttle
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_broadcast_features import source, OUT as OLD
from scripts.depth2_broadcast_rgb import centre
from scripts.depth2_evaluate import read, source_digest


OUT = ROOT/"results/depth9/rgb"


def selected_short_mask(times, mask, feature):
    hits = np.array([h["time_s"] for h in feature["contacts"]])
    choices = [(hits[j+1]-hits[j], j) for j in range(1, len(hits)-1)
               if np.sum(mask&(times >= hits[j])&(times < hits[j+1])) >= 3]
    duration, index = min(choices)
    return mask&(times >= hits[index])&(times < hits[index+1]), index, duration


def image_direction(uv, training, index):
    before = np.flatnonzero(training & (np.arange(len(uv)) < index))[-1:]
    after = np.flatnonzero(training & (np.arange(len(uv)) > index))[:1]
    return uv[after[0]]-uv[before[0]] if len(before) and len(after) else np.array([1., 0.])


def remeasure(window, background, distance, raw, direction, config):
    moving = centre(window, raw)
    half = raw if moving is None else .5*(raw+moving)
    result = dict(raw=raw, old_rgb_half=half, **{f"streak_{weight:g}":half.copy() for weight in config["weights"]})
    x, y = np.rint(raw).astype(int)
    if 0 <= y < distance.shape[0] and 0 <= x < distance.shape[1] and distance[y, x] <= config["near_line_px"]:
        point, info = rgb.streak_center(window[3], background, raw, raw if moving is None else moving, direction.copy(), config)
        if point is not None:
            for weight in config["weights"]:
                result[f"streak_{weight:g}"] = (1-weight)*half+weight*point
    return result


def main():
    cv2.setNumThreads(1)
    cfg = read(ROOT/"configs/depth9/rgb.json")
    pilot = read(OUT/"pilot.json")
    nominal = read(OUT/"fit-nominal.json")
    sources = [ROOT/p for p in ("badminton/depth9_rgb.py", "scripts/depth9_rgb.py", "scripts/depth9_rgb_fit.py",
                               "configs/depth9/rgb.json", "configs/depth9/rgb-fit.json")]
    start_hashes = {str(p.relative_to(ROOT).as_posix()):source_digest(p) for p in sources}
    checks, derivative_checks, per_clip = [], [], []

    def inspect_solver(fun, start, *args, **kwargs):
        fit = scipy_least_squares(fun, start, *args, **kwargs)
        for stage, q in (("initial", start), ("fitted", fit.x)):
            analytic = kwargs["jac"](q)
            h = 1e-5
            numeric = np.column_stack([(fun(q+h*e)-fun(q-h*e))/(2*h) for e in np.eye(len(q))])
            relative = float(np.linalg.norm(analytic-numeric)/max(np.linalg.norm(numeric), 1e-15))
            derivative_checks.append(dict(stage=stage, relative_error=relative,
                                           maximum_entry_error=float(abs(analytic-numeric).max())))
        return fit

    with threadpool_limits(limits=1):
        for tag in cfg["development"]:
            auto, archive, cache, video = source(tag)
            feature = read(OLD/"features"/f"{tag}.json")
            case = next(r for r in pilot["rows"] if r["tag"] == tag)
            camera = Camera.from_dict(auto["camera"])
            times, original, _ = read_shuttle(cache/"shuttle/shuttle.csv")
            mask = np.array(auto["fit_mask"], bool)&np.array(auto["view_mask"], bool)
            training = mask&np.isfinite(original).all(axis=1)
            affected, stroke, duration = selected_short_mask(times, mask, feature)
            with np.load(OUT/f"{tag}.npz") as data:
                stored = data["prediction_uv"].copy()
                names = data["method"].tolist()
                offsets = data["offsets_px"].copy()
                background = data["background"].copy()
                np.testing.assert_array_equal(training, data["training_mask"])
                np.testing.assert_allclose(original, stored[0, 0], equal_nan=True)
            distance = rgb.line_distance(camera, background.shape)
            frames = {}
            cap = cv2.VideoCapture(str(video))
            def image_at(index):
                if index not in frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                    ok, bgr = cap.read()
                    assert ok
                    frames[index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                return frames[index]
            new_background = np.median(np.stack([image_at(i) for i in case["background_frames"]]), axis=0).astype(np.uint8)
            np.testing.assert_array_equal(background, new_background)
            selected = [r["frame"] for r in case["statuses"] if r["accepted"]][:3]
            selected += [r["frame"] for r in case["statuses"] if not r["accepted"]][:2]
            replay_max = 0.
            for index in selected:
                window = [image_at(index+o) for o in range(-3, 4)]
                direction = image_direction(original, training, index)
                for k in (0, len(offsets)-1):
                    if k == 0 and index == selected[0]:
                        rgb.least_squares = inspect_solver
                    try:
                        result = remeasure(window, background, distance, original[index]+offsets[k], direction, cfg)
                    finally:
                        rgb.least_squares = scipy_least_squares
                    for method, value in result.items():
                        error = float(abs(value-stored[names.index(method), k, index]).max())
                        assert error < 1e-8
                        replay_max = max(replay_max, error)
            # Recompute the direction after shifting only the chosen short training segment.
            dependence = []
            for k, shift in enumerate(offsets):
                if not np.isclose(np.linalg.norm(shift), 3.):
                    continue
                changed = original.copy()
                changed[affected] += shift
                touched, differences = [], []
                for index in np.flatnonzero(training):
                    if not 3 <= index < len(times)-3:
                        continue
                    old_direction = image_direction(original, training, index)
                    new_direction = image_direction(changed, training, index)
                    old_direction /= max(np.linalg.norm(old_direction), 1e-12)
                    new_direction /= max(np.linalg.norm(new_direction), 1e-12)
                    if np.linalg.norm(new_direction-old_direction) < 1e-12:
                        continue
                    touched.append(int(index))
                    window = [image_at(index+o) for o in range(-3, 4)]
                    result = remeasure(window, background, distance, changed[index], new_direction, cfg)
                    for name in names:
                        reference = stored[names.index(name), k if affected[index] else 0, index]
                        delta = float(np.linalg.norm(result[name]-reference))
                        differences.append(dict(frame=int(index), method=name, outside_shifted_segment=bool(not affected[index]),
                                                pixel_difference=delta))
                dependence.append(dict(offset_px=shift.tolist(), changed_direction_training_frames=touched,
                    maximum_remeasurement_difference_px=max((r["pixel_difference"] for r in differences), default=0.),
                    per_frame=differences))
            cap.release()
            # Labels only score already stored/replayed image outputs.
            reference, _ = inputs_for_score(tag, feature)
            active = np.array(auto["view_mask"], bool)&(times >= feature["contacts"][0]["time_s"]-1e-7)&(times <= feature["terminal"]["time_s"]+1e-7)
            panel = active&(np.arange(len(times))%4 == 2)&np.isfinite(reference).all(axis=1)
            common = panel&np.isfinite(original).all(axis=1)
            for method in names:
                error = stored[names.index(method), 0, common]-reference[common]
                archived = next(r for r in case["scores"] if r["method"] == method and r["subset"] == "all_common")
                np.testing.assert_allclose(np.sum(error**2), archived["sse"], atol=1e-8, rtol=0.)
            accepted = []
            for record in case["statuses"]:
                i = record["frame"]
                if record["accepted"] and panel[i]:
                    error = float(np.linalg.norm(np.array(record["candidate_uv"])-reference[i]))
                    accepted.append(dict(frame=i, local_sd_px=record["local_center_sd_px"], manual_reference_error_px=error))
            per_clip.append(dict(tag=tag, cache_replay_maximum_entry_error_px=replay_max,
                sampled_frames=selected, selected_short_stroke_index=stroke, short_duration_s=duration,
                input_shifted_frames=np.flatnonzero(affected).tolist(), short_direction_dependence=dependence,
                accepted_heldout_centers=accepted, approved_hard_pixel_error_bound=False))
            group = [r for r in nominal["rows"] if r["tag"] == tag]
            shared = group[0]["scored_frames"]
            for row in group:
                assert row["scored_frames"] == shared
                prediction = np.array(row["position_m"], float)
                err = camera.project(prediction[shared])-reference[shared]
                np.testing.assert_allclose(np.sum(err**2), row["heldout_sse"], atol=1e-8, rtol=0.)
                assert not np.any(training[np.array(shared)])
            checks.append(dict(tag=tag, identical_scoring_frames=True, scoring_training_overlap=0,
                               original_panel=case["original_panel"], common_centers=case["common_centers"]))
    assert max(r["relative_error"] for r in derivative_checks) < 1e-5
    assert start_hashes == {str(p.relative_to(ROOT).as_posix()):source_digest(p) for p in sources}
    report = dict(status="Completed read-only review; short-segment dependency requires a follow-up replay",
        substantive_finding=dict(location="scripts/depth9_rgb.py image_direction; scripts/depth9_rgb_fit.py short_translation cache splice",
            description="A local input shift changes a streak orientation when only one adjacent training center is shifted. Cached global-shift outputs retain the original direction and do not revisit outside frames affected through this dependency.",
            global_translation_scope="Whole-translation cache replay is consistent because the two neighboring training centers receive the same shift.",
            suggested_action="Preserve the original finite ROI test and separately recompute directions from the locally shifted training centers, rerender all affected measurements, then cold-refit."),
        no_detected_manual_label_leakage=True,
        information_reuse="Each training frame contributes a single blended center, not independent residuals for raw, foreground and streak centers. Body association and calibration remain frozen auxiliary inputs.",
        covariance_scope="The reported local SD is a fit-quality gate only. It ignores foreground misspecification, background and orientation uncertainty, clipping ambiguities and detector-center semantics. Current code/config explicitly do not claim a 1.2 px guarantee.",
        model_limitation="Positive additive Gaussian over a fixed median background cannot fully model occluding dark cork, white-line saturation, feather structure or changes in blur orientation at contact.",
        per_clip=per_clip, derivative_checks=derivative_checks, scoring_checks=checks,
        source_hashes={**start_hashes, "scripts/depth9_rgb_verify.py":source_digest(ROOT/"scripts/depth9_rgb_verify.py")},
        artifact_sha256={str(p.relative_to(ROOT).as_posix()):sha256(p.read_bytes()).hexdigest()
                         for p in [OUT/"pilot.json", OUT/"fit-nominal.json", *[OUT/f"{tag}.npz" for tag in cfg["development"]]]})
    write_json(OUT/"independent-review.json", report)
    print("Jacobian maximum relative error", max(r["relative_error"] for r in derivative_checks), flush=True)
    for clip in per_clip:
        print(clip["tag"], "short-cache mismatch", max(r["maximum_remeasurement_difference_px"] for r in clip["short_direction_dependence"]), flush=True)


if __name__ == "__main__":
    main()
