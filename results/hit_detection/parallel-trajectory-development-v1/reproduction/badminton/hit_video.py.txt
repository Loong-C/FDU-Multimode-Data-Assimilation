"""Locate racket contacts on the source clock of a local singles video."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np
import torch

from scripts.stage7_fetch_tracknet import DEFAULT_DIR, digest
from .hit_tcn import DEFAULT_MODEL, detect, load_model
from . import hit_rally_model as rally
from . import hit_multimodal as multimodal
from . import hit_wrist
from . import hit_arm_motion
from . import hit_trajectory_package
from . import hit_tree_package
from .hit_timing import DEFAULT_CALIBRATION, apply
from .video_rally import read_shuttle
from .video_shuttle import detect_shuttle


def _main_view_contacts(times, raw_xy, inference_xy, size, cues, model, timing, pose, arm_model=None,
                        fusion_model=None, tree_model=None):
    """Decode and suppress peaks within each camera shot, preserving native source times."""
    view = np.asarray(cues["main_view"], dtype=bool)
    if tree_model is not None and fusion_model is None:
        raise ValueError("Event trees require their bound trajectory fusion model")
    if fusion_model is not None and (arm_model is not None or pose is None or timing != "visual"):
        raise ValueError("Trajectory fusion requires visual pose inputs and cannot be combined with an arm residual")
    if arm_model is not None and (pose is None or timing != "visual"):
        raise ValueError("Learned arm fusion requires pose data and visual source-frame timing")
    if pose is not None:
        pose_clock = np.asarray(pose["times"])
        if pose_clock.shape != times.shape or not np.allclose(times, pose_clock, atol=.001, rtol=0):
            raise ValueError("Pose frames and shuttle detections are on different source clocks")
    if fusion_model is not None:
        options = {} if tree_model is None else dict(tree_model=tree_model)
        return hit_trajectory_package.video_contacts(times, raw_xy, inference_xy, size, view, pose, model, fusion_model, **options)
    extra = {}
    if pose is None:
        reach, boost = multimodal.reach_and_swing_alignment(times, inference_xy, cues)
        extra = dict(extra_boost=boost, swing_z=cues["swing_z"], reach=reach)
    events = []
    for run in multimodal.main_view_runs(view):
        if run.stop - run.start < 3:
            continue
        local_times = times[run]
        local_xy = inference_xy[run]
        local_extra = {key: values[run] for key, values in extra.items()}
        if arm_model is None:
            local = rally.detect(local_times, local_xy, size, model=model, timing=timing, **local_extra)
        else:
            preds = rally.score_track(local_times, local_xy, size, model)
            local_pose = {key: pose[key][run] for key in ("times", "xy", "quality", "height")}
            geometry, motion, gate, anchors = hit_arm_motion.forward_motion(
                local_times, local_xy, local_pose, view[run])
            boost = hit_arm_motion.residual_boost(
                preds, geometry, motion, gate, anchors, arm_model["networks"], strength=arm_model["strength"])
            scores = rally.composite_scores(preds, extra_boost=boost,
                                           **{k: float(model[k]) for k in ("bounce_weight", "live_weight", "serve_boost")})
            local = rally.decode_events(local_times, scores, preds,
                                        **{k: float(model[k]) for k in ("score_cutoff", "separation_s", "offset_gain")})
            local = rally.align_visual_contacts(local_times, preds["clean_seen"], local)
        if pose is not None:
            scores = (rally.score_track(local_times, local_xy, size, model)["p_hit"]
                      if arm_model is None else preds["p_hit"])
            local_pose = {key: pose[key][run] for key in ("times", "xy", "quality", "height")}
            local = hit_wrist.rescue_events(
                local_times, raw_xy[run], view[run], local_pose, local, network_hit_scores=scores)
        for event in local:
            events.append(dict(event, frame=int(event["frame"] + run.start),
                               peak_frame=int(event["peak_frame"] + run.start)))
    return events


def predict_video(video, output, *, cache_dir=None, device="auto", model_path=DEFAULT_MODEL,
                  checkpoint_dir=DEFAULT_DIR, timing="visual", mode="track", arm_model_path=None,
                  fusion_model_path=None, tree_model_path=None):
    video, output, model_path = Path(video), Path(output), Path(model_path)
    if output.suffix.lower() != ".json":
        raise ValueError("Choose a .json file for the hit predictions")
    if cache_dir is None:
        cache_dir = DEFAULT_DIR.parent.parent / "hit_detection" / digest(video)
    cache_dir = Path(cache_dir)
    protected = [video, model_path, DEFAULT_CALIBRATION]
    if arm_model_path is not None:
        arm_model_path = Path(arm_model_path)
        protected.append(arm_model_path)
    if fusion_model_path is not None:
        fusion_model_path = Path(fusion_model_path)
        protected.append(fusion_model_path)
    if tree_model_path is not None:
        tree_model_path = Path(tree_model_path)
        protected.append(tree_model_path)
    protected.extend(cache_dir / name for name in (
        "shuttle.json", "shuttle.csv", "shuttle-heatmaps.npz",
        "player_swing_cues.json", "player_swing_cues.npz",
        "wrist_pose.npz",
    ))
    if output.resolve() in {p.resolve() for p in protected}:
        raise ValueError("Choose an output file distinct from the input and detector metadata")
    if timing not in ("peak", "visual"):
        raise ValueError("Expected timing='peak' or 'visual'")
    if mode not in ("track", "heatmap", "multimodal", "pose"):
        raise ValueError("Expected mode='track', 'heatmap', 'multimodal', or 'pose'")
    if mode == "pose" and timing != "visual":
        raise ValueError("Pose-supported contacts use visual source-frame timing")
    if arm_model_path is not None and mode != "pose":
        raise ValueError("Learned arm fusion requires mode='pose'")
    if tree_model_path is not None and fusion_model_path is None:
        raise ValueError("Event trees require --fusion-model")
    if fusion_model_path is not None:
        if mode != "pose":
            raise ValueError("Trajectory fusion requires mode='pose'")
        if arm_model_path is not None:
            raise ValueError("Choose either a trajectory fusion model or an arm residual")

    model_sha = digest(model_path)
    with np.load(model_path, allow_pickle=False) as archive:
        model_version = int(archive["version"])
        native_clock = model_version in rally.SUPPORTED_MODEL_VERSIONS
        norm_scope = rally.archive_norm_scope(archive) if native_clock else None
    if not native_clock and mode != "track":
        raise ValueError("Heatmap, multimodal and pose modes require a RallyHitNet native-clock model")
    calibration = None
    if timing == "visual" and not native_clock:
        calibration = json.loads(DEFAULT_CALIBRATION.read_text(encoding="utf-8"))
        if calibration["model_sha256"] != model_sha:
            raise ValueError("The raw-video timing calibration belongs to a different contact model")
    model_device = ("cuda" if torch.cuda.is_available() else "cpu") if device in (None, "auto") else device
    model = rally.load_model(model_path, device=model_device) if native_clock else load_model(model_path)
    if digest(model_path) != model_sha:
        raise ValueError("Contact model changed during loading")
    arm_model = None
    arm_sha = None
    if arm_model_path is not None:
        arm_sha = digest(arm_model_path)
        arm_model = hit_arm_motion.load_model(arm_model_path, expected_base_sha256=model_sha, device=model_device)
        if digest(arm_model_path) != arm_sha:
            raise ValueError("Arm model changed during loading")
    fusion_model = None
    fusion_sha = None
    if fusion_model_path is not None:
        fusion_sha = digest(fusion_model_path)
        fusion_model = hit_trajectory_package.load_model(
            fusion_model_path, expected_base_sha256=model_sha, device=model_device)
        if digest(fusion_model_path) != fusion_sha:
            raise ValueError("Trajectory fusion model changed during loading")
    tree_model = None
    tree_sha = None
    if tree_model_path is not None:
        if fusion_model.get("parallel_input") is not None:
            raise ValueError("Event trees do not support parallel trajectory fusion")
        tree_sha = digest(tree_model_path)
        tree_model = hit_tree_package.load_model(
            tree_model_path, expected_base_sha256=model_sha, expected_fusion_sha256=fusion_sha)
        if fusion_model["strength"] != 1.:
            raise ValueError("Event trees require a full-strength trajectory fusion model")
        if digest(tree_model_path) != tree_sha:
            raise ValueError("Event-tree model changed during loading")
    meta = detect_shuttle(video, cache_dir, device=device, checkpoint_dir=checkpoint_dir)
    cues = None
    provenance = {}
    if tree_model is not None:
        provenance["event_trees"] = dict(
            model_sha256=tree_sha, base_model_sha256=model_sha, fusion_model_sha256=fusion_sha,
            **{key: tree_model[key] for key in ("score_cutoff", "training_plan_sha256", "training_iteration",
                                               "checkpoint_sha256", "tree_version")},
            trees=len(tree_model["forest"]["roots"]), nodes=len(tree_model["forest"]["value"]))
    if fusion_model is not None:
        provenance["trajectory_fusion"] = dict(
            model_sha256=fusion_sha, base_model_sha256=model_sha,
            **{key: fusion_model[key] for key in ("mode", "strength", "score_cutoff", "training_plan_sha256",
                                                 "training_epoch", "fusion_version", "context_version", "motion_version")},
            ensemble_size=len(fusion_model["networks"]))
        if fusion_model.get("parallel_input") is not None:
            provenance["trajectory_fusion"].update(
                parallel_input=fusion_model["parallel_input"], parallel_version=fusion_model["parallel_version"])
    if arm_model is not None:
        provenance["arm_fusion"] = dict(model_sha256=arm_sha, base_model_sha256=model_sha,
                                       mode=arm_model["mode"], strength=arm_model["strength"],
                                       feature_version=arm_model["motion_version"],
                                       training_plan_sha256=arm_model["training_plan_sha256"],
                                       training_epoch=arm_model["training_epoch"],
                                       ensemble_size=len(arm_model["networks"]))
    if mode in ("multimodal", "pose"):
        multimodal.extract_player_and_swing_cues(video, cache_dir=cache_dir)
        cues, provenance["player_cues_sha256"] = multimodal.read_player_cue_cache(
            cache_dir, meta["cache_key"]["video_sha256"])
    # An explicitly shared cache can be reused for another movie by a concurrent run.
    with FileLock(str(cache_dir / ".shuttle.lock"), timeout=600):
        track = cache_dir / "shuttle.csv"
        if digest(track) != meta["output_sha256"]["shuttle.csv"]:
            raise ValueError("Shuttle cache changed during inference. Use a separate cache directory.")
        times, xy, _ = read_shuttle(track)
        size = (meta["width"], meta["height"])
        if len(times) != meta["frames"]:
            raise ValueError("Shuttle cache has an unexpected source frame count")
        if cues is not None and (cues["main_view"].shape != (len(times),)
                                 or cues["swing_z"].shape != (len(times), 2)
                                 or not np.array_equal(cues["image_size"], size)):
            raise ValueError("Player cues do not match the source video dimensions or frame count")
        inference_xy = xy
        raw_for_inference = xy
        if mode != "track":
            heatmaps = cache_dir / "shuttle-heatmaps.npz"
            heatmap_sha = digest(heatmaps)
            if heatmap_sha != meta["output_sha256"].get("shuttle-heatmaps.npz"):
                raise ValueError("Heatmap cache changed during inference. Use a separate cache directory.")
            inference_xy, _, recovered, flight_filter = multimodal.enhance_shuttle_from_heatmaps(
                times, xy, heatmaps, size, main_view=None if cues is None else cues["main_view"],
                return_filter_info=True)
            raw_for_inference = xy.copy()
            raw_for_inference[np.asarray(flight_filter["rejected_frames"], dtype=int)] = np.nan
            provenance.update(heatmap_sha256=heatmap_sha, recovered_shuttle_frames=int(recovered.sum()),
                              stationary_flight_filter=flight_filter)
    if digest(video) != meta["cache_key"]["video_sha256"]:
        raise ValueError("Source video changed during inference")
    if native_clock:
        pose = None
        if mode == "pose":
            pose = hit_wrist.extract_wrist_pose(
                video, cues, cache_dir=cache_dir,
                player_cues_sha256=provenance["player_cues_sha256"],
                expected_video_sha256=meta["cache_key"]["video_sha256"],
            )
            provenance["wrist_pose"] = pose["metadata"]
        if cues is None:
            events = rally.detect(times, inference_xy, size, model=model, timing=timing)
        else:
            events = _main_view_contacts(times, raw_for_inference, inference_xy, size, cues, model, timing, pose,
                                         arm_model=arm_model, fusion_model=fusion_model, tree_model=tree_model)
            provenance["excluded_camera_frames"] = int((~cues["main_view"].astype(bool)).sum())
    else:
        events = detect(times, xy, size, model=model)
    if calibration is not None:
        events = apply(times, xy, events, calibration["offset_s"])
    seen = int(np.isfinite(xy).all(axis=1).sum())
    if not seen:
        status = "no_visible_shuttle"
    elif not events:
        status = "no_hits_detected"
    else:
        status = "ok"
    report = dict(
        status=status, source=video.name, video_sha256=meta["cache_key"]["video_sha256"],
        time_source=meta["time_source"], frame_index_origin=0, fps=meta["fps"],
        source_frames=len(times), visible_shuttle_frames=seen, image_size=[meta["width"], meta["height"]],
        detector=meta["source"], shuttle_csv_sha256=meta["output_sha256"]["shuttle.csv"],
        temporal_model_sha256=model_sha, temporal_model_version=model_version, timing=timing,
        event_count=len(events), events=events,
        contact_model_family="RallyHitNet" if native_clock else "ContactTCN", mode=mode,
        **provenance,
    )
    if native_clock:
        report["norm_scope"] = norm_scope
    if calibration is not None:
        report["timing_offset_s"] = calibration["offset_s"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        temp = Path(work) / "hits.json"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="Existing raw shuttle cache or a directory to populate")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    fusion_group = parser.add_mutually_exclusive_group()
    fusion_group.add_argument("--arm-model", type=Path,
                        help="Optional learned arm residual archive bound to --model; requires --mode pose")
    fusion_group.add_argument("--fusion-model", type=Path,
                        help="Optional trajectory/arm archive with a calibrated cutoff; requires --mode pose")
    parser.add_argument("--tree-model", type=Path,
                        help="Optional event-tree archive bound to --model and --fusion-model; requires --mode pose")
    parser.add_argument("--mode", choices=["track", "heatmap", "multimodal", "pose"], default="track",
                        help="Use coordinates, heatmaps, player cues, or flight-supported wrist contacts")
    parser.add_argument("--timing", choices=["peak", "visual"], default="visual",
                        help="Use visual contact timing (default) or the original model peaks")
    args = parser.parse_args()
    report = predict_video(args.video, args.output, cache_dir=args.cache_dir, device=args.device,
                           model_path=args.model, checkpoint_dir=args.checkpoint_dir, timing=args.timing,
                           mode=args.mode, arm_model_path=args.arm_model, fusion_model_path=args.fusion_model,
                           tree_model_path=args.tree_model)
    print(f"{report['status']} | {report['event_count']} hits | "
          f"{report['visible_shuttle_frames']}/{report['source_frames']} frames with shuttle | {args.output}")


if __name__ == "__main__":
    main()
