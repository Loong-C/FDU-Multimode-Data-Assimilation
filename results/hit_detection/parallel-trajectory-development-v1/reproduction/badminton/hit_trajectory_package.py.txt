"""Portable trajectory/arm calibration and native-clock video inference."""

import numpy as np
import torch

from . import hit_trajectory_fusion as fusion, hit_temporal_calibration as context
from . import hit_arm_motion as arm, hit_rally_model as rally, hit_multimodal as visual, hit_wrist
from . import hit_parallel_trajectory as parallel


ARCHIVE_KIND = "trajectory_fusion"
ARCHIVE_VERSION = 1
PARALLEL_ARCHIVE_VERSION = 2
FEATURE_VERSIONS = dict(fusion_version=fusion.VERSION, context_version=context.VERSION,
                        motion_version=arm.VERSION)
PRED_KEYS = ("p_hit", "p_serve", "p_bounce", "p_live", "offset_s", "eligible", "clean_seen")


def _hash_string(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _validate_selection(mode, count, strength, cutoff, plan, epoch):
    if (mode not in fusion.MODES or not 1 <= count <= 16
            or not np.isfinite(strength) or not 0 <= strength <= 1
            or not np.isfinite(cutoff) or not 0 < cutoff < 1 or not _hash_string(plan)
            or not isinstance(epoch, (int, np.integer)) or isinstance(epoch, (bool, np.bool_)) or epoch < 0):
        raise ValueError("Invalid trajectory fusion selection metadata")


def save_model(path, networks, *, strength, score_cutoff, base_sha256,
               training_plan_sha256, training_epoch):
    """Bind finite selected weights and their calibrated cutoff to an exact base."""
    if (not networks or len({net.mode for net in networks}) != 1 or not _hash_string(base_sha256)):
        raise ValueError("Invalid trajectory fusion ensemble or base SHA-256")
    variants = {(type(net), getattr(net, "parallel_input", None)) for net in networks}
    if len(variants) != 1:
        raise ValueError("Expected a shared trajectory fusion architecture and input recipe")
    is_parallel = type(networks[0]) is parallel.ParallelTrajectoryFusion
    if not is_parallel and type(networks[0]) is not fusion.TrajectoryFusion:
        raise ValueError("Incompatible trajectory fusion architecture")
    mode = networks[0].mode
    _validate_selection(mode, len(networks), strength, score_cutoff, training_plan_sha256, training_epoch)
    extra = {}
    if is_parallel:
        extra = dict(parallel_version=parallel.VERSION, parallel_input=networks[0].parallel_input)
        expected = parallel.ParallelTrajectoryFusion(mode, extra["parallel_input"]).state_dict()
    else:
        expected = fusion.TrajectoryFusion(mode).state_dict()
    arrays = {}
    for i, net in enumerate(networks):
        state = net.state_dict()
        if state.keys() != expected.keys():
            raise ValueError("Incompatible trajectory fusion architecture")
        for key, tensor in state.items():
            value = tensor.detach().cpu().numpy()
            if value.shape != tuple(expected[key].shape) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid trajectory fusion weight: {key}")
            arrays[f"m{i}_" + key] = value
    version = PARALLEL_ARCHIVE_VERSION if is_parallel else ARCHIVE_VERSION
    np.savez_compressed(path, kind=ARCHIVE_KIND, version=version, **FEATURE_VERSIONS, **extra,
                        mode=mode, ensemble_size=len(networks), strength=float(strength),
                        score_cutoff=float(score_cutoff), base_sha256=base_sha256,
                        training_plan_sha256=training_plan_sha256, training_epoch=training_epoch, **arrays)


def load_model(path, *, expected_base_sha256, device="cpu"):
    """Reject incompatible feature recipes, malformed weights and wrong bases."""
    if not _hash_string(expected_base_sha256):
        raise ValueError("Expected a SHA-256 identifying the base contact model")
    with np.load(path, allow_pickle=False) as archive:
        def scalar(name, kind):
            if name not in archive:
                raise ValueError(f"Trajectory fusion archive is missing {name}")
            value = np.asarray(archive[name])
            valid = (value.dtype.kind == "U" if kind == "string" else
                     np.issubdtype(value.dtype, np.integer) if kind == "integer" else
                     np.issubdtype(value.dtype, np.floating))
            if value.shape != () or not valid:
                raise ValueError(f"Invalid trajectory fusion scalar: {name}")
            return value.item()
        version = scalar("version", "integer")
        if (scalar("kind", "string") != ARCHIVE_KIND or version not in (ARCHIVE_VERSION, PARALLEL_ARCHIVE_VERSION)
                or any(scalar(k, "string") != v for k, v in FEATURE_VERSIONS.items())):
            raise ValueError("Incompatible trajectory fusion format or feature version")
        extra = {}
        if version == PARALLEL_ARCHIVE_VERSION:
            if (scalar("parallel_version", "string") != parallel.VERSION
                    or scalar("parallel_input", "string") not in parallel.INPUTS):
                raise ValueError("Incompatible parallel trajectory feature recipe")
            extra = dict(parallel_version=parallel.VERSION, parallel_input=scalar("parallel_input", "string"))
        elif any(k.startswith("parallel_") or "_parallel_" in k for k in archive.files):
            raise ValueError("Parallel trajectory data requires its explicit archive version")
        base_sha = scalar("base_sha256", "string")
        if base_sha != expected_base_sha256:
            raise ValueError("Trajectory fusion belongs to a different base contact model")
        mode, count = scalar("mode", "string"), scalar("ensemble_size", "integer")
        strength, cutoff = scalar("strength", "float"), scalar("score_cutoff", "float")
        plan, epoch = scalar("training_plan_sha256", "string"), scalar("training_epoch", "integer")
        _validate_selection(mode, count, strength, cutoff, plan, epoch)
        networks = []
        for i in range(count):
            net = (parallel.ParallelTrajectoryFusion(mode, extra["parallel_input"])
                   if extra else fusion.TrajectoryFusion(mode))
            state = {}
            for key, expected in net.state_dict().items():
                name = f"m{i}_" + key
                if name not in archive:
                    raise ValueError(f"Trajectory fusion archive is missing {name}")
                value = archive[name]
                if value.shape != tuple(expected.shape) or value.dtype != np.float32 or not np.isfinite(value).all():
                    raise ValueError(f"Invalid trajectory fusion weight: {name}")
                state[key] = torch.from_numpy(value.copy())
            net.load_state_dict(state, strict=True)
            networks.append(net.to(device).eval())
    return dict(networks=networks, mode=mode, strength=strength, score_cutoff=cutoff,
                base_sha256=base_sha, training_plan_sha256=plan, training_epoch=epoch,
                version=version, **FEATURE_VERSIONS, **extra)


def video_features(times, xy, size, view, pose, base, *, parallel_input=None):
    """Assemble full-source inputs while isolating automatic camera segments."""
    if parallel_input is not None and parallel_input not in parallel.INPUTS:
        raise ValueError("Unknown parallel trajectory input")
    preds = {key: np.zeros(len(times), dtype=bool if key in ("eligible", "clean_seen") else float)
             for key in PRED_KEYS}
    for run in visual.main_view_runs(view):
        if run.stop - run.start < 3:
            continue
        local = rally.score_track(times[run], xy[run], size, base)
        for key in preds:
            preds[key][run] = local[key]
    head, candidates, _ = context.head_context(times, preds, view)
    track, _ = fusion.trajectory_features(times, xy, size, base, view)
    geometry, motion, gate, _ = arm.forward_motion(times, xy, pose, view)
    features, pose_features = fusion.combine_inputs(head, track, geometry, motion)
    if parallel_input is not None:
        extra = track if parallel_input == "clean" else fusion.trajectory_features(
            times, xy, size, base, view, remove_spikes=False)[0]
        features = parallel.combine_inputs(features, extra)
    return preds, features, pose_features, gate, candidates


def video_contacts(times, raw_xy, inference_xy, size, view, pose, base, model, *, tree_model=None):
    """Apply the selected ensemble once over all candidates, then decode each shot."""
    if tree_model is not None and model.get("parallel_input") is not None:
        raise ValueError("Event-tree features do not support parallel trajectory fusion")
    options = {} if model.get("parallel_input") is None else dict(parallel_input=model["parallel_input"])
    preds, features, pose_features, gate, candidates = video_features(
        times, inference_xy, size, view, pose, base, **options)
    if tree_model is None:
        scores, preds = fusion.calibrated_scores(
            preds, features, pose_features, gate, candidates, model["networks"], base, strength=model["strength"])
        cutoff = model["score_cutoff"]
    else:
        from . import hit_tree_package
        scores, preds = hit_tree_package.calibrated_scores(
            preds, features, pose_features, gate, candidates, model, tree_model, base)
        cutoff = tree_model["score_cutoff"]
    events = []
    for run in visual.main_view_runs(view):
        if run.stop - run.start < 3:
            continue
        local_pred = {key: values[run] for key, values in preds.items()}
        local = rally.decode_events(times[run], scores[run], local_pred,
                                    score_cutoff=cutoff,
                                    separation_s=float(base["separation_s"]), offset_gain=float(base["offset_gain"]))
        local = rally.align_visual_contacts(times[run], local_pred["clean_seen"], local)
        local_pose = {key: pose[key][run] for key in ("times", "xy", "quality", "height")}
        local = hit_wrist.rescue_events(times[run], raw_xy[run], view[run], local_pose, local,
                                       network_hit_scores=local_pred["p_hit"])
        events.extend(dict(event, frame=int(event["frame"] + run.start),
                           peak_frame=int(event["peak_frame"] + run.start)) for event in local)
    return events
