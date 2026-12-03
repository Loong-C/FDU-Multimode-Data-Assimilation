"""Numeric event-tree corrections bound to an exact base and fusion package."""

import numpy as np
import torch

from . import hit_tree_residual as tree, hit_temporal_calibration as context
from . import hit_trajectory_package as fusion_package


ARCHIVE_KIND = "trajectory_event_trees"
ARCHIVE_VERSION = 1
FEATURE_VERSIONS = dict(fusion_package.FEATURE_VERSIONS, tree_version=tree.VERSION)


def _validate_metadata(cutoff, base_sha, fusion_sha, plan, iteration, checkpoint_sha):
    if (not np.isfinite(cutoff) or not 0 < cutoff < 1
            or not all(fusion_package._hash_string(v) for v in (base_sha, fusion_sha, plan, checkpoint_sha))
            or not isinstance(iteration, (int, np.integer)) or isinstance(iteration, (bool, np.bool_))
            or iteration < 0):
        raise ValueError("Invalid event-tree selection or model binding")


def save_model(path, forest, *, score_cutoff, base_sha256, fusion_sha256,
               training_plan_sha256, training_iteration, checkpoint_sha256):
    """Save a selected forest without pickle or embedded neural weights."""
    _validate_metadata(score_cutoff, base_sha256, fusion_sha256, training_plan_sha256,
                       training_iteration, checkpoint_sha256)
    tree.validate_forest(forest)
    arrays = {k: np.asarray(forest[k], dtype=np.int64 if k in ("roots", "left", "right", "feature")
                          else np.float64) for k in ("roots", *tree.NODE_KEYS)}
    np.savez_compressed(path, kind=ARCHIVE_KIND, version=ARCHIVE_VERSION, **FEATURE_VERSIONS,
                        feature_count=tree.FEATURE_COUNT, depth=int(forest["depth"]), **arrays,
                        score_cutoff=float(score_cutoff), base_sha256=base_sha256, fusion_sha256=fusion_sha256,
                        training_plan_sha256=training_plan_sha256, training_iteration=training_iteration,
                        checkpoint_sha256=checkpoint_sha256)


def load_model(path, *, expected_base_sha256, expected_fusion_sha256):
    if not all(fusion_package._hash_string(v) for v in (expected_base_sha256, expected_fusion_sha256)):
        raise ValueError("Expected SHA-256 bindings for the base and fusion models")
    with np.load(path, allow_pickle=False) as archive:
        def scalar(name, kind):
            if name not in archive:
                raise ValueError(f"Event-tree archive is missing {name}")
            value = np.asarray(archive[name])
            valid = (value.dtype.kind == "U" if kind == "string" else
                     np.issubdtype(value.dtype, np.integer) if kind == "integer" else
                     np.issubdtype(value.dtype, np.floating))
            if value.shape != () or not valid:
                raise ValueError(f"Invalid event-tree scalar: {name}")
            return value.item()
        if (scalar("kind", "string") != ARCHIVE_KIND or scalar("version", "integer") != ARCHIVE_VERSION
                or scalar("feature_count", "integer") != tree.FEATURE_COUNT
                or any(scalar(k, "string") != v for k, v in FEATURE_VERSIONS.items())):
            raise ValueError("Incompatible event-tree format or features")
        base_sha, fusion_sha = scalar("base_sha256", "string"), scalar("fusion_sha256", "string")
        if base_sha != expected_base_sha256 or fusion_sha != expected_fusion_sha256:
            raise ValueError("Event-tree model belongs to a different base or fusion model")
        cutoff = scalar("score_cutoff", "float")
        plan, iteration = scalar("training_plan_sha256", "string"), scalar("training_iteration", "integer")
        checkpoint_sha = scalar("checkpoint_sha256", "string")
        _validate_metadata(cutoff, base_sha, fusion_sha, plan, iteration, checkpoint_sha)
        forest = dict(depth=scalar("depth", "integer"))
        for key in ("roots", *tree.NODE_KEYS):
            if key not in archive:
                raise ValueError(f"Event-tree archive is missing {key}")
            value = archive[key]
            expected = np.dtype(np.int64 if key in ("roots", "left", "right", "feature") else np.float64)
            if value.ndim != 1 or value.dtype != expected:
                raise ValueError(f"Invalid event-tree array: {key}")
            forest[key] = value.copy()
    tree.validate_forest(forest)
    return dict(forest=forest, score_cutoff=cutoff, base_sha256=base_sha, fusion_sha256=fusion_sha,
                training_plan_sha256=plan, training_iteration=iteration, checkpoint_sha256=checkpoint_sha,
                version=ARCHIVE_VERSION, **FEATURE_VERSIONS)


@torch.inference_mode()
def calibrated_scores(preds, features, pose_features, gate, candidates, fusion_model, model, policy):
    """Add trees to unclipped pooled logits, preserving native candidate order."""
    x, pose = np.asarray(features, np.float32), np.asarray(pose_features, np.float32)
    gate, candidates = np.asarray(gate), np.asarray(candidates)
    encoded = tree.encode_inputs(x, pose, gate)
    n = len(preds["eligible"])
    networks = fusion_model["networks"]
    if (len(x) != n or candidates.shape != (n,) or candidates.dtype != bool
            or fusion_model["strength"] != 1. or not networks or len({net.mode for net in networks}) != 1):
        raise ValueError("Event trees require aligned candidates and a full-strength shared-mode fusion ensemble")
    logits, _ = context.base_logits(preds, policy)
    rows = np.flatnonzero(candidates)
    scores = np.zeros(n, float)
    if len(rows):
        values = []
        for net in networks:
            device = next(net.parameters()).device
            args = [torch.from_numpy(v[rows]).to(device) for v in (x, pose, gate)]
            values.append(net(*args).cpu().numpy())
        margin = logits[rows] + np.mean(values, axis=0)
        correction = tree.predict_correction(encoded[rows], model["forest"])
        if not np.isfinite(margin).all():
            raise ValueError("Trajectory fusion produced nonfinite corrections")
        scores[rows] = 1 / (1 + np.exp(-np.clip(margin + correction, -30, 30)))
    else:
        tree.validate_forest(model["forest"])
    return scores, dict(preds, eligible=candidates.copy())
