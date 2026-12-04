"""Training-only replacement of base predictions in verified fusion caches."""

import numpy as np

from badminton import hit_temporal_calibration as context


PRED_KEYS = (*context.HEADS, "offset_s", "eligible", "clean_seen")
REPLACED_KEYS = (*context.HEADS, "offset_s", "context")


def replace_base_outputs(source, predictions):
    """Recompute head context while preserving observations and supervision.

    Only bases with identical automatic eligibility and cleaned observations
    are compatible with this controlled experiment. Model normalization and
    decoder parameters must also be checked by the caller. This function does
    not rebind an existing learned fusion package to different base weights.
    """
    if any(key not in source or key not in predictions for key in PRED_KEYS):
        raise ValueError("Missing base prediction arrays")
    n = len(source["times"])
    for key in PRED_KEYS:
        value = np.asarray(predictions[key])
        if value.shape != (n,) or not np.isfinite(value).all():
            raise ValueError("Expected finite predictions on the original source clock")
        if key in ("eligible", "clean_seen"):
            if value.dtype != bool or not np.array_equal(value, source[key]):
                raise ValueError("Automatic eligibility and cleaned observations must stay identical")
        elif key in context.HEADS:
            if np.any((value < 0) | (value > 1)):
                raise ValueError("Head values must be probabilities")
        elif np.any(np.abs(value) > .08000001):
            raise ValueError("Physical offsets must remain within +/-80 ms")
    encoded, candidates, anchors = context.head_context(
        source["times"], predictions, source.get("main_view"))
    if (not np.array_equal(candidates, source["candidates"])
            or not np.array_equal(anchors, source["context_anchors"])
            or encoded.shape != source["context"].shape):
        raise ValueError("Candidate support, sampling anchors and feature shape must stay identical")
    result = {key: np.array(value, copy=True) for key, value in source.items()}
    for key in (*context.HEADS, "offset_s"):
        result[key] = np.asarray(predictions[key], dtype=source[key].dtype).copy()
    result["context"] = encoded
    return result
