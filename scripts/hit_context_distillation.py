"""Training-only full-context soft targets on genuine cropped observations.

Neither labels nor observations outside a crop enter its encoded input. The
teacher supplies four probability heads, never timing offsets or event labels.
"""

import numpy as np
import torch
from torch.nn import functional as F

from badminton import hit_rally_model as rally
from badminton import hit_multimodal as visual

HEADS = ("p_hit", "p_serve", "p_bounce", "p_live")


def distillation_loss(logits, targets, mask):
    """Mean Bernoulli KL over valid frames and four heads; no teacher gradient."""
    if logits.shape != targets.shape or logits.shape[-1] != 4 or mask.shape != logits.shape[:-1]:
        raise ValueError("Expected matching four-head logits/targets and a frame mask")
    if not torch.isfinite(logits).all() or not torch.isfinite(targets).all():
        raise ValueError("Nonfinite distillation inputs")
    if torch.any((targets < 0) | (targets > 1)) or not torch.isfinite(mask).all() or torch.any((mask != 0) & (mask != 1)):
        raise ValueError("Expected probability targets and a binary mask")
    target = targets.detach()
    entropy = -(torch.xlogy(target, target) + torch.xlogy(1 - target, 1 - target))
    kl = F.binary_cross_entropy_with_logits(logits, target, reduction="none") - entropy
    return (kl * mask[..., None]).sum() / (4 * mask.sum()).clamp_min(1)


def encode_teacher_views(times, xy, image_size, model, windows, *, main_view=None):
    """Yield identical cropped inputs with local/full frozen ensemble targets.

    Both choices use the intersection of source and crop eligible frames. Full
    targets are sliced by original array index, without interpolation or clock
    rebasing. Automatic macro segments remain separate within each crop.
    """
    clock = np.asarray(times, dtype=float)
    points = np.asarray(xy, dtype=float)
    if clock.ndim != 1 or points.shape != (len(clock), 2) or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
        raise ValueError("Expected a strictly increasing finite source clock and matching observations")
    view = np.ones(len(clock), bool) if main_view is None else np.asarray(main_view, dtype=bool)
    if view.shape != clock.shape:
        raise ValueError("Main-view mask must match the source clock")
    ranges = list(windows)
    for a, b in ranges:
        if not isinstance(a, (int, np.integer)) or not isinstance(b, (int, np.integer)) or not 0 <= a < b <= len(clock):
            raise ValueError("Crop outside source frame range")
        if not view[a:b].all():
            raise ValueError("Teacher crops must stay within the automatic main view")
    full = {key: np.zeros(len(clock), dtype=bool if key == 'eligible' else float) for key in (*HEADS, 'eligible')}
    for run in visual.main_view_runs(view):
        if run.stop-run.start < 3:
            continue
        prediction = rally.score_track(clock[run], points[run], image_size, model)
        for key in full:
            full[key][run] = prediction[key]
    full_heads = np.column_stack([full[k] for k in HEADS]).astype(np.float32)
    for a, b in ranges:
        t, p = clock[a:b], points[a:b]
        local = rally.score_track(t, p, image_size, model)
        local_heads = np.column_stack([local[k] for k in HEADS]).astype(np.float32)
        for indices, subclock, features, _ in rally.macro_runs(
            t, p, image_size, pre_serve_window_s=float(model["pre_serve_window_s"])
        ):
            source = a + indices
            np.testing.assert_array_equal(clock[source], subclock)
            assert np.asarray(local["eligible"])[indices].all()
            mask = np.asarray(full["eligible"])[source].astype(np.float32)
            yield dict(window=[int(a), int(b)], source_frames=source,
                       times=clock[source].copy(),
                       inputs=rally.encode_inputs(subclock, features, model),
                       local_targets=local_heads[indices].copy(),
                       full_targets=full_heads[source].copy(), mask=mask)
