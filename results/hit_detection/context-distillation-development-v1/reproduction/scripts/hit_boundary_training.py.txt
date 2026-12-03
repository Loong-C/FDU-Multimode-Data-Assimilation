"""Training-only visible-flight left-boundary negatives for native BFMD rallies.

This helper does not change the training entry point. Call it once per native
training rally, before stress/domain variants, with a dedicated RNG (seed 8017).
It returns at most one candidate and rejects failed cleaning without redrawing.
Manual labels choose training crops only; none of these fields is an inference
feature. Source hit/bounce times and the original serve/live identity are kept.
"""
from hashlib import sha256
import json
import re

import numpy as np

from badminton import hit_kinematics as kin, hit_rally_model as rhm

POLICY = "bfmd-native-flight-boundary-negative-v1"
DEFAULT_SEED = 8017
POSITIVE_POLICY = "bfmd-native-contact-boundary-positive-v1"
POSITIVE_SEED = 8118
TRAIN_MATCHES = frozenset(("indonesia_chen_vitidsarn", "indonesia_shi_antonsen",
                           "malaysia", "malaysia_shi_li", "china_shi_wang"))
PREFIX_S = .12
CONTACT_MARGIN_S = .10
VISUAL_DEPARTURE_UNCERTAINTY_S = .04
NEXT_DEPARTURE_MARGIN_S = .26
BOUNCE_MARGIN_S = .22
MIN_MOVEMENT = .01


def _hash_array(value):
    a = np.asarray(value)
    return sha256(str((a.shape, a.dtype.str)).encode() + np.ascontiguousarray(a).tobytes()).hexdigest()


def _rng_hash(rng):
    return sha256(json.dumps(rng.bit_generator.state, sort_keys=True,
                            default=lambda x: np.asarray(x).tolist()).encode()).hexdigest()


def _validate(record, rng, pre_serve_window_s):
    match = record.get("match")
    if record.get("split") != "train" or match not in TRAIN_MATCHES:
        raise ValueError("Boundary negatives require one of the five original BFMD train matches")
    if not re.fullmatch(re.escape(match) + r"/\d{3}", str(record.get("id", ""))):
        raise ValueError("Expected a native rally id before camera/stress/domain augmentation")
    if any(key in record for key in ("visual_frames", "camera_target_policy", "boundary_negative_policy")):
        raise ValueError("Boundary helper requires a native BFMD record, not raw/camera/previously augmented data")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("Supply a dedicated numpy Generator; do not reuse the camera/augmentation RNG")
    if not np.isfinite(pre_serve_window_s) or pre_serve_window_s < 0:
        raise ValueError("Invalid pre-serve window")
    times = np.asarray(record.get("times_s"))
    xy = np.asarray(record.get("xy_px"))
    size = np.asarray(record.get("image_size"), dtype=float)
    if (record.get("fps") != 30 or times.ndim != 1 or len(times) < 3
            or not np.issubdtype(times.dtype, np.floating) or not np.isfinite(times).all()
            or not np.allclose(np.diff(times), 1/30, rtol=0, atol=1e-9)):
        raise ValueError("Expected the original uniform 30fps BFMD training clock")
    if xy.shape != (len(times), 2) or np.isinf(xy).any():
        raise ValueError("Expected a native trajectory with finite values or NaN gaps")
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Invalid image size")
    for name in ("hits_s", "bounces_s"):
        a = np.asarray(record.get(name))
        if (a.ndim != 1 or not np.issubdtype(a.dtype, np.floating) or not np.isfinite(a).all()
                or np.any(np.diff(a) <= 0) or (len(a) and (a[0] < times[0]-1e-9 or a[-1] > times[-1]+1e-9))):
            raise ValueError(f"Invalid full-source {name}")
    return times, xy, size, np.asarray(record["hits_s"]), np.asarray(record["bounces_s"])


def make_boundary_negative_view(record, rng, *, pre_serve_window_s=kin.PRE_SERVE_WINDOW_S):
    """Return ``(view_or_none, audit)``; never mutate record or retry a rejection.

    ``record`` must be the native iter_rich_rallies('train') result, optionally
    padded by pad_missing_context. Schema checks cannot detect an unmarked
    measurement perturbation: callers must supply the native record before
    generating its stress/domain variants. The helper records input hashes.
    Keep this RNG separate from existing stress/raw/camera generators.
    """
    t, xy, size, hits, bounces = _validate(record, rng, pre_serve_window_s)
    audit = dict(policy=POLICY, source_record_id=record["id"], match=record["match"],
                 source_frames=len(t), source_clock_sha256=_hash_array(t),
                 source_xy_sha256=_hash_array(xy), source_hits_sha256=_hash_array(hits),
                 source_bounces_sha256=_hash_array(bounces), rng_before_sha256=_rng_hash(rng),
                 candidate_start_count=0, attempts=0, accepted=False, rejection_reasons=[])

    def finish(view, reasons):
        audit.update(accepted=view is not None, rejection_reasons=list(reasons),
                     rng_after_sha256=_rng_hash(rng))
        return view, audit

    if len(hits) < 2:
        return finish(None, ["fewer_than_two_contacts"])
    seen = np.isfinite(xy).all(axis=1)
    nearest = np.min(np.abs(t[:, None]-hits), axis=1)
    next_idx = np.searchsorted(hits, t, side="right").clip(0, len(hits)-1)
    next_distance = hits[next_idx]-t
    bounce_distance = np.min(np.abs(t[:, None]-bounces), axis=1) if len(bounces) else np.full(len(t), np.inf)
    eligible = (seen & (t > hits[0]) & (t < hits[-1]) & (nearest > CONTACT_MARGIN_S+1e-9)
                & (next_distance > NEXT_DEPARTURE_MARGIN_S+1e-9)
                & (bounce_distance > BOUNCE_MARGIN_S+1e-9) & (t <= t[-1]-.8))
    forward = np.minimum(np.searchsorted(t, t+.10, side="right")-1, len(t)-1)
    movement = np.linalg.norm((xy[forward]-xy)/size, axis=1)
    eligible &= np.isfinite(movement) & (movement > MIN_MOVEMENT)
    eligible[:-2] &= seen[1:-1] & seen[2:]
    eligible[-2:] = False
    choices = np.flatnonzero(eligible)
    audit["candidate_start_count"] = len(choices)
    if not len(choices):
        return finish(None, ["no_label_and_motion_safe_start"])
    start = int(rng.choice(choices))
    requested_duration = float(rng.uniform(.8, 2.0))
    stop = int(np.searchsorted(t, t[start]+requested_duration, side="right"))
    view = dict(record, id=record["id"]+"/boundary-negative-0",
                source_record_id=record["id"], times_s=t[start:stop].copy(),
                xy_px=xy[start:stop].copy(), hits_s=hits.copy(), bounces_s=bounces.copy(),
                camera_target_policy="visible-events-v2", boundary_negative_policy=POLICY)
    audit.update(attempts=1, source_start_index=start, source_stop_exclusive=stop,
                 source_time_start_s=float(t[start]), source_time_last_s=float(t[stop-1]),
                 requested_duration_s=requested_duration, raw_movement_100ms=float(movement[start]),
                 crop_clock_sha256=_hash_array(view["times_s"]), crop_xy_sha256=_hash_array(view["xy_px"]))
    runs = list(rhm.macro_runs(view["times_s"], view["xy_px"], view["image_size"],
                             pre_serve_window_s=pre_serve_window_s))
    if not runs:
        return finish(None, ["no_encoded_macro"])
    indices, clock, features, clean_xy = runs[0]
    first = int(indices[0])
    clean_first = bool(first == 0 and np.isfinite(clean_xy[0]).all())
    at = float(clock[0])
    distance = float(np.min(np.maximum(np.maximum(hits-.04-at, at-hits), 0)))
    prefix = (view["times_s"] >= at-1e-9) & (view["times_s"] <= at+PREFIX_S+1e-9)
    prefix_distance = float(np.min(np.maximum(np.maximum(
        hits[None, :]-.04-view["times_s"][prefix, None],
        view["times_s"][prefix, None]-hits[None, :]), 0)))
    cleaned_movement = float(features[0, -11])
    audit.update(first_encoded_view_index=first, first_encoded_clean_seen=clean_first,
                 visual_contact_envelope_distance_s=distance,
                 minimum_prefix_visual_distance_s=prefix_distance,
                 cleaned_movement_100ms=cleaned_movement, first_encoded_source_time_s=at,
                 original_serve_time_s=float(hits[0]), original_last_contact_time_s=float(hits[-1]))
    reasons = []
    if first != 0:
        reasons.append("encoded_first_not_crop_zero")
    if not clean_first:
        reasons.append("source_first_removed_by_cleaning")
    if not (clean_first and hits[0] < at < hits[-1] and distance > CONTACT_MARGIN_S+1e-9):
        reasons.append("not_a_conservative_visual_negative")
    if prefix_distance <= CONTACT_MARGIN_S+1e-9:
        reasons.append("unsafe_first_120ms")
    if not np.isfinite(cleaned_movement) or cleaned_movement <= MIN_MOVEMENT:
        reasons.append("insufficient_cleaned_movement_100ms")
    return finish(None if reasons else view, reasons)


def make_boundary_positive_view(record, rng, *, pre_serve_window_s=kin.PRE_SERVE_WINDOW_S):
    """Sample one non-serve contact wholly inside the first 120ms of a crop.

    Only native BFMD training records are accepted. The contact's conservative
    [departure-40ms, departure] envelope stays inside the crop. Preserve source
    labels/clock/serve identity, and reject failed cleaning without redrawing.
    Use a dedicated Generator with POSITIVE_SEED, separate from all old RNGs.
    """
    t, xy, size, hits, bounces = _validate(record, rng, pre_serve_window_s)
    audit = dict(policy=POSITIVE_POLICY, source_record_id=record["id"], match=record["match"],
                 source_frames=len(t), source_clock_sha256=_hash_array(t),
                 source_xy_sha256=_hash_array(xy), source_hits_sha256=_hash_array(hits),
                 source_bounces_sha256=_hash_array(bounces), rng_before_sha256=_rng_hash(rng),
                 candidate_start_count=0, attempts=0, accepted=False, rejection_reasons=[])

    def finish(view, reasons):
        audit.update(accepted=view is not None, rejection_reasons=list(reasons),
                     rng_after_sha256=_rng_hash(rng))
        return view, audit

    seen = np.isfinite(xy).all(axis=1)
    candidates = []
    for ordinal, hit in enumerate(hits):
        if ordinal == 0:
            continue
        frame = int(np.argmin(np.abs(t-hit)))
        if abs(t[frame]-hit) > 1e-9:
            raise ValueError("Expected native BFMD contact times on the source frame grid")
        if frame+2 >= len(t) or not seen[frame:frame+3].all():
            continue
        for lead in (2, 3):
            start = frame-lead
            if start < 0 or not seen[start:start+3].all() or t[-1]-t[start] < .8-1e-9:
                continue
            if len(bounces) and np.min(np.abs(bounces-hit)) <= BOUNCE_MARGIN_S+1e-9:
                continue
            if hit-VISUAL_DEPARTURE_UNCERTAINTY_S < t[start]-1e-9 or hit > t[start]+PREFIX_S+1e-9:
                continue
            candidates.append((start, frame, ordinal))
    audit["candidate_start_count"] = len(candidates)
    if not candidates:
        return finish(None, ["no_visible_contact_safe_start"])
    start, frame, ordinal = candidates[int(rng.integers(len(candidates)))]
    duration = float(rng.uniform(.8, 2.0))
    stop = int(np.searchsorted(t, t[start]+duration, side="right"))
    view = dict(record, id=record["id"]+"/boundary-positive-0", source_record_id=record["id"],
                times_s=t[start:stop].copy(), xy_px=xy[start:stop].copy(),
                hits_s=hits.copy(), bounces_s=bounces.copy(), camera_target_policy="visible-events-v2",
                boundary_positive_policy=POSITIVE_POLICY)
    audit.update(attempts=1, source_start_index=start, source_stop_exclusive=stop,
                 source_time_start_s=float(t[start]), source_time_last_s=float(t[stop-1]),
                 requested_duration_s=duration, source_departure_index=frame,
                 contact_ordinal=ordinal, departure_time_s=float(hits[ordinal]),
                 departure_after_start_s=float(hits[ordinal]-t[start]),
                 visual_contact_envelope_s=[float(hits[ordinal]-.04), float(hits[ordinal])],
                 original_serve_time_s=float(hits[0]), original_last_contact_time_s=float(hits[-1]),
                 crop_clock_sha256=_hash_array(view["times_s"]), crop_xy_sha256=_hash_array(view["xy_px"]))
    runs = list(rhm.macro_runs(view["times_s"], view["xy_px"], size,
                             pre_serve_window_s=pre_serve_window_s))
    if not runs:
        return finish(None, ["no_encoded_macro"])
    indices, clock, _, clean = runs[0]
    reasons = []
    clean_first = bool(indices[0] == 0 and np.isfinite(clean[0]).all())
    if not clean_first:
        reasons.append("crop_zero_not_retained_visible")
    at = np.flatnonzero(indices == frame-start)
    if not len(at):
        reasons.append("departure_not_in_first_macro")
    elif not np.isfinite(clean[at[0]]).all():
        reasons.append("departure_removed_by_cleanup")
    elif abs(clock[at[0]]-hits[ordinal]) > 1e-9:
        reasons.append("departure_time_changed")
    audit.update(first_encoded_view_index=int(indices[0]), first_encoded_clean_seen=clean_first,
                 departure_encoded_index=int(at[0]) if len(at) else None)
    return finish(None if reasons else view, reasons)
