"""Opt-in, conservative raw-training overlay from a frozen Fuzhou pixel review.

The training entry point imports this module only for the explicitly enabled
``--fuzhou-review`` option; default training does not load the proposal. Call
``apply_fuzhou_review`` only on the full source records returned by
``load_raw_training`` (optionally accompanied by other, untouched records).
The loader has already verified each video; this helper binds that verified
source identity, original frame list, and source clock to the frozen proposal.

Reliable representatives stay in visual-contact convention. The existing raw
encoder remains responsible for visual-to-departure conversion. Interval-only
contacts are removed from point targets AND excluded from all supervised loss;
they are never converted into negative examples or arbitrary midpoint labels.
This is a training-label audit, not an independent model-success claim.
"""

import copy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROPOSAL = ROOT / "results/hit_detection/fuzhou-reference-review/proposal.json"
PROPOSAL_SHA256 = "1dbc86cbca3ab62c62b687ae84f2c0e714a7fbf79a3d22ccadd6b4bd045c7af4"
POLICY = "fuzhou-reviewed-points-and-interval-exclusions-v1"
MARGIN_S = .12
# Must agree with build_sequence_targets; regression checks both actual branches
# of the existing raw visual-to-departure conversion on the native clock.
OFFSET_SUPPORT_S = .072
TAGS = ("1_03_02", "2_02_05", "3_18_17")
VARIANTS = ("track", "enhanced")


def _array_hash(value):
    array = np.asarray(value)
    header = json.dumps([array.dtype.str, list(array.shape)], separators=(",", ":")).encode()
    return sha256(header + b"\n" + np.ascontiguousarray(array).tobytes()).hexdigest()


def _frozen_review(path):
    try:
        payload = Path(path).read_bytes()
    except OSError as exc:
        raise ValueError(f"Cannot read frozen Fuzhou review: {path}") from exc
    if sha256(payload).hexdigest() != PROPOSAL_SHA256:
        raise ValueError("Frozen Fuzhou proposal byte hash differs; refusing training overlay")
    proposal = json.loads(payload)
    clips = {clip["tag"]: clip for clip in proposal["clips"]}
    if set(clips) != set(TAGS) or sum(len(c["contacts"]) for c in clips.values()) != 58:
        raise ValueError("Frozen review does not contain the expected three clips / 58 contacts")
    return clips


def _validate_record(record, clip, provenance):
    tag = clip["tag"]
    identifier = record.get("id")
    if identifier not in {f"{tag}/{v}" for v in VARIANTS} or record.get("match") != tag:
        raise ValueError(f"Expected a full-source track/enhanced identity for {tag}: {identifier}")
    if record.get("split") != "train" or any(key in record for key in ("source_start_frame", "source_stop_frame_exclusive")):
        raise ValueError(f"Reviewed overlay requires uncropped training records: {identifier}")
    if "reviewed_training_overlay" in record:
        raise ValueError(f"Reviewed overlay was already applied: {identifier}")
    n = clip["decoded_frames"]
    times = np.asarray(record.get("times_s"))
    frames = np.asarray(record.get("visual_frames"))
    mask = np.asarray(record.get("loss_mask"))
    old_frames = np.asarray([c["original_frame"] for c in clip["contacts"]], dtype=int)
    if (times.shape != (n,) or not np.issubdtype(times.dtype, np.floating)
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError(f"Expected a finite, strictly increasing full source clock: {identifier}")
    if (not np.issubdtype(frames.dtype, np.integer) or frames.shape != old_frames.shape
            or not np.array_equal(frames, old_frames)):
        raise ValueError(f"Original visual_frames differ from frozen old references: {identifier}")
    if not np.array_equal(np.asarray(record.get("hits_s")), times[frames]):
        raise ValueError(f"Original hits_s do not match source-clock visual_frames: {identifier}")
    if mask.dtype != np.dtype(bool) or mask.shape != (n,):
        raise ValueError(f"Expected a boolean loss mask on the source clock: {identifier}")
    if np.asarray(record.get("xy_px")).shape != (n, 2):
        raise ValueError(f"Trajectory/source clock shape mismatch: {identifier}")
    listed_exclusions = np.asarray(provenance.get("excluded_loss_frames", []), dtype=int)
    if (np.any(listed_exclusions < 0) or np.any(listed_exclusions >= n)
            or np.any(mask[listed_exclusions])):
        raise ValueError(f"Record reopened provenance-excluded supervision: {identifier}")
    for start, stop in provenance.get("disputed_reference_windows", []):
        if not 0 <= start <= stop <= n or mask[start:stop].any():
            raise ValueError(f"Record reopened disputed supervision: {identifier}")
    return times, frames, mask


def apply_fuzhou_review(records, provenance, *, proposal_path=DEFAULT_PROPOSAL):
    """Return ``(records, provenance, audit)`` without mutating either input.

    All three source clips and both variants must be present and agree with the
    verified loader provenance. A mismatched/missing identity, old reference,
    clock, or frozen proposal raises ValueError; there is no silent fallback.
    Other records and provenance entries are returned as the original objects.
    Reviewed records are shallow copies whose three changed arrays are new;
    unchanged clocks, trajectories, and auxiliary data retain their bytes.
    """
    clips = _frozen_review(proposal_path)
    original_records, original_provenance = list(records), list(provenance)
    by_tag = {}
    for index, row in enumerate(original_provenance):
        tag = row.get("id")
        if tag not in clips:
            continue
        if tag in by_tag:
            raise ValueError(f"Duplicate reviewed source provenance: {tag}")
        if (row.get("group") != "fuzhou" or row.get("use") != "training"
                or row.get("source_sha256") != clips[tag]["video_sha256"]
                or row.get("contacts") != len(clips[tag]["contacts"])):
            raise ValueError(f"Source video hash or original provenance differs: {tag}")
        if "reviewed_training_overlay" in row:
            raise ValueError(f"Reviewed provenance was already covered: {tag}")
        by_tag[tag] = (index, row)
    if set(by_tag) != set(TAGS):
        raise ValueError("Expected verified provenance for all three reviewed Fuzhou clips")

    selected = {tag: {} for tag in TAGS}
    for index, record in enumerate(original_records):
        tag = record.get("match")
        prefix = str(record.get("id", "")).split("/", 1)[0]
        if tag not in clips and prefix not in clips:
            continue
        if tag != prefix or tag not in clips:
            raise ValueError(f"Inconsistent reviewed source identity: {record.get('id')}")
        times, frames, mask = _validate_record(record, clips[tag], by_tag[tag][1])
        variant = record["id"].split("/")[-1]
        if variant in selected[tag]:
            raise ValueError(f"Duplicate reviewed variant: {record['id']}")
        selected[tag][variant] = (index, record, times, frames, mask)
    for tag, variants in selected.items():
        if set(variants) != set(VARIANTS):
            raise ValueError(f"Both full track/enhanced records are required: {tag}")
        if not np.array_equal(variants["track"][2], variants["enhanced"][2]):
            raise ValueError(f"Track/enhanced source clocks differ: {tag}")

    output_records = original_records.copy()
    output_provenance = original_provenance.copy()
    clip_audits = []
    for tag in TAGS:
        clip = clips[tag]
        times = selected[tag]["track"][2]
        representatives = [c for c in clip["contacts"] if c["representative_reliable"]]
        intervals = [c for c in clip["contacts"] if not c["representative_reliable"]]
        excluded = np.zeros(len(times), dtype=bool)
        windows = []
        for contact in intervals:
            old = contact["original_frame"]
            lo, hi = contact["minimum_reliable_contact_interval_inclusive"]
            lo, hi = min(lo, old), max(hi, old)
            lower, upper = float(times[lo]) - MARGIN_S, float(times[hi]) + MARGIN_S
            window = (times >= lower - 1e-9) & (times <= upper + 1e-9)
            excluded |= window
            windows.append(dict(shot_index=contact["shot_index"], removed_old_frame=old,
                reviewed_interval_inclusive=contact["minimum_reliable_contact_interval_inclusive"],
                old_and_interval_envelope_inclusive=[lo, hi], padded_time_bounds_inclusive_s=[lower, upper],
                excluded_source_frames=np.flatnonzero(window).tolist(), supervision="excluded, not negative"))
        point_frames = np.asarray([c["representative_frame"] for c in representatives], dtype=int)
        moved = [dict(shot_index=c["shot_index"], original_frame=c["original_frame"],
                      representative_frame=c["representative_frame"],
                      delta_frames=c["representative_frame"]-c["original_frame"],
                      delta_s=float(times[c["representative_frame"]]-times[c["original_frame"]]))
                 for c in representatives if c["original_frame"] != c["representative_frame"]]
        audit = dict(id=tag, source_sha256=clip["video_sha256"], original_contacts=len(clip["contacts"]),
            point_contacts=len(representatives), interval_only_contacts=len(intervals),
            original_visual_frames=[c["original_frame"] for c in clip["contacts"]],
            reviewed_point_frames=point_frames.tolist(), representative_moves=moved,
            interval_exclusions=windows, interval_excluded_source_frames=np.flatnonzero(excluded).tolist(),
            source_clock_sha256=_array_hash(times), variants={})
        for variant in VARIANTS:
            index, record, _, frames, mask = selected[tag][variant]
            new_mask = mask & ~excluded
            for contact in intervals:
                old = contact["original_frame"]
                lo, hi = contact["minimum_reliable_contact_interval_inclusive"]
                plausible_visual = np.unique(np.r_[old, np.arange(lo, hi+1)])
                departures = np.unique(np.minimum(np.r_[plausible_visual, plausible_visual+1], len(times)-1))
                support = np.any(np.abs(times[:, None]-times[departures]) <= OFFSET_SUPPORT_S + 1e-9, axis=1)
                if np.any(support & new_mask):
                    raise ValueError(f"Native clock leaves removed contact offset support outside the fixed exclusion margin: {record['id']} shot {contact['shot_index']}")
            reviewed = dict(record)
            reviewed["visual_frames"] = point_frames.astype(frames.dtype, copy=True)
            reviewed["hits_s"] = times[point_frames].copy()
            reviewed["loss_mask"] = new_mask
            reviewed["reviewed_training_overlay"] = dict(policy=POLICY, proposal_sha256=PROPOSAL_SHA256)
            output_records[index] = reviewed
            existing_conflicts, new_conflicts, partial_support, departure_conflicts = [], [], [], []
            for contact in representatives:
                frame = contact["representative_frame"]
                identity = dict(shot_index=contact["shot_index"], representative_frame=frame)
                if not mask[frame]:
                    existing_conflicts.append(identity)
                if mask[frame] and not new_mask[frame]:
                    new_conflicts.append(identity)
                support = np.abs(times-times[frame]) <= MARGIN_S + 1e-9
                if np.any(support & ~new_mask):
                    partial_support.append(dict(**identity,
                        excluded_support_frames=np.flatnonzero(support & ~new_mask).tolist(),
                        possible_departure_frame=min(frame+1, len(times)-1),
                        possible_departure_frame_is_supervised=bool(new_mask[min(frame+1,len(times)-1)])))
                for departure in sorted({frame, min(frame+1, len(times)-1)}):
                    offset_support = np.abs(times-times[departure]) <= OFFSET_SUPPORT_S + 1e-9
                    if np.any(offset_support & ~new_mask):
                        departure_conflicts.append(dict(**identity, possible_departure_frame=departure,
                            target_conflicts_with_existing_mask=bool(not mask[departure]),
                            target_conflicts_with_effective_mask=bool(not new_mask[departure]),
                            masked_offset_support_frames=np.flatnonzero(offset_support & ~new_mask).tolist()))
            audit["variants"][variant] = dict(record_id=record["id"],
                preexisting_excluded_frames=np.flatnonzero(~mask).tolist(),
                newly_excluded_frames=np.flatnonzero(mask & ~new_mask).tolist(),
                final_excluded_frames=np.flatnonzero(~new_mask).tolist(),
                representative_existing_mask_conflicts=existing_conflicts,
                representative_new_mask_conflicts=new_conflicts,
                representative_partially_masked_support=partial_support,
                representative_departure_support_conflicts=departure_conflicts,
                removed_contacts_actual_offset_support_excluded=True,
                array_sha256=dict(original_visual_frames=_array_hash(frames),
                    reviewed_visual_frames=_array_hash(reviewed["visual_frames"]),
                    original_loss_mask=_array_hash(mask), reviewed_loss_mask=_array_hash(new_mask),
                    reviewed_hits_s=_array_hash(reviewed["hits_s"]), unchanged_xy_px=_array_hash(record["xy_px"])))
            assert not np.any(new_mask & ~mask)
        provenance_index, old_provenance = by_tag[tag]
        new_provenance = copy.deepcopy(old_provenance)
        new_provenance["contacts"] = len(representatives)
        new_provenance["reviewed_training_overlay"] = copy.deepcopy(audit)
        new_provenance["reviewed_training_overlay"].update(policy=POLICY, proposal_sha256=PROPOSAL_SHA256)
        # Existing exclusions/disputes remain unchanged as loader provenance.
        # Effective masks are recorded per variant above, including any extra
        # conservative exclusions supplied by the caller.
        output_provenance[provenance_index] = new_provenance
        clip_audits.append(audit)
    variant_rows = [variant for clip in clip_audits for variant in clip["variants"].values()]
    helper_bytes = Path(__file__).read_bytes()
    report = dict(policy=POLICY, proposal_sha256=PROPOSAL_SHA256,
        helper_sha256=sha256(helper_bytes).hexdigest(),
        helper_lf_sha256=sha256(helper_bytes.replace(b"\r\n", b"\n")).hexdigest(),
        margin_s=MARGIN_S, verified_offset_support_s=OFFSET_SUPPORT_S,
        scope="Opt-in raw-training supervision only; original scoring references/reports unchanged. Not independent evaluation.",
        source_identity_boundary="Source SHA comes from load_raw_training provenance, whose loader verified the actual video/cache; this helper does not decode or rehash videos.",
        timing="hits_s = original times_s[reviewed visual frame]; existing raw encoder performs visual-to-departure conversion.",
        mask_policy="Original masks AND NOT expanded old/interval envelopes; no previously excluded frame is reopened, no interval midpoint or negative target is introduced.",
        counts=dict(unique_source_clips=3, reviewed_records=6,
            unchanged_records=len(original_records)-6, original_unique_contacts=58,
            reviewed_unique_point_contacts=sum(c["point_contacts"] for c in clip_audits),
            excluded_unique_interval_contacts=sum(c["interval_only_contacts"] for c in clip_audits),
            moved_unique_representatives=sum(len(c["representative_moves"]) for c in clip_audits),
            source_interval_excluded_frames=sum(len(c["interval_excluded_source_frames"]) for c in clip_audits),
            newly_excluded_record_frames=sum(len(v["newly_excluded_frames"]) for v in variant_rows),
            existing_mask_conflicts_per_record=sum(len(v["representative_existing_mask_conflicts"]) for v in variant_rows),
            new_mask_conflicts_per_record=sum(len(v["representative_new_mask_conflicts"]) for v in variant_rows)),
        clips=clip_audits)
    assert report["counts"]["reviewed_unique_point_contacts"] == 28
    assert report["counts"]["excluded_unique_interval_contacts"] == 30
    return output_records, output_provenance, report
