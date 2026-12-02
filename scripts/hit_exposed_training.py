"""Opt-in raw training records for the six already-opened native-v2 development clips.

These records are compatible with train_hit_raw_adaptation.encode_record(raw=True).
All frame numbers in the provenance are zero-based source frames.
"""

import hashlib
import json
from pathlib import Path

from filelock import FileLock
import numpy as np

from badminton import hit_multimodal as visual
from badminton.video_rally import read_shuttle
from scripts.evaluate_hit_native import frame_range, reference_frames
from scripts.stage7_fetch_tracknet import digest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/hit-events/blind-raw-v2.json"
FIRST_REPORT = ROOT / "results/hit_detection/native-v2-first-unseen-clips.json"
CACHE_ROOT = ROOT / "data/work/hit_native_v2_frozen"
MANIFEST_LF_SHA256 = "c83bb91134f5ada56c3443454ab50f1f2d7a4a3cbe884baa99d7486672735396"
REPORT_LF_SHA256 = "ce02059488a96d44dd7133fe74e0d486af8fe7b854e5a922df416be915d39ffa"
MARGIN_S = 0.12


def sealed_json(path, checksum):
    data = path.read_bytes()
    if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != checksum:
        raise ValueError(f"Unexpected frozen development input: {path.name}")
    return json.loads(data)


def records_from_clip(clip, times, raw, enhanced, main_view, size):
    """Form source-clock runs and whitelist point support and reviewed negative windows."""
    t = np.asarray(times, dtype=float)
    view = np.asarray(main_view, dtype=bool)
    n = clip["decoded_frames"]
    if (
        t.shape != (n,)
        or view.shape != (n,)
        or raw.shape != (n, 2)
        or enhanced.shape != (n, 2)
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Incompatible native frame clocks or trajectory shapes")
    points, _ = reference_frames(clip)
    points = np.asarray(points, dtype=int)
    reviewed_negative = np.zeros(n, dtype=bool)
    for row in clip.get("confirmed_no_contact_windows", []):
        lo, hi = frame_range(row, n)
        reviewed_negative[lo : hi + 1] = True
    if reviewed_negative[points].any():
        raise ValueError("Point contact falls in a confirmed negative window")
    excluded = np.zeros(n, dtype=bool)
    excluded_ranges = []
    for key in ("interval_only_contacts", "uncertain_contacts", "uncertain_windows", "uncertain"):
        for row in clip.get(key, []):
            lo, hi = frame_range(row, n)
            padded = (t >= t[lo] - MARGIN_S - 1e-9) & (t <= t[hi] + MARGIN_S + 1e-9)
            excluded |= padded
            padded_frames = np.flatnonzero(padded)
            excluded_ranges.append(
                dict(
                    reason=key,
                    source_inclusive=[lo, hi],
                    padded_inclusive=[int(padded_frames[0]), int(padded_frames[-1])],
                )
            )

    records = []
    runs = []
    supervised = np.zeros(n, dtype=bool)
    retained_points = []
    for run in visual.main_view_runs(view):
        if run.stop - run.start < 3:
            continue
        clock = t[run]
        source_points = points[(points >= run.start) & (points < run.stop) & ~excluded[points]]
        local = source_points - run.start
        support = np.zeros(len(clock), dtype=bool)
        for frame in local:
            support |= np.abs(clock - clock[frame]) <= MARGIN_S + 1e-9
        # At a left-censored opening, positive-window tails before the first known
        # contact must not silently supervise an otherwise unreviewed prefix.
        if (run.start > 0 or clip["left_truncated"]) and len(local):
            support[: local[0]] = False
        mask = (support | reviewed_negative[run]) & ~excluded[run]
        supervised[run] = mask
        retained_points.extend(source_points.tolist())
        runs.append(
            dict(
                source_range_half_open=[run.start, run.stop],
                local_visual_frames=local.tolist(),
                source_visual_frames=source_points.tolist(),
                supervised_source_frames=(np.flatnonzero(mask) + run.start).tolist(),
                supervised_reviewed_negative_frames=(
                    np.flatnonzero(mask & reviewed_negative[run]) + run.start
                ).tolist(),
            )
        )
        if not mask.any():
            continue
        for variant, xy in (("track", raw), ("enhanced", enhanced)):
            records.append(
                dict(
                    id=f"{clip['id']}/{run.start}-{run.stop}/{variant}",
                    match=clip["id"],
                    split="train",
                    fps=clip["fps"],
                    image_size=tuple(size),
                    times_s=clock.copy(),
                    xy_px=xy[run].copy(),
                    visual_frames=local.copy(),
                    loss_mask=mask.copy(),
                    hits_s=t[source_points].copy(),
                    bounces_s=np.array([], dtype=float),
                    source_start_frame=run.start,
                    source_stop_frame_exclusive=run.stop,
                )
            )
    info = dict(
        id=clip["id"],
        use="explicitly promoted opened development clip",
        left_truncated=clip["left_truncated"],
        decoded_frames=n,
        runs=runs,
        point_count=len(points),
        retained_point_frames=retained_points,
        omitted_point_frames=sorted(set(points.tolist()) - set(retained_points)),
        excluded_ranges=excluded_ranges,
        off_main_view_frames=np.flatnonzero(~view).tolist(),
        unsupervised_source_frames=np.flatnonzero(~supervised).tolist(),
        supervised_frames=int(supervised.sum()),
    )
    return records, info


def load_exposed_raw_training(*, cache_root=CACHE_ROOT):
    """Verify sealed v2 sources and cached observations without extracting or training models."""
    manifest = sealed_json(MANIFEST, MANIFEST_LF_SHA256)
    first = sealed_json(FIRST_REPORT, REPORT_LF_SHA256)
    clips = manifest["clips"]
    if (
        first["freeze"]["manifest_lf_sha256"] != MANIFEST_LF_SHA256
        or len(clips) != 6
        or {c["id"] for c in clips} != set(first["clips"])
        or len({c["video_sha256"] for c in clips}) != 6
    ):
        raise ValueError("Expected the six sealed native-v2 clips")
    provenance = dict(
        manifest=MANIFEST.relative_to(ROOT).as_posix(),
        manifest_lf_sha256=MANIFEST_LF_SHA256,
        first_evaluation=FIRST_REPORT.relative_to(ROOT).as_posix(),
        first_evaluation_lf_sha256=REPORT_LF_SHA256,
        point_and_exclusion_margin_s=MARGIN_S,
        clock="original source seconds, local frame indices within each continuous main-view run",
        target_policy="raw visual-to-departure hit/offset; teacher-soft serve, bounce, live",
        clips=[],
    )
    all_records = []
    for clip in clips:
        saved = first["clips"][clip["id"]]
        pred = saved["prediction"]
        sha = clip["video_sha256"]
        if saved["reference"] != clip or pred["video_sha256"] != sha or digest(ROOT / clip["video"]) != sha:
            raise ValueError(f"Sealed reference or source mismatch: {clip['id']}")
        cache = Path(cache_root) / sha
        cues, cue_hash = visual.read_player_cue_cache(cache, sha)
        if cue_hash != pred["player_cues_sha256"]:
            raise ValueError(f"Main-view cache differs from the frozen run: {clip['id']}")
        expected = {"shuttle.csv": pred["shuttle_csv_sha256"], "shuttle-heatmaps.npz": pred["heatmap_sha256"]}
        with FileLock(str(cache / ".shuttle.lock"), timeout=600):
            meta = json.loads((cache / "shuttle.json").read_bytes())
            if meta["cache_key"]["video_sha256"] != sha or any(
                meta["output_sha256"].get(name) != checksum or digest(cache / name) != checksum
                for name, checksum in expected.items()
            ):
                raise ValueError(f"Shuttle cache differs from the frozen run: {clip['id']}")
            times, xy, _ = read_shuttle(cache / "shuttle.csv")
            clock_sha = hashlib.sha256(np.asarray(times, dtype="<f8").tobytes()).hexdigest()
            size = (meta["width"], meta["height"])
            if (
                clock_sha != saved["native_clock"]["little_endian_float64_seconds_sha256"]
                or len(times) != meta["frames"]
                or len(times) != pred["source_frames"]
                or np.any(np.asarray(size) != cues["image_size"])
                or list(size) != pred["image_size"]
                or not np.isclose(meta["fps"], clip["fps"], rtol=1e-5, atol=1e-6)
            ):
                raise ValueError(f"Source dimensions or native clock mismatch: {clip['id']}")
            enhanced, _, _, filtered = visual.enhance_shuttle_from_heatmaps(
                times,
                xy,
                cache / "shuttle-heatmaps.npz",
                size,
                main_view=cues["main_view"],
                return_filter_info=True,
            )
        records, info = records_from_clip(clip, times, xy, enhanced, cues["main_view"], size)
        all_records.extend(records)
        info.update(
            source_sha256=sha,
            native_clock_sha256=clock_sha,
            cache_sha256={**expected, "player_swing_cues.npz": cue_hash},
            enhanced_stationary_filter=filtered,
        )
        provenance["clips"].append(info)
    return all_records, provenance
