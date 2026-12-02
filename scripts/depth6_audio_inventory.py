"""Inventory fixed publisher hit windows and frozen audio onsets, without generating or selecting events."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import struct

import numpy as np

from badminton.reconstruct import ROOT, write_json
from scripts.stage7c_reference import _labels, TAGS


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def boxes(data):
    """ISO BMFF box iterator. Media bytes stay on the original memoryview."""
    pos = 0
    while pos + 8 <= len(data):
        size, code = struct.unpack_from(">I4s", data, pos)
        head = 8
        if size == 1:
            size = struct.unpack_from(">Q", data, pos + 8)[0]
            head = 16
        if size == 0:
            size = len(data) - pos
        if size < head or pos + size > len(data):
            raise ValueError(f"Invalid MP4 {code!r} box")
        yield code, data[pos + head : pos + size]
        pos += size


def original_streams(path):
    data = path.read_bytes()
    movie = dict(boxes(memoryview(data)))[b"moov"]
    streams = []
    for code, container in boxes(movie):
        if code != b"trak":
            continue
        media = dict(boxes(dict(boxes(container))[b"mdia"]))
        kind = bytes(media[b"hdlr"][8:12]).decode("ascii")
        header = media[b"mdhd"]
        offset = 20 if header[0] == 1 else 12
        timescale = struct.unpack_from(">I", header, offset)[0]
        info = dict(boxes(dict(boxes(media[b"minf"]))[b"stbl"]))
        description = info[b"stsd"]
        [entry_count] = struct.unpack_from(">I", description, 4)
        if entry_count != 1:
            raise ValueError("Expected a single native sample description")
        sample_entry = description[8:]
        fmt = bytes(sample_entry[4:8]).decode("ascii")
        table = info[b"stts"]
        n = struct.unpack_from(">I", table, 4)[0]
        periods = [struct.unpack_from(">II", table, 8 + 8 * i) for i in range(n)]
        samples = sum(count for count, _ in periods)
        ticks = sum(count * dt for count, dt in periods)
        stream = dict(
            handler=kind,
            sample_entry=fmt,
            time_base=f"1/{timescale}",
            sample_count=samples,
            media_ticks=ticks,
            media_duration_before_edit_s=ticks / timescale,
        )
        if kind == "vide":
            stream["mean_fps"] = str(Fraction(samples * timescale, ticks))
            stream["sample_durations_s"] = sorted(set(dt / timescale for _, dt in periods))
        if kind == "soun":
            stream["channel_count"] = struct.unpack_from(">H", sample_entry, 24)[0]
            stream["sample_rate_hz"] = struct.unpack_from(">I", sample_entry, 32)[0] / 65536
        streams.append(stream)
    return dict(
        video=str(path.relative_to(ROOT).as_posix()), sha256=sha256(data).hexdigest(), streams=streams
    )


def count_windows(peaks, hits, radius):
    offsets = np.array([p["time_s"] for p in peaks])[None, :] - hits[:, None]
    match = abs(offsets) <= radius + 1e-12
    counts = match.sum(axis=1)
    ids = [np.flatnonzero(row).tolist() for row in match]
    strong = np.array([p["confidence"] >= 0.70 for p in peaks])
    return dict(
        halfwidth_s=radius,
        zero=int((counts == 0).sum()),
        one=int((counts == 1).sum()),
        multiple=int((counts > 1).sum()),
        within_any_window=int(match.any(axis=0).sum()),
        outside_all_windows=int((~match.any(axis=0)).sum()),
        peaks_in_multiple_hit_windows=int(np.sum(match.sum(axis=0) > 1)),
        windows_with_any_strong=int(np.sum(match[:, strong].any(axis=1))),
        candidate_indices_by_hit=ids,
    )


def bfmd(tag, alignment):
    src = ROOT / f"data/raw/bfmd/demo_{tag}.mp4"
    info = original_streams(src)
    cache = ROOT / "results/stage7c/audio" / (("development" if tag == "petronas" else tag) + ".json")
    old = read(cache)
    assert info["sha256"] == old["video_sha256"] == alignment["sha256"]
    fps = alignment["fps"]
    video = next(s for s in info["streams"] if s["handler"] == "vide")
    audio = next(s for s in info["streams"] if s["handler"] == "soun")
    assert (
        float(Fraction(video["mean_fps"])) == fps
        and audio["sample_rate_hz"] == old["stream_clock"]["sample_rate_hz"]
    )
    start = alignment["source_start_frame"]
    frames = sorted(
        f - start
        for f, labels in _labels(tag).items()
        if "hit" in labels and 0 <= f - start < alignment["n_frames"]
    )
    assert len(frames) == alignment["manual_hits"]
    times = np.array(frames) / fps
    peaks = old["candidates"]
    delay = old["calibration"]["delay_s"]
    assert delay == 0.158 and all(abs(p["time_s"] - (p["raw_time_s"] - delay)) < 1e-9 for p in peaks)
    ref = ROOT / "data/raw/bfmd" / TAGS[tag] / "shot_type.json"
    info.update(
        tag=tag,
        clip_role="latency_development" if tag == "petronas" else "frozen_transfer",
        manual_clock_source=str(ref.relative_to(ROOT).as_posix()),
        manual_clock_source_sha256=sha256(ref.read_bytes()).hexdigest(),
        timing_provenance="Publisher origin=manual hit point in frame-indexed shot_type timeline; Stage7C independently aligned clip offset.",
        source_start_frame=start,
        frame_period_s=1 / fps,
        local_hit_frames=frames,
        number_of_fixed_hits=len(frames),
        audio_status=old["status"],
        frozen_audio_cache=str(cache.relative_to(ROOT).as_posix()),
        audio_cache_sha256_lf=sha256(cache.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        native_audio_transport=old["stream_clock"],
        frozen_common_latency_s=delay,
        original_raw_peak_count=len(peaks),
        strong_weak_count=dict(Counter("strong" if p["confidence"] >= 0.7 else "weak" for p in peaks)),
        peaks=[
            dict(
                index=i,
                raw_time_s=p["raw_time_s"],
                delay_corrected_s=p["time_s"],
                confidence=p["confidence"],
            )
            for i, p in enumerate(peaks)
        ],
        windows={
            key: count_windows(peaks, times, w)
            for key, w in (
                ("half_frame", 0.5 / fps),
                ("one_frame", 1 / fps),
                ("two_frames_primary", 2 / fps),
                ("historical_100ms_scoring", 0.1),
                ("historical_150ms_matching_cap", 0.15),
            )
        },
    )
    if tag == "petronas":
        info["development_calibration_raw_strong_delays_s"] = old["development"]["consensus_raw_delays_s"]
    local = {}
    for mode in ("holdout", "deployment"):
        if tag == "petronas":
            source = ROOT / "results/stage75/candidates-validation.json"
            clock = read(source)["development"][mode]["audio_delay"]
        else:
            source = ROOT / "results/stage75/real/observations" / f"{tag}-{mode}.json"
            clock = read(source)["audio_delay"]
        # Use the saved single correction, even for unresolved=0 fallbacks.
        # No offset, branch, peaks or windows are chosen using publisher hits.
        corrected = [dict(p, time_s=p["raw_time_s"] - clock["delay_s"]) for p in peaks]
        local[mode] = dict(
            source=str(source.relative_to(ROOT).as_posix()),
            clock=clock,
            default_zero_is_uncalibrated_fallback=clock["status"] == "unresolved",
            two_frames_primary=count_windows(corrected, times, 2 / fps),
            fixed_35ms=count_windows(corrected, times, 0.035),
        )
    info["frozen_stage75_clip_delay"] = local
    return info


def main():
    align = read(ROOT / "results/stage7c/reference/alignment.json")["clips"]
    clips = [bfmd(tag, align[tag]) for tag in ("petronas", "kapal", "victor", "yonex")]
    events = read(ROOT / "configs/stage7/real_events.json")
    for tag in ("fuzhou_3_02_00", "fuzhou_3_07_05"):
        info = original_streams(
            ROOT / "data/raw/tracknetv3/Professional/match4/video" / (tag.removeprefix("fuzhou_") + ".mp4")
        )
        assert all(s["handler"] != "soun" for s in info["streams"])
        rec = events[tag]
        times = rec["reference_hit_frames"]
        info.update(
            tag=tag,
            clip_role="no_audio_control",
            audio_status="no_audio_stream",
            manual_clock_source="configs/stage7/real_events.json",
            manual_clock_provenance="ShuttleSet publisher frame clock aligned to Fuzhou clip; left-censored opening service has no clip frame.",
            local_hit_frames=times,
            number_of_fixed_hits=sum(t is not None for t in times),
            censored_count=times.count(None),
            frame_period_s=1 / rec["fps"],
            windows=None,
            peaks=None,
        )
        clips.append(info)
    groups = {}
    for label, group in (
        ("petronas_development", clips[:1]),
        ("held_out_three", clips[1:4]),
        ("four_combined", clips[:4]),
    ):
        groups[label] = {
            k: {
                f: sum(r["windows"][k][f] for r in group)
                for f in (
                    "zero",
                    "one",
                    "multiple",
                    "within_any_window",
                    "outside_all_windows",
                    "peaks_in_multiple_hit_windows",
                    "windows_with_any_strong",
                )
            }
            for k in group[0]["windows"]
        }
        groups[label]["total_fixed_hits"] = sum(r["number_of_fixed_hits"] for r in group)
        groups[label]["total_cached_transients"] = sum(r["original_raw_peak_count"] for r in group)
        for mode in ("holdout", "deployment"):
            arms = [r["frozen_stage75_clip_delay"][mode] for r in group]
            groups[label]["stage75_" + mode] = {}
            for window in ("two_frames_primary", "fixed_35ms"):
                for calibration, subset in (
                    ("all_with_fallback", arms),
                    ("estimated_only", [a for a in arms if a["clock"]["status"] == "estimated"]),
                ):
                    groups[label]["stage75_" + mode][window + "_" + calibration] = {
                        key: sum(arm[window][key] for arm in subset)
                        for key in (
                            "zero",
                            "one",
                            "multiple",
                            "within_any_window",
                            "outside_all_windows",
                            "windows_with_any_strong",
                        )
                    }
    out = ROOT / "results/depth6/audio/inventory.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        out,
        dict(
            scope="Fixed publisher hit identities only. No event-count estimation, peak selection or target-clip delay calibration.",
            primary_window="Absolute frozen delay-corrected onset minus designated publisher frame time <= two native frame periods. Fixed +/-2-frame bracket used previously for BFMD manual events. The half-frame bracket is a display-quantization sensitivity check, not a verified labeling-error bound.",
            historical_noise_scale_s=2 / 30,
            delay_scope="Petronas calibration, applied unchanged to all four. Zero decoded AV start offset is container sync, not physical capture sync.",
            stage75_comparison="Separately use both pre-existing per-clip corrections, from automatic visual/strong-audio anchors. Resolved sigma has 35 ms floor. Unresolved records use zero correction and sigma 173 ms; their operational counts are retained as fallbacks and excluded in estimated_only. A 35 ms count cut is a sensitivity check, not a measured sigma. Neither branch uses publisher hits to recalibrate this inventory.",
            source_identification="Single and multiple candidates have unknown physical origin. Out-of-window transients are temporal nonmatches, not verified crowd/shoe/noise events; no independent audio source labels.",
            metrology="Publisher contact labels have integer video-frame resolution. No independent millisecond-level impact or pressure-arrival ground truth, surveyed microphone coordinates, calibrated multichannel impulse paths or per-match sound-travel latency were supplied. Two channels are a broadcast mix, not attributed to two microphone positions.",
            no_audio_rule="Stream absent means audio evidence unavailable; those video hits are not counted as observed zero-peak windows.",
            clips=clips,
            groups=groups,
        ),
    )


if __name__ == "__main__":
    main()
