"""Audit decoder offset limits and visual departure conversion on opened clocks."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from badminton import hit_multimodal as multi, hit_rally_model as rally, hit_wrist
from badminton.event_scores import event_metrics
from badminton.video_rally import read_shuttle
from scripts import evaluate_hit_native as native
from scripts.probe_hit_weak_visual import ROOT, PRIOR, load_cases, read
from scripts.stage7_fetch_tracknet import digest


def audit_run(clock, xy, size, start, stop, model, left):
    t = clock[start:stop]
    heads = rally.score_track(t, xy[start:stop], size, model)
    scores = rally.composite_scores(
        heads, **{k: float(model[k]) for k in ("bounce_weight", "live_weight", "serve_boost")}
    )
    dep = rally.decode_events(
        t, scores, heads, **{k: float(model[k]) for k in ("score_cutoff", "offset_gain", "separation_s")}
    )
    aligned = rally.align_visual_contacts(t, heads["clean_seen"], dep)
    rows = np.flatnonzero(heads["eligible"])
    breaks = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > rally.kin.MACRO_GAP_S)) + 1
    eligible_runs = [r for r in np.split(rows, breaks) if len(r)]
    audit = []
    for i, (event, vis) in enumerate(zip(dep, aligned)):
        peak, d, f = event["peak_frame"], event["frame"], vis["frame"]
        elig = next(r for r in eligible_runs if r[0] <= peak <= r[-1])
        elo, ehi = int(elig[0]), int(elig[-1])
        prev = dep[i - 1]["frame"] if i and dep[i - 1]["peak_frame"] >= elo else elo - 1
        following = (
            dep[i + 1]["peak_frame"] if i + 1 < len(dep) and dep[i + 1]["peak_frame"] <= ehi else ehi + 1
        )
        lo = max(elo, prev + 1, peak - 2)
        hi = min(ehi, following - 1, peak + 2)
        target = float(t[peak] + float(model["offset_gain"]) * heads["offset_s"][peak])
        nearest = int(lo + np.argmin(abs(t[lo : hi + 1] - target)))
        assert nearest == d
        seen = bool(heads["clean_seen"][d])
        unaligned = d - int(seen)
        assert f == max(aligned[i - 1]["frame"] + 1 if i else 0, unaligned)
        # Hypothetical nearest departure including missing frames outside the physical video.
        # Internal boundaries can use the actual source timestamps. At physical ends
        # infer only the adjacent interval, with the source's local nominal spacing.
        ff = np.arange(max(-2, peak + start - 2), min(len(clock) + 1, peak + start + 2) + 1)
        ft = np.interp(ff, np.arange(len(clock)), clock)
        ft[ff < 0] = clock[0] + ff[ff < 0] * (clock[1] - clock[0])
        ft[ff >= len(clock)] = clock[-1] + (ff[ff >= len(clock)] - len(clock) + 1) * (clock[-1] - clock[-2])
        unconstrained = int(ff[np.argmin(abs(ft - target))])
        audit.append(
            dict(
                frame=f + start,
                peak=peak + start,
                departure=d + start,
                clean_seen=seen,
                score=event["score"],
                main_or_crop=[start, stop],
                left_boundary=left,
                eligible_range=[elo + start, ehi + start],
                offset_raw_s=float(heads["offset_s"][peak]),
                offset_target_s=target,
                decoder_frames=[start + lo, start + hi],
                nearest_source_departure=unconstrained,
                offset_target_minus_start_s=target - t[0],
                offset_target_minus_end_s=target - t[-1],
                offset_target_outside_bounds=(
                    "left" if target < t[lo] else "right" if target > t[hi] else None
                ),
                constrained_choice_differs=unconstrained != d + start,
                visual_unclamped=unaligned + start,
                visual_clamp=f != unaligned,
                visible_departure_at_run_start=bool(seen and d == 0),
                dropped_by_edge_semantics=bool(seen and d == 0 and left in ("source", "crop")),
            )
        )
    return audit


def event_scores(ref, frames, t):
    pred = dict(
        source_frames=len(t),
        frame_index_origin=0,
        fps=ref["fps"],
        events=[dict(frame=f, time_s=t[f]) for f in frames],
    )
    result = native.score_clip(ref, pred, t)
    return {k: v["all_confirmed"] for k, v in result["scores"].items()}


def window_scores(ref, frames, t):
    return {
        f"{ms}ms": {k: mm[k] for k in ("tp", "fp", "fn")}
        for ms in (50, 100)
        for mm in [event_metrics(t[np.array(ref, dtype=int)], t[np.array(frames, dtype=int)], ms / 1000.0)]
    }


def collect():
    folder = ROOT / "results/hit_detection"
    spec = {
        "frame12": ("rally_hit_promoted_frame12.npz", "promoted-frame12-training-clips.json"),
        "reviewed": ("rally_hit_frame_reviewed.npz", "frame-reviewed-training-clips.json"),
    }
    models, reports, source = {}, {}, {}
    for key, (file, reference) in spec.items():
        reports[key] = read(folder / reference)
        assert digest(folder / file) == reports[key]["model_sha256"]
        source[key] = dict(weight_sha256=digest(folder / file), baseline_sha256=digest(folder / reference))
        models[key] = rally.load_model(folder / file, device="cpu")
    win_path = folder / "promoted-frame12-camera-windows.json"
    groups = read(win_path)["models"][source["frame12"]["weight_sha256"]]["variants"]
    by_tag = {}
    for variant, v in groups.items():
        assert len(v["rows"]) == 102
        for row in v["rows"]:
            by_tag.setdefault(row["clip"], []).append((variant, row))
    result = dict(models=source, window_report_sha256=digest(win_path), samples=[])
    for case in load_cases(read(PRIOR)):
        tag = case["tag"]
        cache = ROOT / case["cache"]
        meta = read(cache / "shuttle.json")
        cue, cs = multi.read_player_cue_cache(cache, case["ref"]["video_sha256"])
        assert all(
            digest(cache / n) == meta["output_sha256"][n] for n in ("shuttle.csv", "shuttle-heatmaps.npz")
        )
        t, raw, _ = read_shuttle(cache / "shuttle.csv")
        size = cue["image_size"]
        with np.load(cache / "wrist_pose.npz", allow_pickle=False) as z:
            ident = json.loads(str(z["metadata"]))
            assert ident["video_sha256"] == case["ref"]["video_sha256"] and ident["player_cues_sha256"] == cs
            pose = {key: z[key] for key in ("times", "xy", "quality", "height")}
        enhanced = multi.enhance_shuttle_from_heatmaps(
            t, raw, cache / "shuttle-heatmaps.npz", size, main_view=cue["main_view"]
        )[0]
        for key, model in models.items():
            c = reports[key]["clips"][tag]
            frames = c["frames"]
            evidence = []
            for run in multi.main_view_runs(cue["main_view"]):
                if run.stop - run.start >= 3:
                    evidence += audit_run(
                        t,
                        enhanced,
                        size,
                        run.start,
                        run.stop,
                        model,
                        "source" if run.start == 0 else "internal_view",
                    )
            assert all(ev["frame"] in frames for ev in evidence)
            extra = c["scores"]["100ms"]["extra_detected_frames"]
            net_frames = {r["frame"] for r in evidence}
            rescued = [f for f in frames if f not in net_frames]
            # The baseline pose stage can only add non-conflicting events, each on its own source frame.
            prediction = (
                ROOT
                / "data/work"
                / (
                    "hit_promoted_frame12_adaptation"
                    if key == "frame12"
                    else "hit_frame_reviewed_adaptation"
                )
                / "predictions"
                / (tag + ".json")
            )
            if prediction.exists():
                full = read(prediction)
                assert rescued == [e["frame"] for e in full["events"] if e.get("source") == "wrist_flight"]
            for ev in evidence:
                ev["is_tp_100ms"] = ev["frame"] not in extra
                ev["is_tp_50ms"] = ev["frame"] not in c["scores"]["50ms"]["extra_detected_frames"]
            dropped = {ev["frame"] for ev in evidence if ev["dropped_by_edge_semantics"]}
            if dropped:
                filtered = raw.copy()
                filtered[c["stationary_flight_filter"]["rejected_frames"]] = np.nan
                after_pose = []
                for run in multi.main_view_runs(cue["main_view"]):
                    if run.stop - run.start < 3:
                        continue
                    remaining = [
                        dict(frame=ev["frame"] - run.start, time_s=t[ev["frame"]])
                        for ev in evidence
                        if ev["main_or_crop"] == [run.start, run.stop] and ev["frame"] not in dropped
                    ]
                    rescored = hit_wrist.rescue_events(
                        t[run],
                        filtered[run],
                        cue["main_view"][run],
                        {k: arr[run] for k, arr in pose.items()},
                        remaining,
                    )
                    after_pose.extend(e["frame"] + run.start for e in rescored)
                assert after_pose == [f for f in frames if f not in dropped]
            internal = {
                ev["frame"]
                for ev in evidence
                if ev["visible_departure_at_run_start"] and ev["left_boundary"] == "internal_view"
            }
            shifted = sorted([f - 1 if f in internal else f for f in frames if f not in dropped])
            assert len(shifted) == len(set(shifted)) and min(shifted, default=0) >= 0
            result["samples"].append(
                dict(
                    tag=tag,
                    cohort=c["cohort"],
                    kind="whole",
                    model=key,
                    events=evidence,
                    pose_additions=rescued,
                    scores_before=event_scores(c["reference"], frames, t),
                    scores_drop_outside=event_scores(
                        c["reference"], [f for f in frames if f not in dropped], t
                    ),
                    scores_drop_and_map_internal=event_scores(c["reference"], shifted, t),
                )
            )
        for variant, row in by_tag.get(tag, []):
            lo, hi = row["window"]
            input_xy = raw if variant == "raw" else enhanced
            evidence = audit_run(t, input_xy, size, lo, hi, models["frame12"], "crop")
            frames = [ev["frame"] for ev in evidence]
            assert frames == [ev["frame"] for ev in row["events"]]
            assert [ev["peak"] for ev in evidence] == [ev["peak_frame"] for ev in row["events"]]
            refs = row["references"]
            for ms in (50, 100):
                base = event_metrics(t[np.array(refs, dtype=int)], t[np.array(frames, dtype=int)], ms / 1000)
                matched = {j: refs[i] for i, j in base["matches"]}
                for j, ev in enumerate(evidence):
                    ev[f"is_tp_{ms}ms"] = j in matched
                    ev[f"matched_reference_{ms}ms"] = matched.get(j)
            result["samples"].append(
                dict(
                    tag=tag,
                    kind="window_" + variant,
                    model="frame12",
                    window=[lo, hi],
                    events=evidence,
                    scores_before=window_scores(refs, frames, t),
                    scores_drop_outside=window_scores(
                        refs, [ev["frame"] for ev in evidence if not ev["dropped_by_edge_semantics"]], t
                    ),
                )
            )
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    result = collect()
    result["script_lf_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    output = ROOT / "data/work/hit_clamp_audit/report.json.gz"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(
        gzip.compress(json.dumps(result, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    )
    print(output, len(result["samples"]), flush=True)
