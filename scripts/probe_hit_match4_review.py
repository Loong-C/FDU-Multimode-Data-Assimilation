"""Reproduce the post-exposure Match 4 error analysis from the sealed first-run report."""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from badminton import hit_multimodal as mm, hit_rally_model as rally, hit_wrist as wrist
from badminton.event_scores import event_metrics
from badminton.reconstruct import ROOT, write_json
from badminton.video_players import _detector
from badminton.video_rally import read_shuttle
from scripts.evaluate_hit_native import score_clip
from scripts.probe_hit_multimodal import clips, read, reference
from scripts.stage7_fetch_tracknet import digest
from scripts.stage75_real import text_digest

FIRST_REPORT = ROOT / "results/hit_detection/native-v2-first-unseen-clips.json"
EXPECTED_FIRST_REPORT_LF = "ce02059488a96d44dd7133fe74e0d486af8fe7b854e5a922df416be915d39ffa"


def evidence(args, report, model):
    "Inspect the frozen detector heads, raw pixels and publisher centers for the scored errors."

    def subset_scores(t, xy, view, size):
        heads = {
            k: np.zeros(len(t))
            for k in (
                "p_hit",
                "p_live",
                "p_serve",
                "p_bounce",
                "offset_s",
                "clean_seen",
                "eligible",
                "composite",
            )
        }
        for run in mm.main_view_runs(view):
            h = rally.score_track(t[run], xy[run], size, model)
            for k in h:
                heads[k][run] = h[k]
            heads["composite"][run] = rally.composite_scores(
                h, **{k: model[k] for k in ("bounce_weight", "live_weight", "serve_boost")}
            )
        return heads

    def native(x):
        a = np.asarray(x)
        if a.ndim == 0:
            return float(a) if np.isfinite(a) else None
        return [native(v) for v in a]

    def sheet(tag, ref, targets):
        vid = cv2.VideoCapture(str(ROOT / ref["video"]))
        frames = []
        for target in targets:
            for f in sorted(
                set(max(0, min(ref["decoded_frames"] - 1, target + d)) for d in (-3, -1, 0, 1, 3))
            ):
                vid.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, im = vid.read()
                if not ok:
                    raise ValueError(f"Could not decode source frame {f} for {tag}")
                im = cv2.resize(im, (400, 225))
                cv2.putText(im, f"f{f}", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(im, f"f{f}", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
                frames.append(im)
            while len(frames) % 5:
                frames.append(np.zeros((225, 400, 3), np.uint8))
        vid.release()
        cv2.imwrite(
            str(args.output_dir / f"{tag}.jpg"),
            np.vstack([np.hstack(frames[i : i + 5]) for i in range(0, len(frames), 5)]),
        )

    all_results = {}
    for tag, c in report["clips"].items():
        if not tag.startswith("professional_match4_"):
            continue
        ref = c["reference"]
        pred = c["prediction"]
        sha = ref["video_sha256"]
        cache = args.cache_root / sha
        for path, expected in (
            (ROOT / ref["video"], sha), (cache / "shuttle.csv", pred["shuttle_csv_sha256"]),
            (cache / "shuttle-heatmaps.npz", pred["heatmap_sha256"]),
            (cache / "player_swing_cues.npz", pred["player_cues_sha256"]),
            (ROOT / ref["ball_csv"], ref["ball_csv_sha256"]),
        ):
            if digest(path) != expected:
                raise ValueError(f"Source checksum mismatch: {path}")
        with np.load(cache / "player_swing_cues.npz") as a:
            cue = {k: a[k] for k in a.files}
        with np.load(cache / "wrist_pose.npz") as a:
            pose = {k: a[k] for k in a.files if k != "metadata"}
            if json.loads(str(a["metadata"])) != pred["wrist_pose"]:
                raise ValueError(f"Wrist pose provenance differs from the first run for {tag}")
        t, xy, confidence = read_shuttle(cache / "shuttle.csv")
        view = cue["main_view"].astype(bool)
        size = cue["image_size"]
        manual = np.full_like(xy, np.nan)
        with (ROOT / ref["ball_csv"]).open(encoding="utf-8-sig", newline="") as fh:
            for b in csv.DictReader(fh):
                if int(b["Visibility"]):
                    manual[int(b["Frame"])] = [float(b["X"]), float(b["Y"])]
        enhanced, _, recovered = mm.enhance_shuttle_from_heatmaps(
            t, xy, cache / "shuttle-heatmaps.npz", size, main_view=view
        )
        reach, boost = mm.reach_and_swing_alignment(t, enhanced, cue)
        heads = subset_scores(t, enhanced, view, size)
        raw = subset_scores(t, xy, view, size)
        full = subset_scores(t, enhanced, np.ones_like(view), size)
        oracle = subset_scores(t, manual, view, size)
        sig, sides, _, peaks = wrist.wrist_motion(t, pose)
        gap, dist = wrist.flight_evidence(t, xy, view, pose, sig, sides, np.arange(len(t)))
        eligible = wrist.supported_peaks(peaks, gap, sides, dist)
        accepted = [e["frame"] for e in pred["events"]]
        errors = c["scores"]["100ms"]
        targets = sorted(
            set(
                errors["extra_detected_frames"]
                + errors["missed_point_frames"]
                + [int(np.mean(interval)) for interval in errors["missed_intervals"]]
            )
        )
        sheet(tag, ref, targets)
        rows = {}
        for f in sorted({i for x in targets for i in range(max(0, x - 12), min(len(t), x + 13))}):
            rows[f] = dict(
                view=bool(view[f]),
                raw=native(xy[f]),
                enhanced=native(enhanced[f]),
                manual=native(manual[f]),
                raw_heat=float(confidence[f]),
                recover=bool(recovered[f]),
                heads={k: native(v[f]) for k, v in heads.items()},
                raw_head=native(raw["composite"][f]),
                unsplit_head=native(full["composite"][f]),
                oracle_head=native(oracle["composite"][f]),
                wrist_impulse=native(sides[f]),
                wrist_peaks=f in peaks,
                passes_wrist=f in eligible,
                wrist_quality=native(pose["quality"][f, :, -2:]),
                flight_distance=native(dist[f]),
                tracking_gap_s=float(gap[f]),
                reach=native(reach[f]),
                rgb_swing=native(cue["swing_z"][f]),
                player_conf=native(cue["player_conf"][f]),
                multimodal_boost=native(boost[f]),
            )
        windows = {}
        for f in targets:
            idx = np.arange(max(0, f - 2), min(len(t), f + 3))
            ws = {}
            for name, h in [
                ("frozen", heads),
                ("raw", raw),
                ("unsplit_enhanced", full),
                ("publisher_centers_diagnostic_only", oracle),
            ]:
                best = idx[np.argmax(h["composite"][idx])]
                ws[name] = {
                    "peak_frame": int(best),
                    "peak_score": float(h["composite"][best]),
                    "hit": float(h["p_hit"][best]),
                    "live": float(h["p_live"][best]),
                    "bounce": float(h["p_bounce"][best]),
                    "serve": float(h["p_serve"][best]),
                }
            windows[f] = ws
        r = dict(
            source_sha256=sha,
            camera_exclusions=[[run.start, run.stop - 1] for run in mm.main_view_runs(~view)],
            targets=targets,
            accepted=accepted,
            model_cutoff=float(model["score_cutoff"]),
            windows=windows,
            frames=rows,
        )
        all_results[tag] = r
        print(tag, r["camera_exclusions"], r["model_cutoff"], flush=True)
        for f in targets:
            print(
                f,
                [(k, v["peak_frame"], round(v["peak_score"], 3)) for k, v in windows[f].items()],
                flush=True,
            )
    write_json(
        args.output_dir / "match4_diagnosis.json",
        dict(first_report_sha256=digest(FIRST_REPORT), clips=all_results),
    )


def boundaries(args, report, model):
    "Compare boundary feature and raw-track counterfactuals on three exposed and nine earlier clips."
    old = read(ROOT / "results/hit_detection/wrist-raw-development.json")
    correct = read(ROOT / "configs/hit-events/development-reference-corrections.json")

    def configs(t, raw, enh, size, run, inner_left, inner_right):
        orig_encode = rally.encode_inputs

        def censored_encode(times, features, norm, *, incomplete_future=False):
            f = features.copy()
            if inner_left:
                f[:, 7] = 3.0
                f[:, 6] = 0.0
            if inner_right:
                f[:, 8] = 3.0
                if incomplete_future:
                    for i, width in ((13, 0.12), (15, 0.45), (17, 1.20)):
                        f[times[-1] - times < width, i] = np.nan
                    f[times[-1] - times < 1.20, -3:] = np.nan
            return orig_encode(times, f, norm)

        h = rally.score_track(t[run], enh[run], size, model)
        rawh = rally.score_track(t[run], raw[run], size, model)
        with patch.object(rally, "encode_inputs", side_effect=censored_encode):
            hc = rally.score_track(t[run], enh[run], size, model)
        with patch.object(
            rally, "encode_inputs", side_effect=lambda *args: censored_encode(*args, incomplete_future=True)
        ):
            hf = rally.score_track(t[run], enh[run], size, model)

        def comp(heads):
            return rally.composite_scores(
                heads, **{k: model[k] for k in ("bounce_weight", "live_weight", "serve_boost")}
            )

        s, rs, cs = map(comp, (h, rawh, hc))
        options = {
            "frozen": (s, h),
            "raw_only": (rs, rawh),
            "raw_or_enhanced": (np.maximum(s, rs), h),
            "cut_censor_features": (cs, hc),
            "cut_censor_and_missing_future": (comp(hf), hf),
        }
        outputs = {}
        for name, (score, head) in options.items():
            ev = rally.decode_events(
                t[run], score, head, **{k: model[k] for k in ("score_cutoff", "separation_s", "offset_gain")}
            )
            aligned = rally.align_visual_contacts(t[run], head["clean_seen"], ev)
            outputs[name] = [int(e["frame"] + run.start) for e in aligned]
        return outputs, cs, s, comp(hf)

    sources = []
    for tag, c in report["clips"].items():
        if "match4_" not in tag:
            continue
        ref = c["reference"]
        sources.append((tag, ref, args.cache_root / ref["video_sha256"], []))
    for group, tag, video, _, _ in clips():
        match = video.parent.parent.relative_to(ROOT / "data/raw").as_posix()
        historical = old["folds"][match]["clips"][tag]
        newref = reference(group, tag, correct)[0]
        sources.append((tag, newref, args.historical_cache_root / tag, historical["flight_added"]))
    results = {}
    synthetic = []
    for tag, ref, d, additions in sources:
        t, raw, _ = read_shuttle(d / "shuttle.csv")
        with np.load(d / "player_swing_cues.npz") as z:
            view = z["main_view"].astype(bool)
            size = z["image_size"]
        enh = mm.enhance_shuttle_from_heatmaps(t, raw, d / "shuttle-heatmaps.npz", size, main_view=view)[0]
        options = {}
        diagnostics = {}
        for run in mm.main_view_runs(view):
            if run.stop - run.start < 3:
                continue
            events, cs, s, cfs = configs(t, raw, enh, size, run, run.start > 0, run.stop < len(t))
            for k, fs in events.items():
                options.setdefault(k, []).extend(fs)
            if isinstance(ref, dict):
                for f in (0, 126, 138, 193, 264, 315, 320):
                    if run.start <= f < run.stop:
                        idx = np.arange(max(0, f - 2 - run.start), min(len(s), f + 3 - run.start))
                        diagnostics[f] = [float(s[idx].max()), float(cs[idx].max()), float(cfs[idx].max())]
        out = {}
        for k, fs in options.items():
            if isinstance(ref, dict):
                pred = dict(
                    source_frames=len(t),
                    frame_index_origin=0,
                    fps=ref["fps"],
                    events=[dict(frame=f, time_s=t[f]) for f in fs],
                )
                m = score_clip(ref, pred, t)["scores"]
                out[k] = dict(
                    frames=fs,
                    stats={
                        s: [m[s]["all_confirmed"][i] for i in ("tp", "fp", "fn")] for s in ("50ms", "100ms")
                    },
                )
            else:
                rescued = list(fs)
                # Existing fixed pose additions retain original NMS separation under each variant.
                for f in additions:
                    if all(abs(t[f] - t[j]) >= 0.20 for j in rescued):
                        rescued.append(f)
                rescued.sort()
                stats = {}
                for ms in (50, 100):
                    m = event_metrics(t[ref], t[np.asarray(rescued, int)], ms / 1000)
                    stats[f"{ms}ms"] = [m[i] for i in ("tp", "fp", "fn")]
                out[k] = dict(frames=rescued, stats=stats)
        results[tag] = dict(native=isinstance(ref, dict), arms=out, diagnostics=diagnostics)
        if isinstance(ref, dict):
            continue
        # Artificial camera crop shortly after an existing contact on independent old footage.
        # Choose every fourth reference (including weak ones), no error-triggered sampling.
        for f in ref[::4]:
            if f < 35 or f + 12 >= len(t) or not view[f - 35 : f + 13].all():
                continue
            run = slice(0, f + 9)
            e, cs, s, cfs = configs(t, raw, enh, size, run, False, True)
            synthetic.append(
                dict(
                    tag=tag,
                    frame=f,
                    cut_frame=run.stop,
                    uncensored_detected=bool(any(abs(t[f] - t[j]) <= 0.1 for j in e["frozen"])),
                    censored_detected=bool(any(abs(t[f] - t[j]) <= 0.1 for j in e["cut_censor_features"])),
                    censored_missing_future_detected=bool(
                        any(abs(t[f] - t[j]) <= 0.1 for j in e["cut_censor_and_missing_future"])
                    ),
                    uncensored_score=float(np.max(s[f - 2 : f + 3])),
                    censored_score=float(np.max(cs[f - 2 : f + 3])),
                )
            )
    write_json(
        args.output_dir / "match4_counterfactual_future.json",
        dict(
            clips=results,
            synthetic_cuts=synthetic,
            policy="Post-exposure diagnostic only. All label-free boundary interventions are tested as hypotheses. Older development clips use originally accepted wrist additions.",
        ),
    )
    for cond in (True, False):
        for k in next(iter(results.values()))["arms"]:
            print(
                cond,
                k,
                np.sum(
                    [x["arms"][k]["stats"]["100ms"] for x in results.values() if x["native"] == cond], axis=0
                ),
            )
    print(
        "synthetic",
        len(synthetic),
        sum(x["uncensored_detected"] for x in synthetic),
        sum(x["censored_detected"] for x in synthetic),
    )


def left_edges(args, report, model):
    "Move the start of a clip through the same flight, counting only references inside the new clip."

    def case(t, xy, size, a, b, censored=False):
        orig = rally.encode_inputs

        def adjust(ts, x, norm):
            x = x.copy()
            x[:, 6] = 0
            x[:, 7] = 3
            return orig(ts, x, norm)

        with patch.object(rally, "encode_inputs", side_effect=adjust if censored else orig):
            h = rally.score_track(t[a:b], xy[a:b], size, model)
        s = rally.composite_scores(
            h, **{k: model[k] for k in ("live_weight", "bounce_weight", "serve_boost")}
        )
        e = rally.decode_events(
            t[a:b], s, h, **{k: model[k] for k in ("score_cutoff", "offset_gain", "separation_s")}
        )
        ev = rally.align_visual_contacts(t[a:b], h["clean_seen"], e)
        return dict(
            first_frame=a,
            frames=[k["frame"] + a for k in ev[:2]],
            first_score=float(s[0]),
            first_hit=float(h["p_hit"][0]),
            first_serve=float(h["p_serve"][0]),
            first7=[round(float(v), 4) for v in s[:7]],
        )

    seen = read(ROOT / "configs/hit-events/development-reference-corrections.json")
    rows = []
    examples = {}
    for tag, c in report["clips"].items():
        if "match4_" not in tag:
            continue
        src = c["reference"]
        cache = args.cache_root / src["video_sha256"]
        with np.load(cache / "player_swing_cues.npz") as cue:
            view = cue["main_view"].astype(bool)
            size = cue["image_size"]
        t, raw, _ = read_shuttle(cache / "shuttle.csv")
        xy = mm.enhance_shuttle_from_heatmaps(t, raw, cache / "shuttle-heatmaps.npz", size, main_view=view)[0]
        if tag.endswith("1_15_10"):
            starts = range(0, 23)
            end = 202
        elif tag.endswith("2_05_07"):
            starts = range(308, 324)
            end = len(t)
        else:
            starts = range(0, 8)
            end = len(t)
        examples[tag] = [
            dict(baseline=case(t, xy, size, a, end), censored=case(t, xy, size, a, end, True)) for a in starts
        ]
    for group, tag, _, _, _ in clips():
        cache = args.historical_cache_root / tag
        with np.load(cache / "player_swing_cues.npz") as cue:
            view = cue["main_view"].astype(bool)
            size = cue["image_size"]
        t, raw, _ = read_shuttle(cache / "shuttle.csv")
        xy = mm.enhance_shuttle_from_heatmaps(t, raw, cache / "shuttle-heatmaps.npz", size, main_view=view)[0]
        refs = reference(group, tag, seen)[0]
        for a in range(15, len(t) - 60, 40):
            if not view[a : a + 60].all():
                continue
            ex = case(t, xy, size, a, a + 60)
            ce = case(t, xy, size, a, a + 60, True)
            rows.append(
                dict(
                    tag=tag,
                    first=a,
                    baseline=ex,
                    censored=ce,
                    reference_within_100ms=any(i >= a and t[i] - t[a] <= 0.10000001 for i in refs),
                    ball_seen_initially=bool(np.isfinite(xy[a]).all()),
                )
            )
    write_json(args.output_dir / "match4_left_edge.json", dict(exposed_native=examples, synthetic_dev=rows))
    for tag, ex in examples.items():
        print(
            tag,
            [
                (
                    v["baseline"]["first_frame"],
                    v["baseline"]["frames"][0],
                    v["censored"]["frames"][0],
                    v["baseline"]["first_score"],
                )
                for v in ex
            ],
            flush=True,
        )
    print("artificial starts", len(rows))
    for m in ("baseline", "censored"):
        edge = [v for v in rows if v[m]["frames"][:1] == [v["first"]]]
        print(m, len(edge), sum(v["reference_within_100ms"] for v in edge))


def closeups(args, report, model):
    "Estimate arm motion on every excluded frame in both close-ups; use the public person and pose models."
    net, device = _detector()

    results = {}
    for tag, c in report["clips"].items():
        if not tag.startswith("professional_match4_"):
            continue
        ref = c["reference"]
        cache = args.cache_root / ref["video_sha256"]
        video = ROOT / ref["video"]
        with np.load(cache / "player_swing_cues.npz") as z:
            view = ~z["main_view"].astype(bool)
        if not np.any(view):
            continue
        cap = cv2.VideoCapture(str(video))
        boxes = np.full((len(view), 2, 4), np.nan, np.float32)
        with torch.inference_mode():
            for f in range(len(view)):
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f"Could not decode source frame {f} for {tag}")
                if not view[f]:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                person = net([torch.from_numpy(rgb).permute(2, 0, 1).to(device).float() / 255.0])[0]
                box = person["boxes"].cpu().numpy()
                confidence = person["scores"].cpu().numpy()
                keep = (person["labels"].cpu().numpy() == 1) & (confidence > 0.50)
                if not keep.any():
                    continue
                size = np.maximum(0, box[:, 2:] - box[:, :2])
                j = np.argmax(np.where(keep, np.prod(size, axis=-1) * confidence, 0))
                boxes[f, 0] = box[j]
        cap.release()
        # A fast jump can temporarily lower person confidence. Interpolate at most
        # 160 ms of same-shot boxes before sampling the actual source image.
        known = np.flatnonzero(np.isfinite(boxes[:, 0, 0]))
        interpolated = []
        for a, b in zip(known[:-1], known[1:]):
            if 1 < b - a <= 4 and view[a : b + 1].all():
                for i in range(a + 1, b):
                    boxes[i, 0] = boxes[a, 0] + (boxes[b, 0] - boxes[a, 0]) * (i - a) / (b - a)
                    interpolated.append(i)
        pose = wrist._infer_pose(video, boxes, view, wrist.prepare_weights())
        t = pose["times"]
        np.savez_compressed(args.output_dir / f"{tag}-closeup-pose.npz", boxes=boxes, view=view, **pose)
        signals, sides, _, peaks = wrist.wrist_motion(t, pose)
        records = []
        for f in np.flatnonzero(view):
            records.append(
                dict(
                    frame=int(f),
                    box=bool(np.isfinite(boxes[f, 0]).all()),
                    arm_quality=pose["quality"][f, 0, 4:6].tolist(),
                    impulse=float(sides[f, 0]),
                    peak=f in peaks,
                )
            )
        result = dict(
            single_actor_without_court_side=True,
            source_sha256=digest(video),
            rows=records,
            interpolated_boxes=interpolated,
            peaks=[(int(f), round(float(sides[f, 0]), 3)) for f in peaks],
            box_frames=sum(r["box"] for r in records),
            wrist_observed_frames=sum(max(r["arm_quality"]) > 0.5 for r in records),
        )
        results[tag] = result
        print(tag, result["peaks"], result["box_frames"], result["wrist_observed_frames"], flush=True)
    write_json(args.output_dir / "match4_closeup_interpolated.json", results)


def main():
    studies = {"evidence": evidence, "boundaries": boundaries, "left-edge": left_edges, "closeups": closeups}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=tuple(studies))
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/work/hit_native_v2_development/reproduced"
    )
    parser.add_argument("--cache-root", type=Path, default=ROOT / "data/work/hit_native_v2_frozen")
    parser.add_argument("--historical-cache-root", type=Path, default=ROOT / "data/work/hit_cut_validation")
    args = parser.parse_args()
    if text_digest(FIRST_REPORT) != EXPECTED_FIRST_REPORT_LF:
        raise ValueError("The first-run report differs from the archived source text")
    report = read(FIRST_REPORT)
    model_path = ROOT / report["freeze"]["model"].replace("\\", "/")
    if digest(model_path) != report["freeze"]["model_sha256"]:
        raise ValueError("The temporal model differs from the first-run model")
    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = rally.load_model(model_path, device="cpu")
    studies[args.study](args, report, model)


if __name__ == "__main__":
    main()
