"""Compare native-clock detector modes on nine previously reviewed development clips."""

import argparse
from hashlib import sha256
import inspect
import json
from pathlib import Path

import numpy as np
import torch

import badminton
from badminton.event_scores import event_metrics
from badminton.audio_hits import detect_audio
from badminton.video_rally import read_shuttle
from badminton.video_players import prepare_weights
from badminton.video_shuttle import detect_shuttle
from badminton.video_hits import detect_hits
from scripts.fetch_tracknetv3 import MATCH4
from scripts.prepare_stage1 import build_events
from scripts.stage7_fetch_tracknet import digest


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "results/hit_detection/rally_hit_v2.npz"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clips():
    for tag in read(ROOT / "configs/fuzhou2019.json")["rallies"]:
        yield ("fuzhou", tag, ROOT / f"data/raw/tracknetv3/Professional/match4/video/{tag}.mp4",
               ROOT / f"data/work/hit_v2_probe/fz_{tag}", MATCH4[tag][0])
    match1 = read(ROOT / "configs/stage75/real.json")["rallies"]
    for tag in ("match1_1_01_00", "match1_1_02_00"):
        origin = match1[tag]
        cache = ROOT / origin["cache"] / "shuttle"
        # Use the sealed, previously published source identity.
        sha = read(ROOT / f"results/stage75/real/observations/{tag}-deployment.json")["video_sha256"]
        yield "match1", tag, ROOT / origin["movie"], cache, sha
    origins = read(ROOT / "results/stage7b/shuttle/validation.json")["rallies"]
    for tag in ("fuzhou_3_02_00", "fuzhou_3_07_05", "bangkok_1_02_00", "bangkok_1_05_02"):
        city, stem = tag.split("_", 1)
        match = "tracknetv3/Professional/match4" if city == "fuzhou" else "monotrack/TrackNetV2/Test/match3"
        yield ("stage7b", tag, ROOT / f"data/raw/{match}/video/{stem}.mp4",
               ROOT / f"data/work/stage7/auto/{tag}/shuttle", origins[tag]["video_sha256"])


def _source_reference(group, tag):
    if group == "fuzhou":
        spec = read(ROOT / "configs/fuzhou2019.json")
        labels = build_events(spec["match"], tag, spec["rallies"][tag],
                              ROOT / "data/raw/shuttleset" / f"set{tag[0]}.csv", spec["fps"])
        return [r["frame_index"] for r in labels], spec["fps"]
    if group == "match1":
        label = read(ROOT / "configs/stage75/real-reference.json")[tag]
        return label["hit_frames"], label["fps"]
    if tag == "bangkok_1_05_02":
        label = read(ROOT / "configs/stage7/video-extra-reference.json")
        return label["hit_frames"], label["fps"]
    label = read(ROOT / "configs/stage7/real_events.json")[tag]
    frames = label["reference_hit_frames"] if tag.startswith("fuzhou") else label["contact_frames"]
    return [f for f in frames if f is not None], label["fps"]


def reference(group, tag, corrections=None):
    frames, fps = _source_reference(group, tag)
    frames = list(frames)
    for change in (corrections or {}).get("corrections", []):
        if change["clip"] != tag:
            continue
        original = change["original_frame"]
        if original is not None:
            frames.remove(original)
        frames.append(change["reviewed_frame"])
    return sorted(frames), fps


def score(frames, fps, events):
    detected = [ev["time_s"] for ev in events]
    result = {}
    for tolerance in (100, 50):
        m = event_metrics(np.array(frames) / fps, detected, tolerance / 1000)
        paired_ref = {i for i, _ in m["matches"]}
        paired_det = {j for _, j in m["matches"]}
        result[f"{tolerance}ms"] = dict(
            tp=m["tp"], fp=m["fp"], fn=m["fn"], mae_ms=m["mae_ms"],
            missed=[f for i, f in enumerate(frames) if i not in paired_ref],
            extra=[ev["frame"] for j, ev in enumerate(events) if j not in paired_det],
        )
    return result


def evaluate(visual, rally, item, model, corrections=None):
    group, tag, video, cache, expected_sha = item
    if digest(video) != expected_sha:
        raise ValueError(f"Unexpected source video for {tag}")
    for change in (corrections or {}).get("corrections", []):
        if change["clip"] == tag and change["source_sha256"] != expected_sha:
            raise ValueError(f"Reviewed reference belongs to a different video for {tag}")
    try:
        meta = read(cache / "shuttle.json")
        for name in ("shuttle.csv", "shuttle-heatmaps.npz"):
            if digest(cache / name) != meta["output_sha256"][name]:
                raise ValueError(f"Unexpected cached detector output in {cache / name}")
    except (FileNotFoundError, PermissionError):
        cache = ROOT / f"data/work/hit_v2_probe/{tag}/shuttle"
        meta = detect_shuttle(video, cache)
    if meta["cache_key"]["video_sha256"] != expected_sha:
        raise ValueError(f"Unexpected cached video identity for {tag}")
    # Keep generated cue files separate from the immutable Stage 7 / Stage 7.5 inputs.
    cue_cache = cache if group == "fuzhou" else ROOT / f"data/work/hit_v2_probe/{tag}"
    cues = visual.extract_player_and_swing_cues(video, cache_dir=cue_cache)
    t, xy, _ = read_shuttle(cache / "shuttle.csv")
    if len(t) != meta["frames"] or len(cues["main_view"]) != len(t):
        raise ValueError(f"Unexpected decoded frame count for {tag}")
    size = cues["image_size"]
    enhanced, _, recovered = visual.enhance_shuttle_from_heatmaps(
        t, xy, cache / "shuttle-heatmaps.npz", size, main_view=cues["main_view"])
    reach, boost = visual.reach_and_swing_alignment(t, enhanced, cues)
    predictions = {
        "track": rally.detect(t, xy, size, model=model, timing="visual"),
        "enhanced": rally.detect(t, enhanced, size, model=model, timing="visual"),
        "boost": rally.detect(t, enhanced, size, model=model, timing="visual", extra_boost=boost),
    }
    base = rally.detect(t, enhanced, size, model=model, timing="bfmd", extra_boost=boost)
    clean = rally.score_track(t, enhanced, size, model)["clean_seen"]
    if "min_swing_z" in inspect.signature(rally.align_visual_contacts).parameters:
        for threshold in (0.65, 1.0):
            predictions[f"single_side_{threshold:.2f}"] = rally.align_visual_contacts(
                t, clean, base, swing_z=cues["swing_z"], reach=reach, min_swing_z=threshold)
    else:
        predictions["both_sides"] = rally.align_visual_contacts(t, clean, base, swing_z=cues["swing_z"])
    signals = {}
    if group == "fuzhou":
        boxes = cues["boxes_px"]
        feet = np.stack(((boxes[:, :, 0] + boxes[:, :, 2]) / 2, boxes[:, :, 3]), axis=-1)
        hits, pool = detect_hits(t, enhanced, feet, cues["player_conf"], image_size=tuple(size),
                                 main_view=cues["main_view"], return_pool=True)
        audio = detect_audio(video)
        signals = dict(audio_status=audio["status"], audio_candidates=len(audio["candidates"]),
                       visual_candidates=[dict(frame=p["frame"], score=p["confidence"],
                                               sources=p["sources"]) for p in pool])
    # The reviewed contact times enter scoring only after every candidate sequence is fixed.
    frames, fps = reference(group, tag, corrections)
    return dict(source_sha256=expected_sha, cache_sha256=meta["output_sha256"], diagnostics=signals,
                cue_sha256=digest(cue_cache / "player_swing_cues.npz"),
                recovered_frames=np.flatnonzero(recovered).tolist(),
                modes={k: score(frames, fps, events) for k, events in predictions.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--implementation-root", type=Path, default=ROOT,
                        help="Git checkout or archive with the badminton package to evaluate")
    parser.add_argument("--groups", nargs="+", choices=("fuzhou", "match1", "stage7b"),
                        default=("fuzhou", "match1", "stage7b"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-corrections", type=Path,
                        help="Optional reviewed development reference overlay for supplementary scores")
    args = parser.parse_args()
    package = args.implementation_root.resolve() / "badminton"
    badminton.__path__.insert(0, str(package))
    from badminton import hit_multimodal as visual, hit_rally_model as rally

    torch.set_num_threads(min(2, torch.get_num_threads()))
    prepare_weights()
    model = rally.load_model(args.model)
    files = ("hit_multimodal.py", "hit_rally_model.py", "hit_kinematics.py")
    code = {f: sha256((package / f).read_text(encoding="utf-8").encode()).hexdigest() for f in files}
    report = dict(model_sha256=digest(args.model), code_lf_sha256=code, clips={})
    corrections = read(args.reference_corrections) if args.reference_corrections else None
    if corrections is not None:
        report["reference_corrections_sha256"] = digest(args.reference_corrections)
        report["reference_review_scope"] = corrections["scope"]
    for item in clips():
        group, tag = item[:2]
        if group not in args.groups:
            continue
        record = evaluate(visual, rally, item, model, corrections)
        report["clips"].setdefault(group, {})[tag] = record
        for method, rows in record["modes"].items():
            print(tag, method, *(tuple(m[k] for k in ("tp", "fp", "fn")) for m in rows.values()), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("Report SHA-256", digest(args.output))


if __name__ == "__main__":
    main()
