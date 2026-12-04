"""Compare original peak times with a frozen raw-video offset on two new matches."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from badminton.event_scores import event_metrics
from badminton.hit_timing import DEFAULT_CALIBRATION
from badminton.hit_video import predict_video
from badminton.reconstruct import ROOT, write_json
from badminton.video_rally import read_shuttle
from scripts.evaluate_hit_raw import read
from scripts.fetch_tracknetv3 import fetch_members
from scripts.stage75_real import text_digest


CALIBRATION_SHA256 = "b649a58476643d6daa5146230fc3e990230c76f40833b5e9837c0421c781eeeb"


def metrics(ref, events, intervals):
    result = {}
    for ms in (50, 100):
        m = event_metrics(ref, events, ms / 1000)
        result[f"{ms}ms"] = {k: m[k] for k in ("tp", "fp", "fn", "mae_ms", "bias_ms")}
        # Disjoint interval-only contacts do not supply a point-time error. One
        # otherwise unmatched peak may account for each such observed contact.
        used = {j for _, j in m["matches"]}
        found = 0
        for lo, hi in intervals:
            choices = [(max(lo-t, t-hi, 0), j) for j, t in enumerate(events)
                       if j not in used and lo-ms/1000-1e-12 <= t <= hi+ms/1000+1e-12]
            if choices:
                used.add(min(choices)[1])
                found += 1
        result[f"{ms}ms"].update(fp=m["fp"]-found, interval_only_found=found, interval_only_total=len(intervals))
    return result


def summarize(clips, method, tolerance):
    scores = [c[method][tolerance] for c in clips]
    tp, fp, fn = (sum(s[k] for s in scores) for k in ("tp", "fp", "fn"))
    return dict(tp=tp, fp=fp, fn=fn, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                mae_ms=sum((s["mae_ms"] or 0)*s["tp"] for s in scores)/tp if tp else None,
                interval_only_found=sum(s["interval_only_found"] for s in scores),
                interval_only_total=sum(s["interval_only_total"] for s in scores),
                exact_clips=sum(s["fp"] == s["fn"] == 0 and s["interval_only_found"] == s["interval_only_total"]
                                for s in scores))


def evaluate_match(group, manifest, fetch, device):
    clips = {}
    for clip in manifest["clips"]:
        video = ROOT / clip["video"]
        if fetch:
            fetch_members({f"{manifest['archive_prefix']}/video/{video.name}": (video, clip["video_sha256"])})
        cache = ROOT / "data/work/hit_detection" / f"timing_{group}_{video.stem}"
        with TemporaryDirectory() as work:
            result = predict_video(video, Path(work) / "events.json", cache_dir=cache, device=device, timing="visual")
        if result["video_sha256"] != clip["video_sha256"] or result["source_frames"] != clip["decoded_frames"]:
            raise ValueError(f"Wrong source video: {video}")
        times, _, _ = read_shuttle(cache / "shuttle.csv")
        reference = times[[hit["frame"] for hit in clip["contacts"]]]
        intervals = [times[r["range_inclusive"]] for r in clip.get("interval_only_contacts", [])]
        item = dict(events=result["events"], video_sha256=result["video_sha256"],
                    source_frames=len(times), visible_frames=result["visible_shuttle_frames"],
                    model_sha256=result["temporal_model_sha256"], offset_s=result["timing_offset_s"])
        for method, frame_key, time_key in (("peak", "peak_frame", "peak_time_s"), ("visual", "frame", "time_s")):
            events = result["events"]
            if any(times[row[frame_key]] != row[time_key] for row in events):
                raise ValueError("Non-native event timestamp")
            item[method] = metrics(reference, [row[time_key] for row in events], intervals)
            item[method]["reviewed_no_contact_windows"] = [
                dict(kind=w["kind"], start=w["start_frame"], stop=w["end_frame_exclusive"],
                     detections=sum(w["start_frame"] <= e[frame_key] < w["end_frame_exclusive"] for e in events))
                for w in clip["confirmed_no_contact_windows"]
            ]
        clips[clip["id"]] = item
    return clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "results/hit_detection/timing-test.json")
    args = parser.parse_args()
    if text_digest(DEFAULT_CALIBRATION) != CALIBRATION_SHA256:
        raise ValueError("The timing calibration differs from the seal for these two matches")
    groups, summaries = {}, {}
    for group, name in (("test", "timing-test"), ("professional", "timing-test-professional")):
        manifest = read(ROOT / f"configs/hit-events/{name}.json")
        groups[group] = evaluate_match(group, manifest, args.fetch, args.device)
    all_clips = [c for g in groups.values() for c in g.values()]
    for group, clips in [(g, list(v.values())) for g, v in groups.items()] + [("pooled", all_clips)]:
        summaries[group] = {m: {k: summarize(clips, m, k) for k in ("50ms", "100ms")} for m in ("peak", "visual")}
    report = dict(calibration_lf_sha256=CALIBRATION_SHA256, matches=groups, summary=summaries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(summaries)


if __name__ == "__main__":
    main()
