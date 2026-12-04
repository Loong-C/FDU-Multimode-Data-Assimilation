"""Compare temporal models on label-independent cuts of nine opened source clips.

This is a development diagnostic over already extracted observations, not a new
pixel-level evaluation. A reference outside a window never matches its events.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from badminton import hit_multimodal as visual, hit_rally_model as rally
from badminton.event_scores import event_metrics
from badminton.video_rally import read_shuttle
from scripts.probe_hit_multimodal import ROOT, clips, read, reference
from scripts.evaluate_hit_native import code_provenance
from scripts.stage7_fetch_tracknet import digest


def score_window(times, references, events):
    detected = np.array([e["time_s"] for e in events])
    scores = {}
    for ms in (50, 100):
        m = event_metrics(times[references], detected, ms / 1000)
        paired = {j for _, j in m["matches"]}
        extras = [i for i in range(len(events)) if i not in paired]
        near_left = [i for i, e in enumerate(events) if e["time_s"] - times[0] <= .100000001]
        near_right = [i for i, e in enumerate(events) if times[-1] - e["time_s"] <= .100000001]
        scores[str(ms)] = dict(tp=m["tp"], fp=m["fp"], fn=m["fn"],
                               left_tp=len(set(near_left) & paired),
                               left_fp=len(set(near_left) & set(extras)),
                               right_tp=len(set(near_right) & paired),
                               right_fp=len(set(near_right) & set(extras)))
    return scores


def collect(cache_root):
    corrections = read(ROOT / "configs/hit-events/development-reference-corrections.json")
    cases = []
    for group, tag, video, _, expected in clips():
        cache = cache_root / tag
        meta = read(cache / "shuttle.json")
        if digest(video) != expected or meta["cache_key"]["video_sha256"] != expected:
            raise ValueError(f"Changed source: {tag}")
        inputs = {n: digest(cache / n) for n in ("shuttle.csv", "shuttle-heatmaps.npz")}
        if any(inputs[n] != meta["output_sha256"][n] for n in inputs):
            raise ValueError(f"Changed shuttle observations: {tag}")
        cues, cue_sha = visual.read_player_cue_cache(cache, expected)
        times, raw, _ = read_shuttle(cache / "shuttle.csv")
        view = cues["main_view"].astype(bool)
        size = cues["image_size"]
        enhanced = visual.enhance_shuttle_from_heatmaps(
            times, raw, cache / "shuttle-heatmaps.npz", size, main_view=view)[0]
        refs = np.array(reference(group, tag, corrections)[0], dtype=int)
        # Exact same label-independent grid as the earlier left-edge diagnostic.
        windows = [(a, a + 60) for a in range(15, len(times) - 60, 40)
                   if view[a:a + 60].all()]
        cases.append(dict(tag=tag, times=times, raw=raw, enhanced=enhanced,
                          size=size, refs=refs, windows=windows,
                          source=dict(video_sha256=expected, cache_sha256=inputs,
                                      cues_sha256=cue_sha)))
    return cases


def run(models, cache_root, output, threads):
    torch.set_num_threads(threads)
    source = code_provenance()
    cases = collect(cache_root)
    report = dict(
        protocol="Opened nine-clip temporal cut diagnostic. Each 60-frame main-view "
                 "window starts on the fixed grid 15 + 40*k, independent of labels. "
                 "Inputs are full-clip cached observations cut before temporal "
                 "inference; this does not evaluate a fresh pixel tracker at cuts. "
                 "Only references at source frames a <= frame < b are scored. "
                 "No pose rescues or changed reference labels.",
        windows=sum(len(c["windows"]) for c in cases),
        code=source,
        reference_corrections_sha256=digest(ROOT / "configs/hit-events/development-reference-corrections.json"),
        script_lf_sha256=sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        sources={c["tag"]:c["source"] for c in cases}, models={})
    for model_path in models:
        model_hash = digest(model_path)
        model = rally.load_model(model_path, device="cpu")
        result = dict(model=str(model_path), sha256=model_hash, variants={})
        for variant in ("raw", "enhanced"):
            rows = []
            totals = {}
            for case in cases:
                for a, b in case["windows"]:
                    times = case["times"][a:b]
                    refs = case["refs"][(case["refs"] >= a) & (case["refs"] < b)] - a
                    events = rally.detect(times, case[variant][a:b], case["size"],
                                          model=model, timing="visual")
                    scores = score_window(times, refs, events)
                    for ms, values in scores.items():
                        total = totals.setdefault(ms, {k:0 for k in values})
                        for key, value in values.items():
                            total[key] += value
                    rows.append(dict(clip=case["tag"], window=[a,b],
                                     references=(refs + a).tolist(),
                                     events=[dict(e, frame=e["frame"]+a, peak_frame=e["peak_frame"]+a)
                                             for e in events], scores=scores))
            result["variants"][variant] = dict(totals=totals, rows=rows)
            print(model_path.name, variant, totals, flush=True)
        if digest(model_path) != model_hash:
            raise ValueError("Model changed during inference")
        report["models"][model_hash] = result
    if code_provenance() != source:
        raise ValueError("Detector code changed during this diagnostic")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=ROOT / "data/work/hit_cut_validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    run(args.model, args.cache_root, args.output, args.threads)


if __name__ == "__main__":
    main()
