"""Fixed equal-weight four-member diagnostic on opened training clips and BFMD validation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from badminton import hit_multimodal as visual, hit_rally_model as rally, hit_video
from badminton.video_rally import read_shuttle
from scripts import evaluate_hit_bfmd as bfmd, evaluate_hit_native as native, train_hit_rally as train
from scripts import probe_hit_camera_windows as windows
from scripts.hit_training_data import iter_matches
from scripts.probe_hit_weak_visual import ROOT, PRIOR, load_cases
from scripts.stage7_fetch_tracknet import digest
from scripts.train_hit_detector import STRESS_SEED, perturb_track


TEMPORAL_SHA = "ace5bb0b1832271e3ab4f3726fa1a03cd07d894cd3876fcc58245bc4a438b80e"
FRAME_SHA = "e47cc193db24db4fe33c5e75f96bd01ba600ad3236e46dac8eead45e69ca8038"
KEYS = ("score_cutoff", "separation_s", "bounce_weight", "live_weight", "serve_boost", "offset_gain")


def read(p):
    return json.loads(p.read_bytes())


def save(p, data):
    p.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def load_pair(frame_path):
    control = ROOT / "results/hit_detection/rally_hit_promoted.npz"
    if digest(control) != TEMPORAL_SHA or digest(frame_path) != FRAME_SHA:
        raise ValueError("The pinned weight pair changed")
    t, f = (rally.load_model(p, device="cpu") for p in (control, frame_path))
    if not all(np.array_equal(t[k], f[k]) for k in ("center", "scale", "pre_serve_window_s")):
        raise ValueError("Models require different inputs")
    members = t["networks"] + f["networks"]
    if [n.norm_scope for n in members] != ["temporal", "temporal", "frame", "frame"]:
        raise ValueError("Expected two members from each archived ensemble")
    m = {k: t[k] for k in ("center", "scale", "pre_serve_window_s")}
    m["networks"] = members
    policies = {
        name: {k: float(v[k]) for k in KEYS} for name, v in (("temporal_policy", t), ("frame_policy", f))
    }
    return m, policies


def select_policy(model):
    dev = [
        train.pad_missing_context(r, before_s=model["pre_serve_window_s"] + 0.25)
        for r in train.iter_rich_rallies("validation")
    ]
    rng = np.random.default_rng(STRESS_SEED)
    raw_rng = np.random.default_rng(STRESS_SEED + 77)
    groups = [
        dev,
        [dict(r, xy_px=perturb_track(r, rng)) for r in dev],
        [train.augment_raw_domain(r, raw_rng) for r in dev],
    ]
    scored = train.score_validation_groups(groups, model)
    fit = train.evaluate_policy_grid(scored)
    return dict(
        selected=fit,
        matches=sorted({r["match"] for r in dev}),
        rallies=len(dev),
        dev={
            g: train.detailed_dev_metrics(rows, fit) for g, rows in zip(("native", "stress", "raw"), scored)
        },
    )


def native_clips(model, policies):
    results = {k: dict(clips={}, groups={}) for k in policies}
    groups = {k: {} for k in policies}
    for case in load_cases(read(PRIOR)):
        tag = case["tag"]
        ref = case["ref"]
        cache = ROOT / case["cache"]
        meta = read(cache / "shuttle.json")
        if (
            digest(ROOT / ref["video"]) != ref["video_sha256"]
            or meta["cache_key"]["video_sha256"] != ref["video_sha256"]
        ):
            raise ValueError(f"Source changed: {tag}")
        if any(
            meta["output_sha256"][p] != digest(cache / p) for p in ("shuttle.csv", "shuttle-heatmaps.npz")
        ):
            raise ValueError(f"Track changed: {tag}")
        t, raw, _ = read_shuttle(cache / "shuttle.csv")
        cue, cs = visual.read_player_cue_cache(cache, ref["video_sha256"])
        size = cue["image_size"]
        enhanced, _, _, info = visual.enhance_shuttle_from_heatmaps(
            t, raw, cache / "shuttle-heatmaps.npz", size, main_view=cue["main_view"], return_filter_info=True
        )
        raw[np.array(info["rejected_frames"], dtype=int)] = np.nan
        with np.load(cache / "wrist_pose.npz", allow_pickle=False) as posefile:
            ident = json.loads(str(posefile["metadata"]))
            if ident["video_sha256"] != ref["video_sha256"] or ident["player_cues_sha256"] != cs:
                raise ValueError(f"Pose cache changed: {tag}")
            pose = {k: posefile[k] for k in ("times", "xy", "quality", "height")}
        for key, policy in policies.items():
            ev = hit_video._main_view_contacts(
                t, raw, enhanced, size, cue, dict(model, **policy), "visual", pose
            )
            assert all(t[e["frame"]] == e["time_s"] and t[e["peak_frame"]] == e["peak_time_s"] for e in ev)
            pred = dict(frame_index_origin=0, source_frames=len(t), fps=ref["fps"], events=ev)
            scored = native.score_clip(ref, pred, t)
            group = "nine_training" if "original" in case else "six_promoted_training"
            groups[key].setdefault(group, []).append(scored)
            if "original" in case:
                groups[key].setdefault("nine_training_original", []).append(
                    native.score_clip(case["original"], pred, t)
                )
            results[key]["clips"][tag] = dict(
                source_sha256=ref["video_sha256"],
                frames=[e["frame"] for e in ev],
                scores={
                    tol: {
                        k: m[k]
                        for k in (
                            "extra_detected_frames",
                            "missed_point_frames",
                            "missed_intervals",
                            "all_confirmed",
                            "interval_matches",
                        )
                    }
                    for tol, m in scored["scores"].items()
                },
            )
    for k in policies:
        results[k]["groups"] = {g: native.aggregate(rows) for g, rows in groups[k].items()}
    return results


def camera_windows(model, policies):
    cases = windows.collect(ROOT / "data/work/hit_cut_validation")
    result = {k: {} for k in policies}
    for k, pol in policies.items():
        for variant in ("raw", "enhanced"):
            rows = []
            combined = {}
            for c in cases:
                for a, b in c["windows"]:
                    t = c["times"][a:b]
                    refs = c["refs"][(c["refs"] >= a) & (c["refs"] < b)] - a
                    ev = rally.detect(
                        t, c[variant][a:b], c["size"], model=dict(model, **pol), timing="visual"
                    )
                    scores = windows.score_window(t, refs, ev)
                    for tol, mm in scores.items():
                        total = combined.setdefault(tol, {name: 0 for name in mm})
                        for n, val in mm.items():
                            total[n] += val
                    rows.append(
                        dict(
                            tag=c["tag"],
                            window=[a, b],
                            source_frames=[e["frame"] + a for e in ev],
                            references=(refs + a).tolist(),
                            scores=scores,
                        )
                    )
            if len(rows) != 102:
                raise ValueError("Expected the previously opened 102 windows")
            result[k][variant] = dict(totals=combined, rows=rows)
    return result


def cursored_detector(h, t, pol):
    scores = rally.composite_scores(h, **{k: pol[k] for k in ("serve_boost", "live_weight", "bounce_weight")})
    return rally.decode_events(
        t, scores, h, **{k: pol[k] for k in ("score_cutoff", "separation_s", "offset_gain")}
    )


def full_clock(model, policies):
    result = {k: dict(matches=[]) for k in policies}
    for match in iter_matches("validation"):
        t = (np.arange(len(match["xy_px"])) + match["source_start_frame"]) / match["fps"]
        h = rally.score_track(t, match["xy_px"], match["image_size"], model)
        for label, p in policies.items():

            def decoded(tt, xy, size, model):
                assert np.array_equal(tt, t)
                ev = cursored_detector(h, t, p)
                assert all(
                    t[e["frame"]] == e["time_s"] and t[e["peak_frame"]] == e["peak_time_s"] for e in ev
                )
                return ev

            result[label]["matches"].append(bfmd.score_match(match, model, detector=decoded))
    for v in result.values():
        for what in ("metrics", "global_with_outside"):
            v[what] = {
                tol: bfmd.summarize([m[what][tol] for m in v["matches"]], 30.0) for tol in ("50ms", "100ms")
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("select", "native", "windows", "full"), required=True)
    p.add_argument(
        "--frame-model",
        type=Path,
        default=ROOT / "data/work/hit_promoted_frame_adaptation/rally_hit_promoted_frame.npz",
    )
    p.add_argument("--output-dir", type=Path, default=ROOT / "data/work/hit_mixed_norm")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model, policies = load_pair(args.frame_model)
    report = dict(
        temporal_sha256=TEMPORAL_SHA,
        frame_sha256=FRAME_SHA,
        input_center_scale_pre_serve_identical=True,
        scope="Fixed four-member mean of pre-activation logits and raw offset, no serialized mixed archive. "
        "Only opened training clips and the original two BFMD validation matches.",
        member_scopes=[n.norm_scope for n in model["networks"]],
        member_coefficients=[0.25] * 4,
        script_lf_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    )
    sealed = args.output_dir / "policies.json"
    if args.stage == "select":
        fit = select_policy(model)
        policies["validation_policy"] = {k: fit["selected"][k] for k in KEYS}
        save(sealed, dict(report, policies=policies, validation_grid=fit))
    else:
        choice = read(sealed)
        assert choice["frame_sha256"] == FRAME_SHA and choice["temporal_sha256"] == TEMPORAL_SHA
        assert all(choice["policies"][k] == v for k, v in policies.items())
        policies = choice["policies"]
        out = {"native": native_clips, "windows": camera_windows, "full": full_clock}[args.stage](
            model, policies
        )
        save(
            args.output_dir / (args.stage + ".json"),
            dict(report, policies=policies, results=out, validation_policy_report_sha256=digest(sealed)),
        )
    print(args.stage, policies, flush=True)


if __name__ == "__main__":
    main()
