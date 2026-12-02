"""Opened-data inspection of direct serve boost, live fallback, offsets and raw negative supervision."""

import json
import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from badminton import hit_rally_model as rally, hit_multimodal as multi, hit_wrist as wrist
from badminton.video_rally import read_shuttle
from scripts import evaluate_hit_bfmd as bfmd, evaluate_hit_native as native
from scripts.hit_training_data import iter_matches
from scripts.stage7_fetch_tracknet import digest
from scripts.train_hit_rally import build_sequence_targets
from scripts.probe_hit_weak_visual import load_cases, PRIOR

WORK = ROOT / "data/work/hit_promoted_frame_adaptation"
MODEL_SHA = "e47cc193db24db4fe33c5e75f96bd01ba600ad3236e46dac8eead45e69ca8038"
PARENT_SHA = "6c77beb994cc273145c2cbc872846a7e3fa5b29b6afa8c5c2cc2650181c4fed4"
MODES = ("full", "no_direct_serve_boost", "no_serve_in_composite", "zero_offset")


def read(p):
    return json.loads(p.read_bytes())


def compact(x):
    return {
        k: {
            j: v[j]
            for j in ("all_confirmed", "missed_point_frames", "missed_intervals", "extra_detected_frames")
        }
        for k, v in x["scores"].items()
    }


def decode(t, raw, view, pose, h, m, mode):
    h_comp = dict(h, p_serve=np.zeros(len(t))) if mode == "no_serve_in_composite" else h
    scores = rally.composite_scores(
        h_comp,
        bounce_weight=float(m["bounce_weight"]),
        live_weight=float(m["live_weight"]),
        serve_boost=(
            0.0 if mode in ("no_direct_serve_boost", "no_serve_in_composite") else float(m["serve_boost"])
        ),
    )
    decoded = rally.decode_events(
        t,
        scores,
        h,
        score_cutoff=float(m["score_cutoff"]),
        separation_s=float(m["separation_s"]),
        offset_gain=0.0 if mode == "zero_offset" else float(m["offset_gain"]),
    )
    aligned = rally.align_visual_contacts(t, h["clean_seen"], decoded)
    final = wrist.rescue_events(t, raw, view, pose, aligned, network_hit_scores=h["p_hit"])
    return scores, decoded, final


def point_row(f, h, other, m, raw, t, supervised, y, teacher_hit):
    ph, ps, pb, pl = [float(h[k][f]) for k in ("p_hit", "p_serve", "p_bounce", "p_live")]
    visible = np.flatnonzero(np.isfinite(raw).all(1))
    left = visible[visible < f]
    right = visible[visible > f]
    return dict(
        p_hit=ph,
        p_serve=ps,
        p_bounce=pb,
        p_live=pl,
        teacher_heads={k: float(other[k][f]) for k in ("p_hit", "p_serve", "p_bounce", "p_live")},
        eligible=bool(h["eligible"][f]),
        raw_seen=bool(np.isfinite(raw[f]).all()),
        network_clean_seen=bool(h["clean_seen"][f]),
        previous_raw_s=float(t[f] - t[left[-1]]) if len(left) else None,
        following_raw_s=float(t[right[0]] - t[f]) if len(right) else None,
        offset_s=float(h["offset_s"][f]),
        loss_mask=bool(supervised[f]),
        teacher_eligible=bool(other["eligible"][f]),
        hit_target=float(y[f, 0]),
        teacher_p_hit_target_used=False,
        teacher_visual_departure_frames=teacher_hit.tolist(),
        hit_logit=float(np.log(ph / (1 - ph))) if 0 < ph < 1 else None,
        direct_serve_boost=float(m["serve_boost"]) * ps * (1 + max(0, 0.5 - ph)),
        bounce_penalty=-float(m["bounce_weight"]) * pb / max(1.0 - pb, 0.15),
        live_log_weight=float(m["live_weight"]) * float(np.log(np.clip(max(pl, ps), 0.03, 1))),
        serve_live_advantage=float(m["live_weight"])
        * float(np.log(np.clip(max(pl, ps), 0.03, 1) / np.clip(pl, 0.03, 1))),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output", type=Path, default=ROOT / "results/hit_detection/promoted-frame-serve-ablation.json"
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    frame_path = WORK / "rally_hit_promoted_frame.npz"
    parent = ROOT / "results/hit_detection/rally_hit_raw.npz"
    if not frame_path.is_file():
        frame_path = ROOT / "results/hit_detection" / frame_path.name
    assert digest(frame_path) == MODEL_SHA and digest(parent) == PARENT_SHA
    model = rally.load_model(frame_path)
    teacher = rally.load_model(parent)
    meta = read(frame_path.with_suffix(".validation.json"))
    reference = read(PRIOR)
    frozen_caches = read(ROOT / "results/hit_detection/weak-visual-development.json")["clips"]
    old = {r["id"]: r for r in meta["raw_training_sources"]}
    opened = {r["id"]: r for r in meta["opened_raw_training_sources"]["clips"]}
    result = dict(
        model_sha256=MODEL_SHA,
        parent_sha256=PARENT_SHA,
        script_lf_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        paired_control="Unchanged checkpoint, threshold, NMS and raw observations. All accepted events and wrists rerun.",
        notes="Teacher heads shown are from unperturbed enhanced inputs: full clips with original references for the older nine, individual camera runs for the promoted six. Hit target uses visual-to-departure inversion; serve, bounce and live are soft teacher targets. All 15 are opened training data.",
        clips={},
        groups={},
    )
    groups = {m: {} for m in MODES}
    all_arrays = {}
    for case in load_cases(reference):
        tag = case["tag"]
        ref = case["ref"]
        cache = ROOT / case["cache"]
        known = frozen_caches[tag]["cache_sha256"]
        assert known["video"] == ref["video_sha256"] and digest(cache / "shuttle.csv") == known["shuttle.csv"]
        cues, csha = multi.read_player_cue_cache(cache, ref["video_sha256"])
        assert (
            csha == known["cues"] and digest(cache / "shuttle-heatmaps.npz") == known["shuttle-heatmaps.npz"]
        )
        assert digest(cache / "wrist_pose.npz") == known["pose"]
        t, raw, _ = read_shuttle(cache / "shuttle.csv")
        size = cues["image_size"]
        view = cues["main_view"]
        enhanced, _, _, filtering = multi.enhance_shuttle_from_heatmaps(
            t, raw, cache / "shuttle-heatmaps.npz", size, main_view=view, return_filter_info=True
        )
        raw[np.array(filtering["rejected_frames"], dtype=int)] = np.nan
        with np.load(cache / "wrist_pose.npz") as z:
            pose = {k: z[k] for k in ("xy", "quality", "times", "height")}
        events = {mode: [] for mode in MODES}
        head_rows = {}
        accepted = []
        loss = np.ones(len(t), bool)
        if tag in old:
            loss[old[tag]["excluded_loss_frames"]] = False
        else:
            loss[opened[tag]["unsupervised_source_frames"]] = False
        refs = np.array([x["frame"] for x in ref["contacts"]], int)
        original_refs = np.array([x["frame"] for x in case.get("original", ref)["contacts"]], int)
        all_arrays[tag + "__times"] = t
        all_arrays[tag + "__training_loss_mask"] = loss
        if tag in old:
            teacher_full = rally.score_track(t, enhanced, size, teacher)
            next_full = np.minimum(original_refs + 1, len(t) - 1)
            full_targets = np.where(
                teacher_full["clean_seen"][next_full] | teacher_full["clean_seen"][original_refs],
                next_full,
                original_refs,
            )
            complete_y = build_sequence_targets(t, t[full_targets], np.empty(0))
        for s in multi.main_view_runs(view):
            tt = t[s]
            local_raw = raw[s]
            local_pose = {k: v[s] for k, v in pose.items()}
            if len(tt) < 3:
                continue
            h = rally.score_track(tt, enhanced[s], size, model)
            other = (
                {k: v[s] for k, v in teacher_full.items()}
                if tag in old
                else rally.score_track(tt, enhanced[s], size, teacher)
            )
            local = refs[(refs >= s.start) & (refs < s.stop)] - s.start
            departure = np.minimum(local + 1, len(tt) - 1)
            target = np.where(other["clean_seen"][departure] | other["clean_seen"][local], departure, local)
            y = complete_y[s] if tag in old else build_sequence_targets(tt, tt[target], np.empty(0))
            train_target = full_targets if tag in old else target + s.start
            for family, series in (("student", h), ("teacher", other)):
                for name, values in series.items():
                    item = all_arrays.setdefault(tag + "__" + family + "__" + name, np.full(len(t), np.nan))
                    item[s] = values
            scores = {}
            peaks = {}
            for mode in MODES:
                ss, dec, final = decode(tt, local_raw, view[s], local_pose, h, model, mode)
                scores[mode] = ss
                peaks[mode] = {e["peak_frame"]: e["frame"] for e in dec}
                events[mode] += [
                    dict(e, frame=e["frame"] + s.start, peak_frame=e["peak_frame"] + s.start) for e in final
                ]
            # Attach heads to every detected event, every first-known point and every unmatched point.
            targets = set(e["peak_frame"] - s.start for e in events["full"] if s.start <= e["frame"] < s.stop)
            for f in local:
                cand = np.flatnonzero(np.abs(tt - tt[f]) <= 0.12001)
                targets.add(int(cand[np.argmax(scores["full"][cand])]))
            for f in sorted(targets):
                detail = point_row(f, h, other, model, local_raw, tt, loss[s], y, train_target)
                detail.update(
                    frame=int(f + s.start),
                    run=[s.start, s.stop],
                    composite={mode: float(ss[f]) for mode, ss in scores.items()},
                    decoded={mode: (ps[f] + s.start if f in ps else None) for mode, ps in peaks.items()},
                )
                head_rows[int(f + s.start)] = detail
            for ev in events["full"]:
                if s.start <= ev["frame"] < s.stop:
                    accepted.append(
                        dict(frame=ev["frame"], peak=ev["peak_frame"], source=ev.get("source", "network"))
                    )
        official_file = WORK / "predictions" / (tag + ".json")
        if official_file.is_file():
            assert [e["frame"] for e in events["full"]] == [e["frame"] for e in read(official_file)["events"]]
        clip = dict(ref_points=refs.tolist(), heads=list(head_rows.values()), accepted=accepted, variants={})
        for mode, es in events.items():
            pred = dict(
                frame_index_origin=0, source_frames=len(t), fps=ref["fps"], events=es, event_count=len(es)
            )
            scored = native.score_clip(ref, pred, t)
            group = "nine_training" if "original" in case else "six_promoted_training"
            groups[mode].setdefault(group, []).append(scored)
            clip["variants"][mode] = dict(frames=[e["frame"] for e in es], scores=compact(scored))
            if mode == "full":
                clip["first_point"] = next(
                    (
                        r
                        for r in scored["scores"]["100ms"]["point_matches"]
                        if r["reference_frame"] == refs[0]
                    ),
                    None,
                )
        result["clips"][tag] = clip
    result["groups"] = {
        m: {
            k: {tol: q["all_confirmed"] for tol, q in native.aggregate(rows).items()} for k, rows in g.items()
        }
        for m, g in groups.items()
    }
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WORK / "serve-diagnostic-full-heads.npz", **all_arrays)
    print("15 clips", result["groups"], flush=True)
    # Score the requested fixed-policy direct-boost ablation on whole BFMD validation clocks.
    baseline = []
    no_boost_all = []
    no_boost = dict(model, serve_boost=0.0)
    for match in iter_matches("validation"):
        baseline.append(bfmd.score_match(match, model, detector=rally.detect))
        no_boost_all.append(bfmd.score_match(match, no_boost, detector=rally.detect))
    result["bfmd_validation"] = dict(
        full={
            k: bfmd.summarize([r["global_with_outside"][k] for r in baseline], 30) for k in ("50ms", "100ms")
        },
        no_direct_boost={
            k: bfmd.summarize([r["global_with_outside"][k] for r in no_boost_all], 30)
            for k in ("50ms", "100ms")
        },
        within_rallies_no_direct_boost={
            k: bfmd.summarize([r["metrics"][k] for r in no_boost_all], 30) for k in ("50ms", "100ms")
        },
    )
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("BFMD validation", result["bfmd_validation"], flush=True)


if __name__ == "__main__":
    main()
