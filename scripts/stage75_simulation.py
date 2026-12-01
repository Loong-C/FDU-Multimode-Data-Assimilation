"""Paired fault injection for unknown event counts with an independent 3D reference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.av_rally import propose_acoustic_events
from badminton.event_scores import event_metrics
from badminton.rally_end import infer_end
from badminton.reconstruct import ROOT, write_json
from badminton.reconstruct_rally import finite_values
from badminton.video_hits import detect_hits
from badminton.video_rally import solve_video_bundle
from scripts.stage7a_simulation import generate


CFG = json.loads((ROOT / "configs/stage75/simulation.json").read_text())
OUT = ROOT / "results/stage75/simulation"
ARMS = ("stage7", "visual", "av")


def inputs(seed, condition):
    obs, ref = generate(seed, "net_collision" if condition == "net_collision" else "clean")
    shift = CFG["clock_origin_shift_s"]
    t = np.r_[0., obs.t + shift]
    train = np.r_[True, ~obs.hold]
    pixels = np.vstack(([np.nan, np.nan], obs.uv))
    missing = condition in ("miss", "occlusion", "combined", "no_nomination")
    if condition in ("occlusion", "combined", "no_nomination"):
        lo, hi = CFG["occlusion_s"]
        pixels[(t-shift >= lo) & (t-shift <= hi) & train] = np.nan
    # Replicate each player's noisy foot detector across the native clock. The
    # near player moves smoothly between two locations, not on a true-hit clock.
    feet = np.empty((len(t), 2, 2))
    fraction = np.clip(t / (t[-1]*.70), 0, 1)[:,None]
    for side, ground in enumerate((np.tile(obs.feet[1], (len(t), 1)),
                                   obs.feet[0] + fraction*(obs.feet[2]-obs.feet[0]))):
        feet[:,side] = obs.camera.project(np.column_stack((ground, np.zeros(len(t)))))
    allowed = pixels.copy()
    allowed[~train] = np.nan
    _, generated = detect_hits(t, allowed, feet, np.full((len(t), 2), .8), obs.camera, return_pool=True)
    def sensor(j, center, radius, foot):
        return dict(id=f"r{j}", frame=int(np.argmin(abs(t-center))), time_s=float(center),
                    earliest_s=float(center-radius), latest_s=float(center+radius), source="noisy racket observation",
                    sources=["vision"], confidence=.65, visual_confidence=.65, audio_confidence=0.,
                    feet_xy_m=finite_values(foot), side=int(foot[0] < 0) if np.isfinite(foot).all() else None,
                    baseline=True, evidence={})
    seed_hits = []
    for j, win in enumerate(obs.contacts):
        if missing and j == 1:
            continue
        center = win.time_s + shift
        radius = .06
        if condition in ("clock_shift", "combined") and j == 2:
            center += CFG["offset_injection_s"]
            radius = .14
        seed_hits.append(sensor(j, center, radius, obs.feet[j]))
    if condition in ("false_positive", "combined"):
        seed_hits.append(sensor(3, shift+CFG["false_visual_s"], .07, np.full(2, np.nan)))
    seed_hits.sort(key=lambda c: c["time_s"])
    additions = [dict(c, baseline=False) for c in generated
                 if all(abs(c["time_s"]-s["time_s"]) > .10 for s in seed_hits)]
    if condition == "no_nomination":
        # Controlled upstream detector failure. The search does not receive the censoring mask.
        additions = [c for c in additions if not .45 <= c["time_s"]-shift <= 1.32]
    visual = sorted(seed_hits + additions, key=lambda c: c["time_s"])
    rng = np.random.default_rng([seed, 75])
    peaks = [dict(raw_time_s=float(shift+s+CFG["audio_delay_s"]+rng.normal(0,.012)), confidence=.7,
                  sigma_s=.035) for s in ref.times[:-1]]
    if condition in ("audio_clutter", "combined"):
        peaks += [dict(raw_time_s=shift+s, confidence=.7 if i%2==0 else .09, sigma_s=.035)
                  for i,s in enumerate(CFG["false_acoustic_s"])]
    if condition == "no_nomination":
        peaks = []
    av, delay = propose_acoustic_events(visual, peaks, t)
    end = asdict(infer_end(obs.camera, t, allowed, seed_hits[-1]["time_s"], training=train))
    bundle = dict(source="simulated noisy monocular sensor", camera=obs.camera.to_dict(), times_s=t.tolist(),
                  fit_mask=train.tolist(), view_mask=np.ones(len(t),bool).tolist(), uv=finite_values(allowed),
                  contacts=[{key:c[key] for key in ("time_s","earliest_s","latest_s","source")} for c in seed_hits],
                  feet_xy_m=[s["feet_xy_m"] for s in seed_hits], terminal=end)
    if condition in ("wrong_end", "combined"):
        wrong = dict(kind="ground", time_s=shift+CFG["wrong_terminal_s"], sigma_s=.05,
                     source="spurious independent impact signal")
        bundle.update(terminal=wrong, terminal_candidates=[wrong])
    return obs, ref, bundle, visual, av, delay


def error_pair(difference, mask):
    valid = mask & np.isfinite(difference).all(axis=1)
    sse = float(np.sum(difference[valid]**2))
    return dict(target=int(mask.sum()), n=int(valid.sum()), sse=sse,
                rmse=float(np.sqrt(sse/valid.sum())) if valid.any() else None)


def run(job):
    from badminton.joint_events import infer_events
    seed, condition, scale, development = job
    shift = CFG["clock_origin_shift_s"]
    with threadpool_limits(limits=1):
        obs, ref, bundle, visual, av, delay = inputs(seed, condition)
        expected = ref.times[:-1]+shift
        groups = {"visual": visual, "av": av}
        selected_methods = ("av",) if development else ARMS
        predictions, results = {}, {}
        for arm in selected_methods:
            start = perf_counter()
            fit = (solve_video_bundle(bundle) if arm == "stage7" else
                   infer_events(bundle, groups[arm], config={"complexity_scale": scale}))
            elapsed = perf_counter()-start
            times = fit["contact_times_s"]
            if arm == "stage7" and len(times) != len(bundle["contacts"]):
                # A numerical rejection does not delete the frozen detector's hits.
                times = [s["time_s"] for s in bundle["contacts"]]
            events = event_metrics(expected, times, CFG["tolerance_s"])
            xyz = np.asarray(fit["position_m"], float)[1:]
            predicted = np.isfinite(xyz).all(axis=1)
            image_a = np.full_like(obs.uv,np.nan)
            image_b = np.full_like(obs.uv,np.nan)
            if predicted.any():
                image_a[predicted] = obs.camera.project(xyz[predicted])
                image_b[predicted] = ref.camera_b.project(xyz[predicted])
            airborne = ref.segment < 3
            differences = (xyz-ref.xyz, image_a-obs.uv, image_b-ref.b_uv)
            predictions[arm] = differences
            terminal_time = fit.get("terminal_time_s")
            end_exact = (fit.get("terminal_kind")==obs.terminal and terminal_time is not None
                         and abs(terminal_time-shift-ref.times[-1])<=.10)
            subset = {key:fit[key] for key in ("contact_times_s","selected_indices","terminal_kind","terminal_time_s",
                      "position_m","frame_status","launches","alternatives","segment_status","score_terms",
                      "reliability","full_rally_supported","whole_rally_issues","optimizer_message") if key in fit}
            subset["selected_event_times_s"] = times
            results[arm] = dict(events=events, seconds=elapsed, end_correct=bool(end_exact),
                                exact_structure=events["fp"]==0 and events["fn"]==0,
                                complete=bool(events["fp"]==events["fn"]==0 and end_exact and predicted[airborne].all()),
                                post_predicted=int((predicted & ~airborne).sum()), post_target=int((~airborne).sum()),
                                fit=subset)
        common = np.logical_and.reduce([np.isfinite(v[0]).all(axis=1) for v in predictions.values()])
        for arm, errors in predictions.items():
            for key, diff, mask in zip(("xyz","held_a","camera_b"), errors, (airborne,airborne & obs.hold,airborne)):
                results[arm][key] = error_pair(diff,mask)
                results[arm]["common_"+key] = error_pair(diff,mask & common)
        pools = {name:event_metrics(expected,[c["time_s"] for c in pool],CFG["tolerance_s"])
                 for name,pool in (("seed", [c for c in visual if c["baseline"]]),("visual",visual),("av",av))}
        record = dict(seed=seed, scenario=condition, scale=scale, delay=delay, candidates=pools, results=results)
        if development:
            for arm in results.values():
                arm.pop("fit")
        else:
            record.update(visual_candidates=visual,av_candidates=av)
        return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=3)
    cli.add_argument("--development", action="store_true")
    args=cli.parse_args()
    jobs = ([(CFG["development_seed"],c,s,True) for c in ("miss","audio_clutter","combined")
             for s in CFG["development_scales"]] if args.development else
            [(s,c,1.,False) for s in CFG["evaluation_seeds"] for c in CFG["scenarios"]])
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(run,jobs):
            sub = "development" if args.development else "evaluation"
            folder = OUT/sub
            folder.mkdir(exist_ok=True)
            suffix = f"-{record['scale']:g}" if args.development else ""
            write_json(folder/f"{record['seed']}-{record['scenario']}{suffix}.json",record)
            print(record["seed"],record["scenario"],record["scale"],flush=True)


if __name__ == "__main__":
    main()
