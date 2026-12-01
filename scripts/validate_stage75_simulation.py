"""Audit saved structural fits against independent event assignment, DOP853 and camera B."""
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from badminton.flight import DEFAULT_DRAG
from badminton.joint_events import infer_events
from badminton.reconstruct import write_json
from scripts.stage75_simulation import ARMS, CFG, OUT, inputs
from scripts.stage7a_simulation import generate, propagate
from scripts.stage7a_sim_validate import native_projection


def validate_run(record):
    seed, scenario = record["seed"], record["scenario"]
    obs, ref = generate(seed, "net_collision" if scenario == "net_collision" else "clean")
    shift = CFG["clock_origin_shift_s"]
    clock = obs.t+shift
    target = ref.segment < 3
    reference_hits = ref.times[:-1]+shift
    common = np.ones(len(clock), bool)
    positions = {}
    for arm in ARMS:
        xyz = np.array(record["results"][arm]["fit"]["position_m"][1:],float)
        assert xyz.shape == ref.xyz.shape
        valid = np.isfinite(xyz).all(axis=1)
        assert (valid | np.isnan(xyz).all(axis=1)).all()
        positions[arm] = xyz
        common &= valid
    max_delta, max_join = 0., 0.
    for arm in ARMS:
        run = record["results"][arm]
        fit = run["fit"]
        selected_times = np.asarray(fit["selected_event_times_s"])
        distances = abs(reference_hits[:,None] - selected_times[None,:])
        # The large assignment cost first minimizes unmatchable pairs.
        feasible = distances <= CFG["tolerance_s"]+1e-12
        lhs, rhs = linear_sum_assignment(np.where(feasible, distances, 1000.))
        matches = distances[lhs,rhs][feasible[lhs,rhs]]
        metrics = run["events"]
        assert len(matches) == metrics["tp"] and len(selected_times)-len(matches) == metrics["fp"]
        assert len(reference_hits)-len(matches) == metrics["fn"]
        if len(matches):
            np.testing.assert_allclose(np.mean(matches)*1000, metrics["mae_ms"],atol=1e-9)
        xyz = positions[arm]
        seen = np.isfinite(xyz).all(axis=1)
        assert run["post_predicted"] == (seen & ~target).sum()
        for name, mask, camera, label in (("xyz",target,None,ref.xyz),
                    ("held_a",target & obs.hold,obs.camera,obs.uv),("camera_b",target,ref.camera_b,ref.b_uv)):
            for prefix,take in (("",mask),("common_",mask & common)):
                rec = run[prefix+name]
                available = take & seen
                assert rec["target"] == take.sum() and rec["n"] == available.sum()
                points = xyz[available]
                if camera is not None and len(points):
                    points = native_projection(camera,points)
                sse = np.sum((points-label[available])**2) if available.any() else 0.
                np.testing.assert_allclose(sse,rec["sse"],rtol=2e-8,atol=3e-6)
        tau = np.array(fit["contact_times_s"])
        states = np.array(fit.get("launches",[]),float)
        assert np.all(np.diff(tau)>0)
        if arm != "stage7":
            pool = record[arm+"_candidates"]
            for idx,s in zip(fit["selected_indices"],tau,strict=True):
                assert pool[idx]["earliest_s"]-1e-7 <= s <= pool[idx]["latest_s"]+1e-7
            assert not seen.any() or xyz[seen,2].min() >= -1e-6
            assert abs(sum(fit["score_terms"].values())-fit["alternatives"][0]["cost"]) < 1e-7
        for j,st in enumerate(states):
            own = seen & (np.searchsorted(tau,clock,side="right")-1==j)
            if not own.any():
                continue
            stop = max(clock[own][-1]-tau[j], tau[j+1]-tau[j] if j+1<len(tau) else .001)
            path = propagate(st,DEFAULT_DRAG,max(stop,.001))
            max_delta = max(max_delta,float(np.linalg.norm(path(clock[own]-tau[j])[:3].T-xyz[own],axis=1).max()))
            if j+1<len(tau) and fit["segment_status"][j:j+2] == ["ok","ok"]:
                max_join = max(max_join,float(np.linalg.norm(path(tau[j+1]-tau[j])[:3]-states[j+1,:3])))
    assert max_delta < 3e-4 and max_join < 3e-4
    return max_delta, max_join


def summary(cases):
    totals = {}
    for arm in ARMS:
        records = [case["results"][arm] for case in cases]
        tp, fp, fn = [sum(r["events"][key] for r in records) for key in ("tp","fp","fn")]
        row = dict(n=len(cases), tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp) if tp+fp else None,
                   recall=tp/(tp+fn), count_mae=float(np.mean([abs(r["events"]["fp"]-r["events"]["fn"])
                                                                for r in records])),
                   mae_ms=sum((r["events"]["mae_ms"] or 0)*r["events"]["tp"] for r in records)/tp if tp else None,
                   exact=sum(r["exact_structure"] for r in records), complete=sum(r["complete"] for r in records),
                   terminal_correct=sum(r["end_correct"] for r in records),
                   post_predicted=sum(r["post_predicted"] for r in records),
                   post_target=sum(r["post_target"] for r in records), seconds=sum(r["seconds"] for r in records))
        for key in ("xyz","held_a","camera_b","common_xyz","common_held_a","common_camera_b"):
            n, target, sse = [sum(r[key][k] for r in records) for k in ("n","target","sse")]
            row[key] = dict(n=n,target=target,rmse=float(np.sqrt(sse/n)) if n else None)
        totals[arm] = row
    return totals


def main():
    rows = [json.loads(f.read_text()) for f in sorted((OUT/"evaluation").glob("*.json"))]
    planned = {(s,c) for s in CFG["evaluation_seeds"] for c in CFG["scenarios"]}
    assert len(rows)==len(planned) and {(r["seed"],r["scenario"]) for r in rows}==planned
    checks = [validate_run(r) for r in rows]
    # Replace every held-out A coordinate at the public search entry by arbitrary finite
    # values. Also replace legacy hand-assisted fields. Neither may affect the solution.
    seed, condition = CFG["evaluation_seeds"][0], "miss"
    obs, _, bundle, _, candidates, _ = inputs(seed,condition)
    altered = dict(bundle, contacts=[],feet_xy_m=[],terminal={"kind":"net","time_s":1.,"source":"poison"})
    pixels = np.array(bundle["uv"],float)
    pixels[~np.array(bundle["fit_mask"])] = np.array([3.,719.])
    altered["uv"] = pixels
    fit = infer_events(altered,candidates)
    saved = next(r for r in rows if (r["seed"],r["scenario"])==(seed,condition))["results"]["av"]["fit"]
    assert fit["selected_indices"]==saved["selected_indices"] and fit["terminal_kind"]==saved["terminal_kind"]
    for key in ("position_m","contact_times_s"):
        np.testing.assert_allclose(np.asarray(fit[key],float),np.asarray(saved[key],float),equal_nan=True,atol=1e-7)
    totals = summary(rows)
    coverage = {}
    for name in ("seed","visual","av"):
        coverage[name]={k:sum(r["candidates"][name][k] for r in rows)
                        for k in ("tp","fp","fn","reference_count","predicted_count")}
    write_json(OUT/"validation.json",dict(passed=True, cases=len(rows),fit_arms=len(rows)*len(ARMS),
               maximum_DOP853_delta_m=max(x[0] for x in checks),maximum_supported_join_gap_m=max(x[1] for x in checks),
               replaced_heldouts=int(obs.hold.sum()), metrics="Manual-free paired simulation; errors use the count of "
               "finite predictions on a fixed truth/holdout panel. Common is the intersection across all three arms.",
               candidate_coverage=coverage, overall=totals,
               by_scenario={c:summary([r for r in rows if r["scenario"]==c]) for c in CFG["scenarios"]}))


if __name__ == "__main__":
    main()
