"""Audit published Stage 6.5 scores, denominators and posterior draws against source pixels."""

import csv
from collections import defaultdict
from functools import lru_cache
import json

import cv2
import numpy as np
from scipy.integrate import solve_ivp

from badminton.camera import Camera
from badminton.posterior_sampling import _diagnostics
from badminton.reconstruct import ROOT, write_json
from scripts.stage65_simulation import CONFIG, make_case
from scripts.stage65_uncertainty import example
from scripts.validate_stage4 import project


OUT = ROOT / "results/stage65"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def independent_positions(theta, t):
    def rhs(_, state):
        velocity = state[3:]
        return np.r_[velocity, -.217*np.linalg.norm(velocity)*velocity - [0., 0., 9.81]]
    result = solve_ivp(rhs, (0., t[-1]), theta, t_eval=t, method="DOP853", rtol=1e-11, atol=1e-12)
    if not result.success:
        raise AssertionError(result.message)
    return result.y[:3].T


def audit_simulation():
    cases = lru_cache(maxsize=100)(make_case)
    rows = read_csv(OUT / "simulation/fits.csv")
    keys = [(r["shot"], r["scenario"], int(r["seed"]), r["variant"]) for r in rows]
    expected = {(shot, cond, seed, variant) for shot in CONFIG["shots"] for cond in CONFIG["scenarios"]
                for seed in CONFIG["replicates"] for variant in
                CONFIG["models"] + (["combined_quality"] if cond in ("quality", "mixed") else [])}
    assert set(keys) == expected and len(keys) == len(expected)
    worst = np.zeros(3)
    aggregates = defaultdict(list)
    failed = {(r["shot"],r["scenario"],r["seed"]) for r in rows if r["error"]}
    for row, (shot, scenario, seed, _) in zip(rows, keys):
        c = cases(shot, scenario, seed)
        assert (int(row["n_grid"]), int(row["n_hold"])) == (len(c.xyz), c.hold.sum())
        if row["error"]:
            assert not row["params"] and not row["xyz_sse"]
            continue
        p = independent_positions(np.fromstring(row["params"], sep=" "), c.obs.times_s)
        errors = [project(c.camera, p[c.hold])-c.obs.uv[c.hold], project(c.camera_b, p)-c.uv_b, p-c.xyz]
        observed = np.array([np.sqrt(np.sum(e**2)/len(e)) for e in errors])
        exported = [np.sqrt(float(row[k])/len(e)) for k, e in zip(("a_sse", "b_sse", "xyz_sse"), errors)]
        worst = np.maximum(worst, abs(observed-exported))
        if (shot,scenario,str(seed)) not in failed:
            aggregates[scenario,row["variant"]].append([(np.sum(e**2),len(e)) for e in errors])
    assert np.all(worst < [2e-3, 2e-3, 1e-5])
    for row in read_csv(OUT / "simulation/summary.csv"):
        subset = [r for r in rows if (r["scenario"],r["variant"]) == (row["scenario"],row["variant"])]
        group = aggregates[row["scenario"],row["variant"]]
        assert [int(row[k]) for k in ("attempted","failed","common_scored")] == [
            len(subset), sum(bool(r["error"]) for r in subset), len(group)]
        if group:
            totals = np.sum(group,axis=0)
            np.testing.assert_allclose(np.sqrt(totals[:,0]/totals[:,1]),
                         [float(row[k]) for k in ("a_holdout_px","b_px","xyz_m")], atol=2e-5)
    return dict(fits_checked=len(rows), failures=sum(bool(r["error"]) for r in rows),
                max_rmse_discrepancy_a_px_b_px_xyz_m=worst.tolist())


def audit_broadcast(directory, protocol):
    rows = read_csv(directory / "shots.csv")
    events = {r["shot_id"]:r for r in read_json(directory / "events.json")}
    summary = read_json(directory / "summary.json")["splits"]
    config = read_json(ROOT / "configs/stage65/broadcast.json") | read_json(protocol)
    frames = defaultdict(list)
    for p in read_csv(directory / "predictions.csv"):
        frames[p["shot_id"], p["variant"]].append(p)
    cameras = read_json(ROOT / "results/stage6/cameras.json")["cameras"]
    cameras.update({k:r["camera"] for k,r in read_json(directory / "camera-checks.json").items()})
    sources = {}
    for rally in cameras:
        path = ROOT / "data/raw/tracknetv3/Professional/match4/csv" / (rally + "_ball.csv")
        sources[rally] = {int(r["Frame"]):r for r in read_csv(path)}
    attempted = [(r["shot_id"], r["variant"]) for r in rows]
    assert len(attempted) == len(set(attempted))
    assert set(attempted) == {(k, v) for k in events for v in config["variants"]}
    worst = 0.
    by_method = defaultdict(dict)
    audited = {}
    for r in rows:
        key, method, rally = r["shot_id"], r["variant"], r["rally_id"]
        first, last = int(r["first_frame"]), int(r["stop_frame_exclusive"])
        ids = np.arange(first, last)
        source = sources[rally]
        observed = np.array([int(source.get(i, {}).get("Visibility", 0)) == 1 for i in ids])
        held = observed & ((ids-first)%4 == 2)
        event = events[key]
        free = ids/25 > event["start"]["latest_s"]+1e-10
        if event["stop"]:
            free &= ids/25 < event["stop"]["earliest_s"]-1e-10
        fit = observed & ~held
        if method in ("combined", "boundary", "combined_crossing"):
            fit &= free
        assert held.sum() == int(r["holdout_points"]) and (~observed).sum() == int(r["missing_points"])
        if r["status"] != "ok":
            assert r["error"] and not frames[key, method] and not r["sse_px2"]
            audited[key, method] = (0., 0, int(held.sum()), True)
            continue
        assert fit.sum() == int(r["fit_used"])
        stored = frames[key, method]
        np.testing.assert_array_equal([int(p["frame"]) for p in stored], ids)
        np.testing.assert_array_equal([int(p["in_likelihood"]) for p in stored], fit)
        theta = [float(r[k]) for k in ("x0","y0","z0","vx0","vy0","vz0")]
        p = independent_positions(theta, (ids-first)/25)
        uv = project(Camera.from_dict(cameras[rally]), p)
        saved = np.array([[float(s["x_m"]), float(s["y_m"]), float(s["z_m"])] for s in stored])
        np.testing.assert_allclose(p, saved, rtol=1e-6, atol=1e-5)
        target = np.array([[float(source[i][k]) for k in ("X", "Y")] for i in ids[held]]).reshape(-1, 2)
        sse = np.sum((uv[held]-target)**2)
        audited[key, method] = (float(sse), len(target), len(target), False)
        if len(target):
            delta = abs(np.sqrt(sse/len(target)) - float(r["holdout_rmse_px"]))
            worst = max(worst, float(delta))
        if r["split"] == "independent":
            by_method[method][key] = (float(sse), len(target), r["open_terminal"] == "True")
    assert worst < .002
    for cohort, methods in summary.items():
        for method, stats in methods.items():
            selected = [r for r in rows if r["variant"]==method and
                        (r["split"]==cohort or (r["split"]=="independent" and
                         (cohort=="independent_terminal" and r["open_terminal"]=="True" or
                          cohort=="independent_between_contacts" and r["open_terminal"]=="False")))]
            values = [audited[r["shot_id"],method] for r in selected]
            se, count, target_n, failures = np.sum(values,axis=0)
            assert (count,target_n,failures,len(selected)) == tuple(stats[k] for k in
                       ("scored_pixels","target_pixels","solver_failures","attempted_shots"))
            assert stats["physics_applicable"] == sum(r["open_terminal"]=="False" for r in selected)
            if count:
                np.testing.assert_allclose(stats["available_prediction_rmse_px"], np.sqrt(se/count), atol=.002)
            if count and count == target_n:
                np.testing.assert_allclose(stats["pooled_rmse_px"], np.sqrt(se/count), atol=.002)
            else:
                assert stats["pooled_rmse_px"] is None
    common = set.intersection(*(set(d) for d in by_method.values()))
    matched = {}
    for m, data in by_method.items():
        result = summary["independent"][m]
        assert sum(d[1] for d in data.values()) == result["scored_pixels"]
        for label, selected in (("all", common), ("between_contacts", [k for k in common if not data[k][2]])):
            n = sum(data[k][1] for k in selected)
            matched.setdefault(label, {})[m] = dict(shots=len(selected), frames=n,
                            rmse_px=float(np.sqrt(sum(data[k][0] for k in selected)/n)))
    # Match all previously published baseline cases, in addition to rescoring raw labels.
    historic = read_json(ROOT / "results/experiments/improvement_probes/fuzhou-single-summary.json")["variants"][0]
    if summary.get("diagnostic"):
        np.testing.assert_allclose(summary["diagnostic"]["baseline"]["pooled_rmse_px"],
                                  historic["test_pooled_holdout_px"], atol=.001)
    replay_rally = sorted(config["independent_rallies"])[0]
    expected_frames = sum(int(r["n_frames"]) for r in rows if r["variant"]=="baseline" and r["rally_id"]==replay_rally)
    cap = cv2.VideoCapture(str(directory / "rally-3d.mp4"))
    decoded = 0
    try:
        assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==25
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape[:2] == (494,1200)
            decoded += 1
    finally:
        cap.release()
    assert decoded == expected_frames
    return dict(attempts=len(rows), exported_fits=sum(r["status"]=="ok" for r in rows), decoded_replay_frames=decoded,
                max_rmse_difference_px=worst, common_success_only=matched)


def recheck_chains(model, chains, lp, diag):
    assert chains.shape == (4, diag["draws_per_chain"], 6)
    combined = np.concatenate([chains,lp[:,:,None]],axis=2)
    rhat, bulk, tail = np.array([_diagnostics(x) for x in np.moveaxis(combined,2,0)]).T
    for values,key in ((rhat,"rhat"),(bulk,"ess_bulk"),(tail,"ess_tail")):
        np.testing.assert_allclose(values, diag[key])
    good = max(rhat)<1.01 and min(min(bulk),min(tail))>=400
    assert bool(good) == diag["converged"]
    lps = np.array([model.log_prob(x) for x in chains[:,::137].reshape(-1,6)])
    np.testing.assert_allclose(lps, lp[:,::137].ravel(), rtol=0, atol=2e-7)
    return dict(log_densities_rechecked=len(lps), converged=bool(good))


def audit_posterior():
    directory = OUT / "posterior"
    diagnostics = read_json(directory / "diagnostics.json")
    bands = read_csv(directory / "bands.csv")
    checks = {}
    with np.load(directory / "chains.npz", allow_pickle=False) as samples:
        for r in diagnostics:
            key = r["case"]
            model, _, _ = example(key)
            chains, lp = samples[key], samples[key+"_log_prob"]
            diag = r["diagnostics"]
            checks[key] = recheck_chains(model, chains, lp, diag)
            first = next(b for b in bands if b["case"] == key and float(b["t_s"]) == 0.)
            q = np.quantile(chains.reshape(-1, 6)[:,:3], [.05,.5,.95],axis=0)
            np.testing.assert_allclose(q, [[float(first[axis+"_"+p]) for axis in "xyz"] for p in ("p05","p50","p95")])
    long = read_json(directory / "long-real.json")
    model, _, _ = example(long["case"])
    with np.load(directory / "long-real-chains.npz",allow_pickle=False) as sample:
        checks["supplement_real"] = recheck_chains(model, sample["chains"],sample["log_prob"],long["diagnostics"])
        # Independent integration uses all MH multiplicities in the quantiles.
        from badminton.posterior import flight_states
        unique, inv = np.unique(sample["chains"].reshape(-1,6),axis=0,return_inverse=True)
        mid = long["midpoint_s"]
        pos = np.array([flight_states(x,[mid],.217)[0,:3] for x in unique])
        for x,p in zip(unique[::1501],pos[::1501]):
            np.testing.assert_allclose(independent_positions(x,np.array([0., mid]))[-1],p,atol=2e-6)
        np.testing.assert_allclose(np.quantile(pos[inv],[.05,.5,.95],axis=0), long["midpoint_xyz_q05_q50_q95_m"])
    return checks


def main():
    result = dict(simulation=audit_simulation(),
                  broadcast=audit_broadcast(OUT/"broadcast",ROOT/"configs/stage65/broadcast.json"),
                  broadcast_supplement=audit_broadcast(OUT/"broadcast_supplement",
                                                       ROOT/"configs/stage65/broadcast_supplement.json"),
                  posterior=audit_posterior())
    nycu = read_json(OUT / "nycu/validation.json")
    assert nycu["passed"] and nycu["test_trials"] == 30
    result["nycu_independent_audit"] = "nycu/validation.json"
    result["passed"] = True
    write_json(OUT / "validation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
