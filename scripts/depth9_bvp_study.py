"""Same-input endpoint-shooting ablation on the permitted development rallies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from badminton.bvp_rally import fit_bvp_rally
from badminton.depth2_cases import ROOT, create_case
from badminton.court import net_height
from badminton.posterior import flight_states
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest, fit_estimator


CONFIG = ROOT/"configs/depth9/bvp-study.json"
OUT = ROOT/"results/depth9/bvp"


def evaluate_fit(fit, case):
    prediction, _ = fit.predict(case.score_time)
    valid = np.isfinite(prediction).all(axis=1)
    delta = prediction-case.true_states[:, :3]
    rays = case.true_states[:, :3]-case.true_camera.center
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    radial = np.sum(delta*rays, axis=1)
    short = valid&(case.owner == 1)
    seams, net = [], []
    for j in range(len(fit.k)-1):
        dt = fit.contact_times_s[j+1]-fit.contact_times_s[j]
        end = flight_states(fit.launches[j], [dt], fit.k[j])[0, :3]
        seams.append(float(np.linalg.norm(end-fit.launches[j+1, :3])))
        if fit.launches[j, 0]*end[0] < 0:
            t = brentq(lambda t:flight_states(fit.launches[j], [t], fit.k[j])[0, 0], 0., dt)
            point = flight_states(fit.launches[j], [t], fit.k[j])[0, :3]
            clearance = point[2]-net_height(point[1])
            net.append(dict(crossed=True, clearance_m=float(clearance), inside_posts=bool(abs(point[1]) < 3.05)))
        else:
            net.append(dict(crossed=False, clearance_m=None, inside_posts=False))
    return dict(available=int(valid.sum()), planned=len(valid), statuses=fit.segment_status,
        xyz_sse=float(np.sum(delta[valid]**2)), radial_sse=float(np.sum(radial[valid]**2)),
        short_available=int(short.sum()), short_planned=int(np.sum(case.owner == 1)),
        short_radial_sse=float(np.sum(radial[short]**2)), maximum_seam_m=max(seams),
        prediction_m=[[float(x) for x in row] if good else None for row, good in zip(prediction, valid)],
        contact_times_s=fit.contact_times_s.tolist(), launches=fit.launches.tolist(),
        net=net, normal_returns=len(net), legal_returns=sum(r["crossed"] and r["inside_posts"] and r["clearance_m"] > 0 for r in net),
        optimizer_nfev=fit.nfev, optimizer_message=fit.optimizer_message)


def work(job):
    seed, scenario, methods = job
    cfg = read(CONFIG)
    case = create_case(seed, scenario)
    rows = []
    with threadpool_limits(limits=1):
        for method in methods:
            started = time.perf_counter()
            row = dict(seed=seed, scenario=scenario, method=method, planned=len(case.score_time))
            audit = {}
            try:
                if method.startswith("bvp"):
                    fit = fit_bvp_rally(case.camera, case.observations, case.fit_mask,
                        fixed_k=cfg["fixed_drag"], max_nfev=cfg["maximum_endpoint_evaluations"], steps=cfg["steps"],
                        confirmed_crossings=(0, 1) if method.endswith("net") else (), audit=audit)
                else:
                    fit = fit_estimator(method, case)
                row.update(status="ok", **evaluate_fit(fit, case), audit=audit)
                if row["available"] != row["planned"]:
                    row["status"] = "partial"
            except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                row.update(status="failed", reason=str(exc), available=0, audit=audit)
            row["elapsed_s"] = time.perf_counter()-started
            rows.append(row)
        print(seed, scenario, [(r["method"], round(np.sqrt(r["xyz_sse"]/r["available"]), 4) if r["available"] else r.get("reason")) for r in rows], flush=True)
    return rows


def summary(rows):
    result = []
    for scenario in sorted({r["scenario"] for r in rows}):
        for method in sorted({r["method"] for r in rows}):
            group = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
            used = [r for r in group if r["available"]]
            n = sum(r["available"] for r in used)
            short = sum(r["short_available"] for r in used)
            result.append(dict(scenario=scenario, method=method, available=n, planned=sum(r["planned"] for r in group),
                failures=sum(r["status"] == "failed" for r in group),
                xyz_rmse_m=float(np.sqrt(sum(r["xyz_sse"] for r in used)/n)) if n else None,
                short_radial_rmse_m=float(np.sqrt(sum(r["short_radial_sse"] for r in used)/short)) if short else None,
                p90_rally_rmse_m=float(np.quantile([np.sqrt(r["xyz_sse"]/r["available"]) for r in used], .9)) if used else None,
                maximum_seam_m=max((r["maximum_seam_m"] for r in used), default=None),
                legal_returns=sum(r["legal_returns"] for r in used), normal_returns=sum(r["normal_returns"] for r in used),
                median_elapsed_s=float(np.median([r["elapsed_s"] for r in group]))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cfg = read(CONFIG)
    seeds = cfg["pilot_seeds"] if args.pilot else list(range(cfg["development_seeds"][0], cfg["development_seeds"][1]+1))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in pool.map(work, [(s, c, cfg["methods"]) for s in seeds for c in cfg["scenarios"]]):
            rows.extend(group)
    files = ["configs/depth9/bvp-study.json", "scripts/depth9_bvp_study.py", "badminton/bvp_rally.py", "badminton/bvp_flight.py",
             "badminton/depth2_rally.py", "badminton/depth3_rally.py", "badminton/rally.py", "badminton/depth2_cases.py"]
    write_json(OUT/("pilot.json" if args.pilot else "development.json"), dict(rows=rows, summary=summary(rows),
        source_hashes={p:source_digest(ROOT/p) for p in files}))


if __name__ == "__main__":
    main()
