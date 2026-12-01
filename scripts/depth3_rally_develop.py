"""Run observation-only solvers on the original development partition."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT, SCENARIOS, create_case
from badminton.depth3_rally import fit_depth3_rally
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read


OUT = ROOT/"results/depth3/rally"
FROZEN = ROOT/"results/depth2/rally/proposed-development/runs.json"


def worker(job):
    seed, scenario, methods, saved = job
    with threadpool_limits(limits=1):
        case = create_case(seed, scenario)
        tracks = {row["method"]:np.array([p if p is not None else [np.nan]*3 for p in row["prediction_m"]])
                  for row in saved}
        details = {}
        for method in methods:
            audit = {}
            known=(0,1) if method.startswith("passage_") else ()
            result = fit_depth3_rally(case.camera, case.observations, case.fit_mask, method=method, audit=audit,
                                      confirmed_crossings=known)
            tracks[method] = result.predict(case.score_time)[0]
            details[method] = dict(cost=result.cost, status=list(result.segment_status),
                                   branches=audit["branches"], weights=audit["mixture_weights"],drag=result.k.tolist())
            if known:
                from badminton.court import DOUBLES_HALF_WIDTH,net_height
                from badminton.posterior import flight_states
                checks=[]
                for j in known:
                    curve=flight_states(result.launches[j],np.linspace(0,result.contact_times_s[j+1]-result.contact_times_s[j],401),result.k[j])[:,:3]
                    if curve[0,0]>curve[-1,0]:
                        curve=curve[::-1]
                    y=np.interp(0.,curve[:,0],curve[:,1])
                    top=float(np.interp(0.,curve[:,0],curve[:,2])-net_height(np.clip(y,-DOUBLES_HALF_WIDTH,DOUBLES_HALF_WIDTH)))
                    checks.append(dict(crosses=bool(curve[0,0]<=0<=curve[-1,0] and abs(y)<=DOUBLES_HALF_WIDTH and top>=0),clearance_m=top))
                details[method].update(known_passage_checks=checks,local_probability=audit.get("passage_probabilities"))
        rows = []
        common = np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in tracks.values()])
        rays = case.true_states[:, :3]-case.true_camera.center
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        for method, p in tracks.items():
            diff = p-case.true_states[:, :3]
            take = common & (case.owner == 1)
            along = np.einsum("ij,ij->i", diff[take], rays[take])
            record = dict(seed=seed, scenario=scenario, method=method, common=int(common.sum()),
                          planned=len(common), available=int(np.isfinite(p).all(axis=1).sum()),
                          xyz_sse=float(np.sum(diff[common]**2)), short=int(take.sum()),
                          short_los_sse=float(along@along),
                          segment_sse=[float(np.sum(diff[common & (case.owner == j)]**2)) for j in range(3)],
                          segment_count=[int(np.sum(common & (case.owner == j))) for j in range(3)],
                          rms_move_from_previous=float(np.linalg.norm((p-tracks["feet_posture_white"])[common])/
                                                       np.sqrt(common.sum())))
            if method in details:
                record.update(details[method])
            rows.append(record)
        return rows


def summary(rows):
    out = []
    for scenario in ["all"]+list(dict.fromkeys(row["scenario"] for row in rows)):
        for method in dict.fromkeys(row["method"] for row in rows):
            group = [r for r in rows if r["method"] == method and scenario in ("all", r["scenario"])]
            n = sum(r["common"] for r in group)
            short = sum(r["short"] for r in group)
            item = dict(scenario=scenario,method=method,cases=len(group),common=n,
                        available=sum(r["available"] for r in group),planned=sum(r["planned"] for r in group),
                        common_xyz_rmse_m=float(np.sqrt(sum(r["xyz_sse"] for r in group)/n)) if n else None,
                        short_los_rmse_m=float(np.sqrt(sum(r["short_los_sse"] for r in group)/short)) if short else None,
                        p90_rally_rmse_m=float(np.quantile([np.sqrt(r["xyz_sse"]/r["common"]) for r in group
                                                             if r["common"]],.9)) if n else None,
                        no_common_cases=sum(r["common"]==0 for r in group),
                        no_issued_cases=sum(r["available"]==0 for r in group),
                        max_path_move_from_previous_m=max((r["rms_move_from_previous"] for r in group
                             if r["rms_move_from_previous"] is not None),default=None))
            if group[0].get("branches"):
                gains = [b["costs"]["cold"]-min(b["costs"].values()) for r in group for b in r["branches"]]
                item.update(branches=len(gains), material_map_improvements=sum(g>.01 for g in gains),
                            max_component_objective_gain=max(gains))
            out.append(item)
    return out


def main():
    cmd = argparse.ArgumentParser()
    cmd.add_argument("--methods", nargs="+", default=["multistart","quadrature3"])
    cmd.add_argument("--seeds", nargs="+", type=int, default=list(range(87001,87025)))
    cmd.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    cmd.add_argument("--workers", type=int, default=3)
    cmd.add_argument("--out", type=Path, default=OUT/"development")
    args = cmd.parse_args()
    if any(not 87001 <= s <= 87024 for s in args.seeds):
        raise ValueError("Only original development rallies are permitted")
    frozen = read(FROZEN)
    jobs = [(s,t,args.methods,[r for r in frozen if (r["seed"],r["scenario"]) == (s,t)])
            for s in args.seeds for t in args.scenarios]
    rows = []
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in pool.map(worker, jobs):
            rows.extend(group)
            print(group[0]["seed"], group[0]["scenario"], flush=True)
    write_json(args.out/"runs.json", rows)
    write_json(args.out/"summary.json", summary(rows))
    write_json(args.out/"protocol.json",dict(seeds=args.seeds,scenarios=args.scenarios,methods=args.methods,
               phase="original development only",frozen_scores=str(FROZEN.relative_to(ROOT)),
               passage_methods_use_independently_confirmed_nonterminal_returns=True))


if __name__=="__main__":
    main()
