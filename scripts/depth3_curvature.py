"""Development-only observed-Hessian versus Gauss--Newton experiment."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT, create_case
from badminton.depth3_curvature import fit_curvature
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator,source_digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count",type=int,default=6)
    parser.add_argument("--out",type=Path,default=ROOT/"results/depth3/curvature")
    args=parser.parse_args()
    if not 1<=args.count<=24:
        raise ValueError("Use development seeds only")
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    with threadpool_limits(limits=1):
        for seed in range(87001,87001+args.count):
            case=create_case(seed,"manual_clean")
            baseline=fit_estimator("feet_posture_white",case)
            nominal,_=baseline.predict(case.score_time)
            audit={}
            fitted=fit_curvature(case.camera,case.observations,case.fit_mask,audit=audit)
            pred,status=fitted.predict(case.score_time)
            good=np.isfinite(nominal).all(axis=1)&np.isfinite(pred).all(axis=1)
            truth=case.true_states[:,:3]
            n=int(good.sum())
            row=dict(seed=seed,planned=len(pred),common=n,available=int(np.isfinite(pred).all(axis=1).sum()),
                     baseline_xyz_sse=float(np.sum((nominal[good]-truth[good])**2)),
                     observed_xyz_sse=float(np.sum((pred[good]-truth[good])**2)),
                     path_change_sse=float(np.sum((pred[good]-nominal[good])**2)),audit=audit,
                     prediction=pred.tolist(),baseline_prediction=nominal.tolist())
            rows.append(row)
            print(seed,"old/new",*(round(np.sqrt(row[k]/n),4) for k in ("baseline_xyz_sse","observed_xyz_sse")),
                  "negative state fallback",sum(not b["used_observed_hessian"] for b in audit["branches"]),flush=True)
    write_json(args.out/"runs.json",rows)
    sources=["scripts/depth3_curvature.py","badminton/depth3_curvature.py","badminton/depth3_rally.py",
             "badminton/depth2_rally.py","badminton/depth2_cases.py"]
    summary={label:float(np.sqrt(sum(r[key] for r in rows)/sum(r["common"] for r in rows)))
             for label,key in (("baseline_xyz_rmse_m","baseline_xyz_sse"),
                               ("observed_xyz_rmse_m","observed_xyz_sse"),("trajectory_change_rms_m","path_change_sse"))}
    write_json(args.out/"summary.json",summary)
    write_json(args.out/"protocol.json",dict(seeds=[87001,87000+args.count],scenario="manual_clean",
              source_sha={p:source_digest(ROOT/p) for p in sources},
              meaning="Same branch MAP and same objective, changing only local curvature integration. Nonpositive conditional state blocks explicitly fall back."))
    print(summary)


if __name__=="__main__":
    main()
