"""Develop clock-aware continuous rally estimators on reserved development rallies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_rally import fit_depth2_rally
from badminton.observations import ContactWindow
from badminton.rally import RallyObservations
from badminton.reconstruct import ROOT,write_json,write_rows
from scripts.depth_rally import CFG,K,create,score


CONFIG = json.loads((ROOT/"configs/depth2/rally.json").read_text())
OUT = ROOT/"results/depth2/rally"


def worker(job):
    with threadpool_limits(limits=1):
        return run(*job)


def run(seed,quality,methods):
    camera,t,raw,cov,train,hold,pose,_,nominal,truth,ref,owner = create(seed,quality)
    exact = np.array(CFG["times_s"][:3])
    radius = CFG["manual_radius_s"]
    windows = [ContactWindow(s,s-radius if j else s,s+radius if j else s,"manual")
               for j,s in enumerate(nominal)]
    feet = np.array([p.foot for p in pose])
    rows = []
    rng = np.random.default_rng([seed,8967])
    angle = rng.uniform(0,2*np.pi)
    displaced = np.linalg.norm(CFG["detector_bias_px"])*np.array([np.cos(angle),np.sin(angle)])
    for fault in CONFIG["faults"]:
        uv=raw.copy()
        if fault != "clean":
            uv[train & (owner==1)] += CFG["detector_bias_px"] if fault=="biased_middle" else displaced
        obs = RallyObservations(t,uv,windows,source="monocular development",feet_xy_m=feet,covariance_px2=cov)
        for name in methods:
            fit = fit_depth2_rally(camera,obs,train,method=name,fixed_k=K)
            good = [s=="ok" for s in fit.segment_status]
            stats,_ = score(camera,t,raw,hold,truth,ref,owner,fit.contact_times_s,fit.launches,good,exact)
            rows.append(dict(seed=seed,quality=quality,fault=fault,method=name,scores=stats,ok=good,
                             times=fit.contact_times_s.tolist(),states=fit.launches.tolist()))
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["quality"],row["fault"],row["method"]),[]).append(row)
    result = []
    for (quality,fault,method), group in groups.items():
        entry=dict(quality=quality,fault=fault,method=method,rallies=len(group),full=sum(all(r["ok"]) for r in group))
        for key in ("xyz","short_xyz","long_xyz","short_ray","short_speed","clock_s","seam"):
            counts=np.array([r["scores"][key] for r in group])
            n,target,sse=counts.sum(axis=0)
            entry[key+"_n"]=int(n)
            entry[key+"_target"]=int(target)
            entry[key+"_rmse"]=float(np.sqrt(sse/n)) if n else None
            ok=counts[:,0]==counts[:,1]
            entry[key+"_p90"]=float(np.quantile(np.sqrt(counts[ok,2]/counts[ok,0]),.9)) if ok.any() else None
        result.append(entry)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--methods",nargs="+",choices=CONFIG["methods"],default=CONFIG["methods"])
    args=parser.parse_args()
    first,last=CONFIG["development_seeds"]
    jobs=[(seed,quality,args.methods) for quality in CONFIG["qualities"] for seed in range(first,last+1)]
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for batch in pool.map(worker,jobs) for r in batch]
    path=OUT/"development-runs.json"
    if path.exists() and set(args.methods)!=set(CONFIG["methods"]):
        old=json.loads(path.read_text())
        rows=[r for r in old if r["method"] not in args.methods]+rows
    write_json(path,rows)
    write_rows(OUT/"development-summary.csv",summarize(rows))


if __name__=="__main__":
    main()
