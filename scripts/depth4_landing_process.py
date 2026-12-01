"""Can endpoint evidence compensate for marginalizing low-frequency shuttle pixel errors?"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read,source_digest
from scripts.depth4_landing import OUT,ROOT,estimate,extend,score


SPEC=ROOT/"configs/depth4/landing-process.json"


def run(job):
    seed,scenario=job
    cfg=read(SPEC)
    with threadpool_limits(limits=1):
        e=extend(seed,scenario)
        n=len(e.case.score_time)
        original=np.arange(len(e.times))<n
        records=[]
        weak=[]
        for arm in cfg["arms"]:
            outputs={m:estimate(e,arm,m) for m in cfg["methods"]}
            common=np.logical_and.reduce([np.isfinite(p).all(axis=1) for p,_ in outputs.values()])
            for m,(p,meta) in outputs.items():
                delta=p-e.truth[:,:3]
                records.append(dict(seed=seed,scenario=scenario,arm=arm,method=m,**meta,
                    original=score(delta,original),added=score(delta,~original),
                    common_original=score(delta,common&original),common_added=score(delta,common&~original)))
            if (seed,scenario)!=(87001,"manual_clean"):
                continue
            sources=[v for v in read(ROOT/"results/depth4/pixel-audit/directions.json")
                     if v["seed"]==seed and v["status"]=="ok" and v["method"] in ("baseline","feet_posture_white")]
            for src in sources:
                v=np.array(src["direction"])
                for sgn in (-1,1):
                    fits={m:estimate(e,arm,m,v,sgn) for m in cfg["methods"]}
                    valid=common&np.logical_and.reduce([np.isfinite(p).all(axis=1) for p,_ in fits.values()])
                    for m,(p,_) in fits.items():
                        delta=p-outputs[m][0]
                        weak.append(dict(arm=arm,method=m,source=src["method"],sign=sgn,
                            original=score(delta,original),added=score(delta,~original),
                            common_original=score(delta,valid&original),common_added=score(delta,valid&~original)))
        print(seed,scenario,flush=True)
        return records,weak


def summarize(records):
    cfg=read(SPEC)
    summaries=[]
    for scenario in (*cfg["scenarios"],"pooled"):
        for arm in cfg["arms"]:
            for method in cfg["methods"]:
                group=[r for r in records if r["arm"]==arm and r["method"]==method and scenario in ("pooled",r["scenario"])]
                result=dict(scenario=scenario,arm=arm,method=method,rallies=len(group),failed=sum("failure" in r for r in group))
                for window in ("original","added","common_original","common_added"):
                    count=sum(r[window]["available"] for r in group)
                    result[window]=dict(available=count,planned=sum(r[window]["planned"] for r in group),
                        rmse_m=float(np.sqrt(sum(r[window]["sse"] for r in group)/count)) if count else None)
                valid=[r for r in group if r.get("landing_xy_error_m") is not None]
                result["landing_available"]=len(valid)
                result["landing_xy_rmse_m"]=float(np.sqrt(np.mean([r["landing_xy_error_m"]**2 for r in valid]))) if valid else None
                summaries.append(result)
    return summaries


def main():
    cfg=read(SPEC)
    rows,probes=[],[]
    jobs=[(s,sc) for s in cfg["seeds"] for sc in cfg["scenarios"]]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for rr,w in pool.map(run,jobs):
            rows.extend(rr)
            probes.extend(w)
    out=OUT/"process"
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"runs.json",rows)
    write_json(out/"transferred-challenge.json",probes)
    write_json(out/"summary.json",summarize(rows))
    write_json(out/"protocol.json",dict(**cfg,source_hashes={p:source_digest(ROOT/p) for p in (
        "configs/depth4/landing-process.json","badminton/depth4_landing.py","badminton/depth2_rally.py",
        "scripts/depth4_landing.py","scripts/depth4_landing_weak.py","scripts/depth4_landing_process.py")}))


if __name__=="__main__":
    main()
