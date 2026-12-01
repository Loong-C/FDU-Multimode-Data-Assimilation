"""Audit the five active terminal boundaries without changing any upstream clock or launch."""
from collections import Counter
from copy import deepcopy

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth5_landing_bound import fit_boundary
from badminton.depth5_landing_profile import profile_final_velocity
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read,source_digest
from scripts.depth4_landing import ROOT,extend,inputs,score
from scripts.depth5_landing_boundary import CFG,OUT,physical_check


def main():
    records=[r for r in read(OUT/"runs.json") if r["method"]=="manual_and_airborne"]
    cfg=read(CFG)
    final=[]
    details=[]
    with threadpool_limits(limits=1):
        for r in records:
            if not r["modified"]:
                final.append(r)
                continue
            e=extend(r["seed"],r["scenario"])
            obs,mask,_=inputs(e,"long_manual")
            fit,diag=fit_boundary(e.case.camera,obs,mask,"manual_and_airborne",cfg,
                                  confirmed_airborne_mask=mask,edge_refit=profile_final_velocity)
            xyz,status=fit.predict(e.times)
            prefix=np.arange(len(e.times))<len(e.case.score_time)
            delta=xyz-e.truth[:,:3]
            audit=physical_check(fit,e.times)
            row=deepcopy(r)
            for name,w in (("original",prefix),("added",~prefix)):
                row[name]=score(delta,w)
                if row[name]["available"]!=r[name]["available"]:
                    raise AssertionError("Downstream speed profiling changed evaluation coverage")
            if (not np.array_equal(fit.launches[:-1],r["first_launches"])
                    or abs(fit.terminal_time_s-r["estimated_impact_s"])>1e-8):
                raise AssertionError("Upstream launch or the constrained first ground root changed")
            final.append(row)
            details.append(dict(seed=r["seed"],scenario=r["scenario"],original=r["original"],profiled_original=row["original"],
                added=r["added"],profiled_added=row["added"],original_cost=r["soft_cost"],**diag,**audit,
                original_missing_status=dict(Counter(status[prefix&~np.isfinite(xyz).all(axis=1)]))))
    summary={}
    for name in ("original","added"):
        total=sum(r[name]["available"] for r in final)
        base=np.sqrt(sum(r[name]["sse"] for r in records)/total)
        new=np.sqrt(sum(r[name]["sse"] for r in final)/total)
        summary[name]=dict(available=total,planned=sum(r[name]["planned"] for r in final),boundary_rmse_m=base,profiled_rmse_m=new)
    write_json(OUT/"profiled-edge.json",dict(active=len(details),unchanged=len(final)-len(details),details=details,summary=summary,
        source_hashes={p:source_digest(ROOT/p) for p in ("badminton/depth5_landing_bound.py","badminton/depth5_landing_profile.py",
                                                          "scripts/depth5_landing_profile.py")}))


if __name__=="__main__":
    main()
