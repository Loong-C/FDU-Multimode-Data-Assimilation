"""Replay archived bounded pixel perturbations through the hard terminal-boundary decisions."""
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth5_landing_bound import fit_boundary
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read
from scripts.depth4_landing import ROOT,extend,inputs,score
from scripts.depth5_landing_boundary import CFG,OUT


def main():
    e=extend(87001,"manual_clean")
    n=len(e.case.score_time)
    obs,mask,_=inputs(e,"long_manual")
    outer=read(ROOT/"results/depth4/pixel-audit/directions.json")
    old={r["method"]:np.array(r["direction"]) for r in outer if r["seed"]==87001 and r["status"]=="ok"}
    specific=read(ROOT/"results/depth4/landing/development/tail-subspace-challenge.json")["records"]
    record=next(r for r in specific if r["arm"]=="long_manual" and r["method"]=="feet_posture_white")
    localized=np.zeros_like(obs.uv)
    localized[:n]=record["prefix_scale"]*old[record["original_direction_source"]]
    localized[record["added_indices"]]=record["added_delta_per_px"]
    shifts={"resought_added_pixels":localized}
    for m,d in old.items():
        shift=localized*0
        shift[:n]=d
        shift[n:]=d[np.flatnonzero(e.case.fit_mask)[-1]]
        shifts[m+"_continued"]=shift
    cfg=read(CFG)
    rows=[]
    with threadpool_limits(limits=1):
        fits={m:fit_boundary(e.case.camera,obs,mask,m,cfg,confirmed_airborne_mask=mask)[0] for m in cfg["methods"]}
        for source,d in shifts.items():
            if np.max(np.linalg.norm(d[mask],axis=1))>1+1e-10:
                raise AssertionError("Raw per-center pixel budget exceeded")
            for sign in (-1,1):
                uv=obs.uv.copy()
                uv[mask]+=sign*3*d[mask]
                altered=replace(obs,uv=uv)
                results={m:fit_boundary(e.case.camera,altered,mask,m,cfg,confirmed_airborne_mask=mask) for m in fits}
                changes={m:results[m][0].predict(e.times)[0]-fits[m].predict(e.times)[0] for m in fits}
                common=np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in changes.values()])
                for m,delta in changes.items():
                    crop=np.arange(len(delta))<n
                    rows.append(dict(source=source,sign=sign,method=m,original=score(delta,crop),added=score(delta,~crop),
                        common_original=score(delta,common&crop),common_added=score(delta,common&~crop),
                        boundary_active=results[m][1]["modified"],max_raw_shift_px=3*float(np.max(np.linalg.norm(d[mask],axis=1)))))
        # With no certified last-flight association, method C reduces to window-only B.
        f=extend(87007,"combined")
        o,m,_=inputs(f,"long_manual")
        b=fit_boundary(f.case.camera,o,m,"manual_bound",cfg)[0]
        c,meta=fit_boundary(f.case.camera,o,m,"manual_and_airborne",cfg,
                            confirmed_airborne_mask=np.zeros_like(m))
        if not np.array_equal(b.launches,c.launches) or b.segment_status!=c.segment_status or meta["confirmed_airborne_s"] is not None:
            raise AssertionError("Unconfirmed airborne evidence altered the solution")
    write_json(OUT/"bounded-pixel-replay.json",dict(seed=87001,scenario="manual_clean",records=rows,
        no_certified_airborne_check=dict(seed=87007,scenario="combined",reproduced_window_only=True,status=c.segment_status),
        limitation="Archived finite directions only. No new whole-estimator derivative or worst-case guarantee."))


if __name__=="__main__":
    main()
