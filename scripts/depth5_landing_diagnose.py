"""Attribute coverage lost by the frozen long-recording/ground-event estimator."""
from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth4_landing import fit_landing
from badminton.posterior import flight_states
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read
from scripts.depth4_landing import ROOT,extend,inputs


OUT=ROOT/"results/depth5/landing"


def main():
    rows=read(ROOT/"results/depth4/landing/development/runs.json")
    failures=[r for r in rows if r["arm"]=="long_manual" and r["method"]=="feet_posture_white"
              and r["original"]["available"]!=r["original"]["planned"]]
    details=[]
    with threadpool_limits(limits=1):
        for r in failures:
            e=extend(r["seed"],r["scenario"])
            obs,mask,_=inputs(e,"long_manual")
            fit=fit_landing(e.case.camera,obs,mask,"feet_posture_white")
            pred,status=fit.predict(e.times)
            orig=np.arange(len(e.times))<len(e.case.score_time)
            owner=np.searchsorted(fit.contact_times_s,e.times,side="right")-1
            take=fit.fit_mask&(owner==len(fit.k)-1)
            t=e.times[take]
            z=flight_states(fit.launches[-1],t-fit.contact_times_s[-1],fit.k[-1])[:,2]
            end=fit.terminal_time_s
            details.append(dict(seed=r["seed"],scenario=r["scenario"],segment_status=fit.segment_status,
                original_missing=int((orig&~np.isfinite(pred).all(axis=1)).sum()),
                original_missing_reasons=dict(Counter(status[orig&~np.isfinite(pred).all(axis=1)])),
                extra_missing_reasons=dict(Counter(status[~orig&~np.isfinite(pred).all(axis=1)])),
                solver_message=fit.optimizer_message,solver_nfev=fit.nfev,launch_height_m=float(fit.launches[-1,2]),
                original_last_time_s=float(e.case.score_time[-1]),last_fitted_time_s=float(t[-1]),
                observed_impact_s=e.manual_time,true_impact_s=e.impact_time,fitted_impact_s=end,
                fitted_first_downward_impact_in_annotation_window=bool(abs(end-e.manual_time)<=.025),
                last_training_height_m=float(z[-1]),minimum_training_height_m=float(z.min()),
                post_root_fitted_times_s=t[t>end].tolist(),negative_heights_m=z[z<0].tolist(),
                annotated_minus_fitted_ms=1000*(e.manual_time-end),
                last_fitted_pixel_minus_fitted_impact_ms=1000*(t[-1]-end)))
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/"frozen-coverage-diagnosis.json",dict(details=details,all_original_missing=sum(r["original_missing"] for r in details)))
    for r in details:
        print(r)


if __name__=="__main__":
    main()
