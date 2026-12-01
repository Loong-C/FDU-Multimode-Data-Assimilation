"""Paired accuracy, drag identification, amplified pixels, and numerical checks."""
from collections import defaultdict

import numpy as np
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from badminton.court import net_height
from badminton.depth2_cases import ROOT
from badminton.depth3_rally import fit_depth3_rally
from badminton.depth4_drag import config,fit_depth4_drag
from badminton.flight import DEFAULT_DRAG
from badminton.posterior import flight_states
from badminton.reconstruct import write_json,write_rows
from scripts.depth2_evaluate import read,source_digest
from scripts.depth4_rally_drag import OUT,case_for,summarize


def pair(rows,method):
    sums=defaultdict(lambda:np.zeros((2,2)))
    for r in rows:
        if r["method"] in ("fixed",method):
            i=int(r["method"]==method)
            sums[r["seed"]][i]+=[r["xyz_sse"],r["common"]]
    a=np.array(list(sums.values()))
    idx=np.random.default_rng(338162).integers(len(a),size=(10000,len(a)))
    total=a[idx].sum(axis=1)
    rmse=np.sqrt(total[:,:,0]/total[:,:,1])
    return np.quantile(rmse[:,1]-rmse[:,0],[.025,.975])


def identification(group):
    truth=np.log(np.array([r["truth_drag_per_m"] for r in group])/DEFAULT_DRAG)
    estimated=np.log(np.array([r["estimated_drag_per_m"] for r in group])/DEFAULT_DRAG)
    t=truth-truth.mean(axis=1,keepdims=True)
    e=estimated-estimated.mean(axis=1,keepdims=True)
    correlation=float(np.corrcoef(t.ravel(),e.ravel())[0,1]) if min(np.std(t),np.std(e))>1e-7 else None
    out=dict(log_k_rally_mean_rmse=float(np.sqrt(np.mean((truth.mean(axis=1)-estimated.mean(axis=1))**2))),
             log_k_centered_stroke_rmse=float(np.sqrt(np.mean((e-t)**2))),centered_stroke_correlation=correlation)
    if "prior_scaled_information" in group[0]:
        eig=np.median([r["prior_scaled_information"] for r in group],axis=0)
        out["median_scaled_information_eigenvalues"]=eig.tolist()
        out["mean_effective_drag_dimensions"]=float(np.mean([r["effective_drag_dimensions"] for r in group]))
    return out


def audit():
    cfg=config()
    training=read(ROOT/cfg["external_training"])
    k=np.log([r["k"] for r in training.values()])
    g=np.array([r["group"] for r in training.values()])
    medians=np.array([np.median(k[g==j]) for j in np.unique(g)])
    residuals=np.concatenate([k[g==j]-np.median(k[g==j]) for j in np.unique(g)])
    within=1.4826*np.median(abs(residuals-np.median(residuals)))
    between=np.std(medians,ddof=1)
    assert np.allclose([within,between],[cfg["within_log_sd"],cfg["between_log_sd"]],atol=1e-12)
    prior_checks=[]
    test_log=np.array([-.12,.07,.16])
    for sd in (between,cfg["transfer_log_sd"]):
        cov=within**2*np.eye(3)+sd**2*np.ones((3,3))
        b=sd**2/(within**2+3*sd**2)*test_log.sum()
        profiled=(b/sd)**2+np.sum(((test_log-b)/within)**2)
        marginal=test_log@np.linalg.solve(cov,test_log)
        prior_checks.append(float(abs(profiled-marginal)))
    assert max(prior_checks)<1e-10
    cases=[]
    for seed in (87001,87012,87018):
        c=case_for(seed,"manual_clean")
        old=fit_depth3_rally(c.camera,c.observations,c.fit_mask,method="external_drag")
        updated=fit_depth4_drag(c.camera,c.observations,c.fit_mask,method="independent_external")
        diff=updated.predict(c.score_time)[0]-old.predict(c.score_time)[0]
        cases.append(dict(seed=seed,absolute_objective_difference=abs(old.cost-updated.cost),
                          maximum_path_difference_m=float(np.nanmax(np.linalg.norm(diff,axis=1)))))
    checks=[]
    for seed in range(87001,87025):
        for scenario in ("shared_shift","shared_and_local"):
            c=case_for(seed,scenario)
            for j in range(2):
                dt=c.true_contact_times[j+1]-c.true_contact_times[j]
                state=flight_states(c.true_launches[j],np.linspace(0,dt,481),c.true_drag[j])[:,:3]
                if state[0,0]>state[-1,0]:
                    state=state[::-1]
                y=np.interp(0,state[:,0],state[:,1])
                clearance=np.interp(0,state[:,0],state[:,2])-net_height(y)
                if not state[0,0]<0<state[-1,0] or clearance<0 or np.min(state[:,2])<0:
                    raise AssertionError("Generated positive control violates ordinary return geometry")
                checks.append(clearance)
    return dict(external_dates=len(medians),external_trajectories=len(k),within_log_sd=within,
                raw_between_date_median_log_sd=between,date_medians_k=np.exp(medians).tolist(),
                explicit_intercept_vs_marginal_quadratic_differences=prior_checks,
                independent_prior_replications=cases,positive_control_checked_passages=len(checks),
                minimum_positive_control_clearance_m=float(min(checks)))


def main():
    src=OUT/"development"
    rows=read(src/"runs.json")
    summary=summarize(rows)
    write_json(src/"summary.json",summary)
    weak=read(src/"weak-pixels.json")
    controls=config()["scenarios"]
    table=[]
    id_rows=[]
    for scenario in [*controls,"three_original_pressures"]:
        arm=[r for r in rows if r["scenario"]==scenario or scenario=="three_original_pressures" and r["scenario"] in controls[:3]]
        for m in config()["methods"]:
            group=[r for r in arm if r["method"]==m and "estimated_drag_per_m" in r]
            record=next(r.copy() for r in summary if r["method"]==m and r["scenario"]==scenario)
            if m!="fixed":
                lo,hi=pair(arm,m)
                record.update(delta_ci_low_m=lo,delta_ci_high_m=hi)
            else:
                record.update(delta_ci_low_m=0.,delta_ci_high_m=0.)
            record.pop("mean_effective_drag_dimensions",None)
            table.append(record)
            if group:
                id_rows.append(dict(scenario=scenario,method=m,**identification(group)))
    write_rows(OUT/"matched.csv",table)
    write_json(OUT/"identification.json",id_rows)
    with threadpool_limits(limits=1):
        write_json(OUT/"audit.json",audit())
    methods=config()["methods"][1:]
    labels=["Fixed","Independent\nNYCU","Independent\nwithin-date","Shared\nonly","Hierarchical\ndate","Hierarchical\ntransfer"]
    fig=Figure(figsize=(12.5,4.2),layout="constrained")
    a,b=fig.subplots(1,2)
    for i,scenario in enumerate(("manual_clean","drag_mismatch","shared_and_local")):
        values=[next(r["xyz_rmse_m"] for r in summary if r["method"]==m and r["scenario"]==scenario) for m in methods]
        a.bar(np.arange(len(methods))+(i-1)*.24,values,.24,label=scenario.replace("_"," "))
    a.set(xticks=np.arange(len(methods)),xticklabels=labels,ylabel="Common-frame 3D RMSE (m)",
          title="24 development rallies per condition")
    a.legend(fontsize=8)
    for i,s in enumerate((87001,87012,87018)):
        values=[max(r["path_change_m"] for r in weak if r["method"]==m and r["scenario"]=="manual_clean" and r["seed"]==s)
                for m in methods]
        b.plot(range(len(methods)),values,"o-",label=str(s))
    b.set(xticks=np.arange(len(methods)),xticklabels=labels,ylabel="Largest of ±3 px whole-path changes (m)",
          title="Identical amplified input direction within each rally")
    b.legend(fontsize=8)
    fig.savefig(OUT/"drag-depth.png",dpi=165)
    files=["configs/depth4/rally-drag.json",config()["external_training"],"badminton/depth4_drag.py",
           "scripts/depth4_rally_drag.py","scripts/depth4_rally_drag_report.py","badminton/depth2_cases.py",
           "badminton/depth2_rally.py","badminton/depth3_rally.py","badminton/rally.py"]
    write_json(OUT/"manifest.json",dict(phase="development only",source_hashes={p:source_digest(ROOT/p) for p in files},
              results_hashes={p:source_digest(src/p) for p in ("runs.json","summary.json","weak-pixels.json","protocol.json")}))


if __name__=="__main__":
    main()
