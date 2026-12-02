"""Noise-plus-bounded-error confidence-set membership and feasible witnesses."""
from itertools import combinations

from matplotlib.figure import Figure
import numpy as np
from scipy.stats import chi2
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT, create_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest
from scripts.depth5_pair_independent_audit import trajectory


CONFIG=ROOT/"configs/depth8/bounded-set.json"
OUT=ROOT/"results/depth8/bounded-set"


def statistic(predicted,observed,covariance,mask,budget):
    covariance=np.broadcast_to(covariance,(len(observed),2,2))
    variance=covariance[:,0,0]
    np.testing.assert_allclose(covariance,variance[:,None,None]*np.eye(2),atol=1e-12,rtol=0.)
    excess=np.maximum(np.linalg.norm(predicted[mask]-observed[mask],axis=1)-budget,0.)
    return float(np.sum(excess**2/variance[mask]))


def main():
    cfg=read(CONFIG)
    directions=read(ROOT/"results/depth4/pixel-audit/directions.json")
    checks=[]
    with threadpool_limits(limits=1):
        for seed in range(cfg["development_seeds"][0],cfg["development_seeds"][1]+1):
            c=create_case(seed,cfg["scenario"])
            # Private states are used only to check set coverage, never select witnesses.
            true_uv=c.true_camera.project(c.true_states[:,:3])
            threshold=float(chi2.ppf(cfg["confidence_level"],2*len(c.score_time)))
            allnoise=statistic(true_uv,c.observations.uv,c.observations.covariance_px2,
                               np.ones(len(c.score_time),bool),0.)
            inputs=[("original",0,c.observations.uv)]
            if seed in cfg["challenge_seeds"]:
                for row in directions:
                    if row["seed"]!=seed or row["status"]!="ok" or row["method"] not in cfg["challenge_sources"]:
                        continue
                    delta=cfg["challenge_amplitude_px"]*np.array(row["direction"])
                    assert np.linalg.norm(delta,axis=1).max()<=cfg["challenge_amplitude_px"]+1e-10
                    for sign in cfg["challenge_signs"]:
                        inputs.append((row["method"],sign,c.observations.uv+sign*delta))
            for source,sign,uv in inputs:
                for radius in cfg["bounded_pixel_error_px"]:
                    q=statistic(true_uv,uv,c.observations.covariance_px2,c.fit_mask,radius)
                    if radius>=cfg["challenge_amplitude_px"]:
                        assert q<=allnoise+1e-8
                    checks.append(dict(seed=seed,source=source,sign=sign,budget_px=radius,
                        used_frames=int(c.fit_mask.sum()),scheduled_frames=len(c.score_time),
                        statistic_at_truth=q,threshold=threshold,true_state_in_region=bool(q<=threshold),
                        complete_acquisition_noise_sse=allnoise))
        case=create_case(87001,cfg["scenario"])
        raw=read(ROOT/"results/depth5/hard-passage/feasible-pair.json")
        anchor=next(r for r in raw["states"] if r["label"]=="nominal")
        models=[]
        eps=1e-4
        for r in raw["states"]:
            if "states" not in r:
                continue
            model=dict(launches=(1-eps)*np.array(r["states"])+eps*np.array(anchor["states"]),
                       clock=(1-eps)*np.array(r["clock"])+eps*np.array(anchor["clock"]),k=r["k"])
            xyz,_,_=trajectory(model,case.score_time,case.observations.feet_xy_m,case.camera,
                               np.array(raw["same_clock_windows_s"]),.012,True)
            models.append(dict(label=r["label"],xyz=xyz,uv=case.camera.project(xyz)))
        threshold=float(chi2.ppf(cfg["confidence_level"],2*len(case.score_time)))
        inputs=[("original",0,case.observations.uv)]
        for r in directions:
            if r["seed"]==87001 and r["status"]=="ok" and r["method"] in cfg["challenge_sources"]:
                for sign in cfg["challenge_signs"]:
                    inputs.append((r["method"],sign,case.observations.uv+cfg["challenge_amplitude_px"]*sign*np.array(r["direction"])))
        witnesses=[]
        for source,sign,uv in inputs:
            for radius in cfg["bounded_pixel_error_px"]:
                q=[statistic(m["uv"],uv,case.observations.covariance_px2,case.fit_mask,radius) for m in models]
                accepted=[m for m,s in zip(models,q) if s<=threshold]
                best=None
                for a,b in combinations(accepted,2):
                    separation=float(np.linalg.norm(a["xyz"]-b["xyz"])/np.sqrt(len(case.score_time)))
                    if best is None or separation>best["separation_rms_m"]:
                        best=dict(labels=[a["label"],b["label"]],separation_rms_m=separation)
                ranges=np.array([np.linalg.norm(m["xyz"]-case.camera.center,axis=1) for m in accepted])
                witnesses.append(dict(source=source,sign=sign,budget_px=radius,accepted=len(accepted),
                    candidates=len(models),scores={m["label"]:s for m,s in zip(models,q)},best_pair=best,
                    range_min_m=ranges.min(axis=0).tolist() if len(ranges) else None,
                    range_max_m=ranges.max(axis=0).tolist() if len(ranges) else None))
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/"results.json",dict(config=cfg,coverage_checks=checks,witnesses=witnesses,
        score_times_s=case.score_time.tolist(),confidence_threshold=threshold,
        source_hashes={s:source_digest(ROOT/s) for s in ["scripts/depth8_bounded_set.py","configs/depth8/bounded-set.json",
            "badminton/depth2_cases.py","results/depth5/hard-passage/feasible-pair.json",
            "scripts/depth5_pair_independent_audit.py","results/depth4/pixel-audit/directions.json",
            "results/stage3/camera.json"]}))
    fig=Figure(figsize=(10,3.8),layout="constrained")
    a,b=fig.subplots(1,2)
    for radius in (0,3):
        rs=[r for r in checks if r["source"]!="original" and r["budget_px"]==radius]
        a.plot(np.arange(len(rs)),[r["statistic_at_truth"]/r["threshold"] for r in rs],"o-",label=f"Bounded error allowance {radius} px")
    a.axhline(1.,color="black",ls="--")
    a.set(xlabel="12 archived signed pixel challenges",ylabel="Truth statistic / acceptance threshold",title="The uncertainty model must include coherent shifts")
    a.legend(fontsize=8)
    for radius in (0,3):
        row=next(r for r in witnesses if r["source"]=="feet_posture_white" and r["sign"]==-1 and r["budget_px"]==radius)
        if row["accepted"]:
            b.fill_between(case.score_time,row["range_min_m"],row["range_max_m"],alpha=.25,label=f"{radius} px, {row['accepted']}/13 candidates")
    b.plot(case.score_time,np.linalg.norm(case.true_states[:,:3]-case.camera.center,axis=1),color="black",label="Truth (evaluation only)")
    b.set(xlabel="Native time (s)",ylabel="Camera range (m)",title="Finite witness spans, not certified confidence bands")
    b.legend(fontsize=8)
    fig.savefig(OUT/"budget-and-witnesses.png",dpi=160)


if __name__=="__main__":
    main()
