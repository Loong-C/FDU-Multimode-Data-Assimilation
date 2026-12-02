"""Evaluate joint nonlinear fixed-drag posterior integration on three historical development rallies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT,create_case
from badminton.depth2_rally import _support_between_neighbours,fit_depth2_rally
from badminton.depth3_rally import _path
from badminton.depth7_posterior import sample,setup
from badminton.rally import fit_rally
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read,source_digest
from scripts.depth6_wings import sensor_change

CONFIG=ROOT/"configs/depth7/posterior.json"
FOLLOWUP=ROOT/"configs/depth7/posterior-followup.json"
DIRECTIONS=ROOT/"results/depth4/pixel-audit/directions.json"
OUTPUT=ROOT/"results/depth7/posterior"


def rms(values):
    return float(np.sqrt(np.mean(np.sum(values**2,axis=-1))))


def passes(stats,cfg):
    return bool(stats["ess"]>=cfg["minimum_combined_ess"] and
            stats["maximum_weight"]<=cfg["maximum_normalized_weight"] and
            stats["scramble_path_rms_difference_m"]<=cfg["maximum_scramble_path_rms_difference_m"])


def weighted_quantiles(value,weights,probs=(.05,.5,.95)):
    index=np.argsort(value)
    cdf=weights[index].cumsum()
    cdf/=cdf[-1]
    return value[index[np.searchsorted(cdf,probs)]]


def process(camera,obs,mask,times,cfg):
    p,likelihood=setup(camera,obs,mask)
    out=sample(p,likelihood,cfg,times)
    native=fit_depth2_rally(camera,obs,mask,method="feet_posture_white")
    native_path=native.predict(times)[0]
    finite=np.isfinite(native_path).all(axis=1)
    parity=rms(native_path[finite]-_path(p,out["native"],times)[finite])
    if parity>5e-5:
        raise AssertionError(f"Native point estimator mismatch {parity}")
    def use_mean(problem,budget):
        return SimpleNamespace(x=out["mean"],success=True,cost=0.,nfev=0,message="Nonlinear importance mean")
    fit=fit_rally(camera,p.obs,mask,use_terminal=False,robust=False,
                  contact_evidence=p.contact_evidence,constrained_solver=use_mean)
    fit=_support_between_neighbours(camera,p.obs,mask,fit)
    pred=fit.predict(times)[0]
    paths=out["paths"]
    center=native.launches[:,:3]
    rays=center-camera.center
    rays/=np.linalg.norm(rays,axis=1)[:,None]
    keep=out["weights"]>0
    states=out["samples_x"][keep]
    weights=out["weights"][keep]
    radial=np.einsum("nkj,kj->nk",out["sample_contacts"][keep]-center,rays)
    quantiles=np.array([weighted_quantiles(v,weights) for v in radial.T])
    representatives=[]
    for target in quantiles[-1]:
        i=int(np.argmin(abs(radial[:,-1]-target)))
        representatives.append(dict(last_contact_los_offset_m=radial[i,-1],parameters=states[i].tolist(),
                                    xyz_m=_path(p,states[i],times).tolist()))
    ray=native_path-camera.center
    ray/=np.linalg.norm(ray,axis=1)[:,None]
    path_distance=np.sqrt(np.mean(np.sum((paths-native_path)**2,axis=2),axis=1))
    bands={}
    for label,ensemble in (("laplace",out["linear_paths"]),("nonlinear",paths)):
        depth=np.einsum("ntj,tj->nt",ensemble-camera.center,ray)
        bands[label]=np.quantile(depth,[.05,.5,.95],axis=0)
    competition=dict(contact_los_offset_05_50_95_m=quantiles.tolist(),
         contact_prob_abs_los_over_1m=(weights@np.array(abs(radial)>1.,float)).tolist(),
         any_contact_prob_abs_los_over_1m=float(weights@(np.max(abs(radial),axis=1)>1.)),
         path_prob_rms_over_half_m=float(np.mean(path_distance>.5)),
         path_prob_rms_over_1m=float(np.mean(path_distance>1.)),
         last_contact_empirical_quantile_examples=representatives)
    return out,native_path,pred,ray,bands,dict(
        native_status=native.segment_status,nonlinear_status=fit.segment_status,native_parity_m=parity,
        competition=competition,nonlinear_clock_s=fit.contact_times_s.tolist(),
        native_clock_s=native.contact_times_s.tolist(),
        physical_mean_vs_pathwise_mean_m=rms(pred-paths.mean(axis=0)))


def work(job):
    seed,sign,stage,dest=job
    cfg=read(CONFIG)
    if stage=="refined":
        cfg["sobol_power_per_branch_per_scramble"]=cfg["failed_diagnostic_refinement_power"]
    elif stage=="extended":
        cfg["sobol_power_per_branch_per_scramble"]=read(FOLLOWUP)["sobol_power_per_branch_per_scramble"]
    c=create_case(seed,cfg["scenario"])
    record=next(r for r in read(DIRECTIONS) if r["seed"]==seed and r["method"]=="feet_posture_white")
    if record["status"]!="ok":
        raise ValueError("Missing fixed input direction")
    uv,clipped=sensor_change(c,sign*cfg["amplitude_px"]*np.array(record["direction"]))
    with threadpool_limits(limits=1):
        out,local,pred,ray,bands,details=process(c.camera,replace(c.observations,uv=uv),c.fit_mask,c.score_time,cfg)
    # Everything above depends on the scheduled observations and query times only.
    truth=c.true_states[:,:3]
    finite=np.isfinite(local).all(axis=1)&np.isfinite(pred).all(axis=1)
    truth_depth=np.sum((truth-c.camera.center)*ray,axis=1)
    row=dict(seed=seed,sign=sign,stage=stage,planned=len(truth),common=int(finite.sum()),clipped=clipped,
        solved_nonlinear=int(np.isfinite(pred).all(axis=1).sum()),solved_native=int(np.isfinite(local).all(axis=1).sum()),
        perturbation_max_px=float(np.max(np.linalg.norm(uv[c.fit_mask]-c.observations.uv[c.fit_mask],axis=1))),
        native_rmse_m=rms(local[finite]-truth[finite]),nonlinear_rmse_m=rms(pred[finite]-truth[finite]),
        physical_mean_shift_m=rms(pred[finite]-local[finite]),diagnostics=out["diagnostics"],
        meets_sampling_diagnostics=passes(out["diagnostics"],cfg),**details)
    row["bands"]={}
    for label,b in bands.items():
        inside=(b[0]<=truth_depth)&(truth_depth<=b[2])&finite
        row["bands"][label]=dict(available=int(finite.sum()),covered=int(inside.sum()),all_time=bool(inside.all()),
            mean_width_m=float(np.mean((b[2]-b[0])[finite])),quantiles_m=b.tolist())
    row.update(times_s=c.score_time.tolist(),true_depth_m=truth_depth.tolist(),native_xyz_m=local.tolist(),nonlinear_xyz_m=pred.tolist())
    directory=Path(dest)/stage
    directory.mkdir(parents=True,exist_ok=True)
    tag=f"{seed}_{sign:+d}"
    write_json(directory/(tag+".json"),row)
    np.savez_compressed(directory/(tag+".npz"),weights=out["weights"],x=out["samples_x"],
                        branch=out["branch"],scramble=out["replica"],contacts=out["sample_contacts"])
    return seed,sign,row["common"],row["diagnostics"]["ess"],row["meets_sampling_diagnostics"]


def summarize(dest):
    cfg=read(CONFIG)
    rows=[]
    for seed in cfg["seeds"]:
        for sign in (0,-1,1):
            tag=f"{seed}_{sign:+d}.json"
            first=read(dest/"initial"/tag)
            refined=dest/"refined"/tag
            chosen=read(refined) if not first["meets_sampling_diagnostics"] and refined.exists() else first
            extended=dest/"extended"/tag
            if not chosen["meets_sampling_diagnostics"] and extended.exists():
                chosen=read(extended)
            rows.append(chosen)
    summary=[]
    for r in rows:
        nominal=next(n for n in rows if n["seed"]==r["seed"] and n["sign"]==0)
        d=r["diagnostics"]
        item={k:r[k] for k in ("seed","sign","stage","common","planned","native_rmse_m","nonlinear_rmse_m",
                                "physical_mean_shift_m","physical_mean_vs_pathwise_mean_m","meets_sampling_diagnostics")}
        for name in ("native","nonlinear"):
            col=name+"_xyz_m"
            item[name+"_response_m"]=rms(np.array(r[col])-np.array(nominal[col]))
        for k in ("ess","maximum_weight","scramble_path_rms_difference_m","coherent_probability","native_coherent_probability"):
            item[k]=d[k]
        item["bands"]={k:{a:b for a,b in v.items() if a!="quantiles_m"} for k,v in r["bands"].items()}
        item["prob_any_contact_over_1m"]=r["competition"]["any_contact_prob_abs_los_over_1m"]
        summary.append(item)
    write_json(dest/"summary.json",summary)
    write_json(dest/"manifest.json",{p.relative_to(ROOT).as_posix():source_digest(p) for p in
               (Path(__file__),CONFIG,FOLLOWUP,DIRECTIONS,ROOT/"badminton/depth7_posterior.py",ROOT/"badminton/depth3_rally.py",
                ROOT/"badminton/depth2_rally.py",ROOT/"badminton/rally.py",ROOT/"badminton/depth2_cases.py")})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,6.8))
    for j,seed in enumerate(cfg["seeds"]):
        data=[r for r in rows if r["seed"]==seed]
        nom=data[0]
        ax=axes[0,j]
        t=np.asarray(nom["times_s"])
        for label,col in (("laplace","#e5a744"),("nonlinear","#126b85")):
            b=np.asarray(nom["bands"][label]["quantiles_m"])
            ax.fill_between(t,b[0],b[2],color=col,alpha=.25,label=label+" 90%")
            ax.plot(t,b[1],color=col,lw=1.1)
        ax.plot(t,nom["true_depth_m"],color="#161718",lw=1.1,label="truth")
        ax.set_title(str(seed))
        ax.set_xlabel("Native time (s)")
        ax.set_ylabel("Range on reference ray (m)")
        if j==0:
            ax.legend(fontsize=8)
        ax=axes[1,j]
        for k,method in enumerate(("native","nonlinear")):
            arm=sorted([r for r in summary if r["seed"]==seed and r["sign"]],key=lambda r:r["sign"])
            ax.bar(np.arange(2)+.35*k,[r[method+"_response_m"] for r in arm],width=.33,
                   color=("#e5a744","#126b85")[k],label=method)
        ax.set_xticks([.175,1.175],["−3 px","+3 px"])
        ax.set_ylabel("Change in 3D path RMS (m)")
        if j==0:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(dest/"posterior.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["initial","refined","extended","summary"],default="initial")
    parser.add_argument("--out",type=Path,default=OUTPUT)
    parser.add_argument("--workers",default=3,type=int)
    parser.add_argument("--resume",action="store_true",help="retain completed JSON/NPZ pairs of the requested stage")
    args=parser.parse_args()
    cfg=read(CONFIG)
    previous_manifest=args.out/"manifest.json"
    if args.resume and previous_manifest.exists():
        for name,expected in read(previous_manifest).items():
            # CLI-only resume/serialization fixes do not change a draw. All
            # numerical factors, acquisition code, inputs and settings must match.
            if name.replace("\\","/")=="scripts/depth7_posterior.py":
                continue
            if source_digest(ROOT/name.replace("\\","/"))!=expected:
                raise ValueError(f"Cannot resume changed numerical inputs: {name}")
    jobs=[(seed,sign,args.stage,str(args.out)) for seed in cfg["seeds"] for sign in (0,-1,1)]
    if args.stage=="refined":
        jobs=[j for j in jobs if not read(args.out/"initial"/f"{j[0]}_{j[1]:+d}.json")["meets_sampling_diagnostics"]]
    elif args.stage=="extended":
        jobs=[j for j in jobs if (args.out/"refined"/f"{j[0]}_{j[1]:+d}.json").exists()
              and not read(args.out/"refined"/f"{j[0]}_{j[1]:+d}.json")["meets_sampling_diagnostics"]]
    if args.resume and args.stage!="summary":
        pending=[]
        power=cfg["sobol_power_per_branch_per_scramble"] if args.stage=="initial" else cfg["failed_diagnostic_refinement_power"]
        if args.stage=="extended":
            power=read(FOLLOWUP)["sobol_power_per_branch_per_scramble"]
        expected=2*len(cfg["scrambles"])*2**power
        for job in jobs:
            path=args.out/args.stage/f"{job[0]}_{job[1]:+d}"
            # A JSON without its complete sample archive is an unfinished job.
            if not path.with_suffix(".json").exists() or not path.with_suffix(".npz").exists():
                pending.append(job)
                continue
            saved=read(path.with_suffix(".json"))
            if (saved["seed"],saved["sign"],saved["stage"])!=job[:3] or saved["diagnostics"]["samples"]!=expected:
                raise ValueError("Existing record is incompatible with the requested sampling stage")
            with np.load(path.with_suffix(".npz"),allow_pickle=False) as archive:
                if len(archive["weights"])!=expected or not np.isclose(archive["weights"].sum(),1.):
                    raise ValueError("Existing sample archive is incomplete")
        jobs=pending
    if args.stage!="summary" and jobs:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(work,jobs):
                print(row,flush=True)
    summarize(args.out)
