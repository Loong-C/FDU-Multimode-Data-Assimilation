"""Summarize paired development-only candidates, native-time errors and perturbation gains."""
from hashlib import sha256
import json

import numpy as np
from matplotlib.figure import Figure

from badminton.depth2_cases import create_case
from badminton.reconstruct import ROOT,write_json,write_rows
from scripts.depth2_rally_dev import OUT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def track(row):
    return np.asarray([p if p is not None else [np.nan]*3 for p in row["prediction_m"]])


def main():
    raw=read(OUT/"stress-runs.json")
    comp=[]
    for name in sorted({r["method"] for r in raw}):
        group=[r for r in raw if r["method"]==name]
        s=dict(method=name,replicates=len({r["seed"] for r in group}),rally_conditions=len(group))
        for key in ("xyz","short_ray"):
            n,total,sse=np.sum([r["scores"][key] for r in group],axis=0)
            s[key+"_rmse"]=float(np.sqrt(sse/n))
            s[key+"_available"]=int(n)
            s[key+"_planned"]=int(total)
        s["p90_rally_rmse"]=float(np.quantile([np.sqrt(r["scores"]["xyz"][2]/r["scores"]["xyz"][0])
                                                for r in group],.9))
        comp.append(s)
    write_rows(OUT/"candidate-comparison.csv",comp)
    chosen="feet_posture_white"
    runs=read(OUT/"proposed-development/runs.json")
    by_case={}
    seg=[]
    for row in runs:
        key=row["seed"],row["scenario"]
        if key not in by_case:
            by_case[key]=create_case(*key)
        case=by_case[key]
        actual=case.true_states[:,:3]
        others=[r for r in runs if (r["seed"],r["scenario"])==key]
        common=np.logical_and.reduce([np.isfinite(track(r)).all(axis=1) for r in others])
        xyz=track(row)
        for j in range(3):
            take=common&(case.owner==j)
            n=int(take.sum())
            delta=xyz[take]-actual[take]
            seg.append(dict(seed=key[0],scenario=key[1],method=row["method"],segment=j+1,n=n,
                            planned=int((case.owner==j).sum()),sse=float(np.sum(delta**2))))
    write_rows(OUT/"segment-errors.csv",seg)
    segment=[]
    for name in ("baseline",chosen):
        for j in (1,2,3):
            group=[r for r in seg if r["method"]==name and r["segment"]==j]
            n=sum(r["n"] for r in group)
            segment.append(dict(method=name,segment=j,n=n,planned=sum(r["planned"] for r in group),
                                common_xyz_rmse=float(np.sqrt(sum(r["sse"] for r in group)/n))))
    write_rows(OUT/"segment-summary.csv",segment)
    status=read(OUT/"stability-candidate/summary.json")
    fig=Figure(figsize=(12.5,3.7),layout="constrained")
    axes=fig.subplots(1,3)
    labels=["frozen","feet_only","feet_mean","feet_posture","feet_posture_white"]
    x=np.arange(len(labels))
    for offset,metric,label in ((-.18,"xyz_rmse","rally 3D"),(.18,"short_ray_rmse","short LOS")):
        values=[next(r for r in comp if r["method"]==m)[metric] for m in labels]
        axes[0].bar(x+offset,values,.36,label=label)
    axes[0].set(xticks=x,xticklabels=["base","feet","+clock","+height","+budget"],ylabel="RMSE (m)",
                title="Development ablations")
    axes[0].legend(fontsize=8)
    x=np.arange(3)
    for off,name,label in ((-.18,"baseline","frozen"),(.18,chosen,"selected")):
        axes[1].bar(x+off,[s["common_xyz_rmse"] for s in segment if s["method"]==name],.36,label=label)
    axes[1].set(xticks=x,xticklabels=["high","rapid","censored"],ylabel="3D RMSE (m)",title="Matched native times")
    axes[1].legend(fontsize=8)
    for name,label in (("baseline","frozen"),(chosen,"selected")):
        group=sorted((r for r in status if r["scenario"]=="occlusion" and r["pattern"]=="independent_jitter" and
                      r["method"]==name),key=lambda r:r["amplitude_px"])
        axes[2].plot([r["amplitude_px"] for r in group],[r["p90_rally_change_m"] for r in group],"o-",label=label)
    axes[2].set(xlabel="Shift applied to each ball centre (px)",ylabel="P90 path change (m)",
                title="Independent jitter with occlusion",xticks=[1,2,3])
    axes[2].legend(fontsize=8)
    fig.savefig(OUT/"development-rally.png",dpi=155)
    source_paths=["badminton/depth2_rally.py","configs/depth2/rally.json","configs/stage2-shots.json",
                  "badminton/rally.py","badminton/depth2_cases.py","scripts/depth2_evaluate.py",
                  "scripts/depth2_stability.py","scripts/depth2_rally_profile.py"]
    artifacts=[OUT/"proposed-development"/(name+".json") for name in ("runs","summary","protocol")]
    artifacts.extend(OUT/"stability-candidate"/(name+".json") for name in ("runs","summary","protocol"))
    def digest(path):
        return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    write_json(OUT/"development-manifest.json",dict(selected=chosen,phase="development only",
               normalized_sha256={s:digest(ROOT/s) for s in source_paths},
               results_sha256={str(path.relative_to(ROOT).as_posix()):digest(path) for path in artifacts}))


if __name__=="__main__":
    main()
