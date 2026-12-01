"""Aggregate paired development outcomes and verify old strong-challenge responses."""
from hashlib import sha256
import json

import numpy as np
from matplotlib.figure import Figure

from badminton.depth2_cases import ROOT
from badminton.reconstruct import write_json


DEST = ROOT/"results/depth5/foot-contact"
CONFIG = ROOT/"configs/depth5/foot-contact.json"


def paired(rows, model, scenario, group, field, draw):
    def array(name):
        r = sorted((r for r in rows if r["model"]==name and r["scenario"]==scenario),
                   key=lambda r:r["seed"])
        return np.asarray([[s[group][field],s[group]["count"]] for s in r])
    def pooled(x):
        return np.sqrt(x[...,0].sum(axis=-1)/x[...,1].sum(axis=-1))
    selected = array("selected")
    candidate = array(model)
    diff = pooled(candidate[draw])-pooled(selected[draw])
    return dict(change_m=float(pooled(candidate)-pooled(selected)),
                paired_seed_bootstrap_95_m=np.quantile(diff,[.025,.975]).tolist(),
                improved_seeds=int(np.sum(candidate[:,0]/candidate[:,1]<selected[:,0]/selected[:,1])))


def main():
    config = json.loads(CONFIG.read_text())
    data = json.loads((DEST/"full/runs.json").read_text())
    summary = json.loads((DEST/"full/summary.json").read_text())
    draw = np.random.default_rng(590321).integers(0,24,size=(10000,24))
    report = {"independent_development_seeds":config["full_count"], "conditions":{}, "paired_differences":{}}
    for model in config["conditions"]:
        frames = [r for r in data["nominal"] if r["model"]==model and r["scenario"]=="manual_clean"]
        pairs = [(t,s) for f in frames for t,s in zip(f["true_binary"],f["supplied_binary"])]
        report["conditions"][model]=dict(total=len(pairs),true_air=sum(t=="air" for t,_ in pairs),
            missing=sum(s=="missing" for _,s in pairs),wrong=sum(t!=s and s!="missing" for t,s in pairs))
        report["paired_differences"][model] = {scenario:{
            "path_xyz":paired(data["nominal"],model,scenario,"all_time","xyz_sse",draw),
            "short_radial":paired(data["nominal"],model,scenario,"short","radial_sse",draw)}
            for scenario in config["scenarios"]}
    old = json.loads((ROOT/config["directions_directory"]/"runs.json").read_text())
    old = {(r["seed"],r["direction_source"],r["sign"]):r for r in old if r["method"]=="feet_posture_white"
           and r["amplitude_px"]==config["maximum_displacement_px"]}
    check = []
    for r in data["strong"]:
        if r["model"]!="selected":
            continue
        ref = old[r["seed"],r["direction_source"],r["sign"]]
        measure=r["change"]
        assert r["own"]==r["planned"]==measure["count"]==ref["available"]==ref["common"]
        check.append(abs(np.sqrt(measure["xyz_sse"]/measure["count"])-ref["path_change_rms_m"]))
    assert len(check)==12 and max(check)<1e-7
    report["archived_selected_matches"] = dict(challenge_cells=len(check), max_rms_difference_m=max(check),
                                              max_missing_neutral_delta_m=data["maximum_neutral_m"])
    report["inputs_sha256"]={path.name:sha256(path.read_bytes()).hexdigest() for path in
        sorted((ROOT/config["directions_directory"]).glob("jacobian-*.npz"))}
    write_json(DEST/"paired.json",report)
    figure=Figure(figsize=(11,3.6),layout="constrained")
    ax1,ax2,ax3=figure.subplots(1,3)
    labels=["No bit","Perfect","90% / 25% missing"]
    models=["selected","perfect","noisy_missing"]
    for ax,metric,title in ((ax1,"foot_xy_rmse_m","Foot proxy horizontal error"),
                            (ax2,"all_time_xyz_rmse_m","Whole path 3D error")):
        for scenario in config["scenarios"]:
            vals=[summary[m]["nominal"][scenario][metric] for m in models]
            ax.plot(labels,vals,"o-",label=scenario.replace("_"," "))
        ax.set(title=title,ylabel="Pooled RMSE (m)",ylim=(0,None))
        ax.tick_params(axis="x",labelrotation=15)
        ax.legend(fontsize=8)
    for seed in config["strong_direction_seeds"]:
        vals=[summary[m]["maximum_transferred_3px_by_seed"][str(seed)]["rms_m"] for m in models]
        ax3.plot(labels,vals,"o-",label=str(seed))
    ax3.set(title="Four transferred 3 px challenges",ylabel="Max. path change RMS (m)",ylim=(0,None))
    ax3.tick_params(axis="x",labelrotation=15)
    ax3.legend(fontsize=8)
    figure.savefig(DEST/"foot-contact.png",dpi=160)


if __name__=="__main__":
    main()
