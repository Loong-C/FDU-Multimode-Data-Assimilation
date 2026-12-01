"""Summarize development-only ablations with their own matched denominators."""
from collections import defaultdict

import numpy as np
from matplotlib.figure import Figure

from badminton.reconstruct import write_json,write_rows
from scripts.depth2_evaluate import read,source_digest
from scripts.depth3_rally_develop import OUT,ROOT


def paired(rows,method):
    grouped=defaultdict(dict)
    for row in rows:
        if row["method"] in ("feet_posture_white",method):
            group=grouped[row["seed"]].setdefault(row["method"],np.zeros(2))
            group += [row["xyz_sse"],row["common"]]
    samples=np.asarray([[arms["feet_posture_white"],arms[method]] for arms in grouped.values()])
    indices=np.random.default_rng(268413).integers(len(samples),size=(10000,len(samples)))
    draw=samples[indices].sum(axis=1)
    rmse=np.sqrt(draw[:,:,0]/draw[:,:,1])
    low,hi=np.quantile(rmse[:,1]-rmse[:,0],[.025,.975])
    return float(low),float(hi)


def main():
    dirs=["clock-development","drag-development","passage-development","landmark-development-paired",
          "landmark-moment-development","landmark-signed-oracle","landmark-vector-development",
          "receiver-vector-development","receiver-pose-development","receiver-cut-development"]
    dirs.extend(["receiver-shift-development","receiver-cut-shift-development"])
    table=[]
    for group in dirs:
        rows=read(OUT/group/"runs.json")
        s=read(OUT/group/"summary.json")
        ref=next(r for r in s if r["method"]=="feet_posture_white" and r["scenario"]=="all")
        for record in s:
            if record["scenario"]!="all" or record["method"] in ("baseline","feet_posture_white"):
                continue
            method=record["method"]
            lo,hi=paired(rows,method)
            table.append(dict(experiment=group,method=method,seeds=len({r["seed"] for r in rows}),
             scenario_rallies=record["cases"],planned=record["planned"],available=record["available"],
             common=record["common"],previous_xyz_rmse_m=ref["common_xyz_rmse_m"],
             xyz_rmse_m=record["common_xyz_rmse_m"],difference_m=record["common_xyz_rmse_m"]-ref["common_xyz_rmse_m"],
             bootstrap_difference_95_low_m=lo,bootstrap_difference_95_high_m=hi,
             previous_short_radial_rmse_m=ref["short_los_rmse_m"],short_radial_rmse_m=record["short_los_rmse_m"],
             previous_p90_m=ref["p90_rally_rmse_m"],p90_m=record["p90_rally_rmse_m"]))
    write_rows(OUT/"paired-development.csv",table)
    weak=read(OUT/"weak-pixel-development.json")
    for group in ("receiver-vector-development","receiver-pose-development","receiver-cut-development"):
        for r in read(OUT/group/"runs.json"):
            if r["weak_3px_changes"]:
                weak.extend(dict(seed=r["seed"],method=r["method"],sign=sign,**v)
                            for sign,v in zip((-1,1),r["weak_3px_changes"]))
    write_json(OUT/"paired-weak-challenge.json",weak)
    fig=Figure(figsize=(12.7,5.3),layout="constrained")
    a,b=fig.subplots(1,2)
    labels={"quadrature3":"Nonlinear hit-clock integration","external_drag":"NYCU drag dispersion",
        "passage_conditional":"Confirmed returns, truncated posterior","population_wrist":"Wrist pixel alone",
        "population_moment_vector":"Articulated arm","height_moment_vector":"Arm + estimated standing scale",
        "oracle_sign85_vector":"Arm + oracle racket-depth sign","degraded_recipient_foot":"Next receiver, degraded foot",
        "recipient_foot_pose":"Next receiver, foot + articulated arm",
        "cut_recipient_foot":"Next receiver foot, final velocity update",
        "oracle_xyz_20cm":"Next receiver, oracle 3D point"}
    selected=[next(r for r in table if r["method"]==m) for m in labels]
    y=np.arange(len(selected))
    for pos,r in zip(y,selected):
        col="#297364" if "oracle" not in r["method"] else "#ae6636"
        a.plot([r["bootstrap_difference_95_low_m"],r["bootstrap_difference_95_high_m"]],[pos]*2,c=col,lw=2)
        a.plot(r["difference_m"],pos,"o",c=col)
    a.axvline(0,c="#999",lw=.8)
    a.set(yticks=y,yticklabels=[labels[r["method"]] for r in selected],
          xlabel="Paired change in 3D RMSE vs foot-only estimator (m)",title="24 development rallies; whole-seed bootstrap")
    a.invert_yaxis()
    choices={"feet_posture_white":"Foot-only","known_passage_conditional":"Confirmed returns",
             "height_moment_vector":"Articulated arm + scale","recipient_foot":"Next receiver foot",
             "oracle_xyz_20cm":"Next receiver oracle XYZ"}
    seeds=sorted({r["seed"] for r in weak})
    for i,(method,name) in enumerate(choices.items()):
        values=[max(r["path_change_m"] for r in weak if r["method"]==method and r["seed"]==s) for s in seeds]
        b.bar(np.arange(3)+(i-2)*.15,values,.14,label=name)
    b.set(xticks=np.arange(3),xticklabels=seeds,ylabel="Largest of ±3 px path RMS changes (m)",
          title="Cold refits along the baseline's amplified pixel shape")
    b.legend(fontsize=8)
    fig.savefig(OUT/"solver-information.png",dpi=165)
    files=["badminton/depth3_rally.py","badminton/depth3_body.py","badminton/depth3_passage.py",
           "badminton/depth3_receiver.py","badminton/depth3_clock_cells.py",
           "scripts/depth3_rally_window.py","scripts/depth3_rally_window_report.py",
           "scripts/depth3_rally_develop.py","scripts/depth3_rally_clock_check.py",
           "scripts/depth3_rally_body.py","scripts/depth3_rally_weak.py","scripts/depth3_rally_receiver.py",
           "scripts/depth3_rally_report.py","scripts/depth3_rally_auxiliary_audit.py","configs/depth3/rally-drag.json"]
    write_json(OUT/"manifest.json",dict(phase="development only",seeds=[87001,87024],
        sources={f:source_digest(ROOT/f) for f in files},
        run_summaries={name:source_digest(OUT/name/"summary.json") for name in dirs+[
            "window-acquisition-development","native-acquisition-development","window-cells-development"]},
        intervals="Paired resampling of full seeds, 10000 draws. Exploratory comparisons and no multiple-testing correction."))


if __name__=="__main__":
    main()
