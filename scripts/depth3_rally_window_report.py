"""Summarize matched native-point recovery and evaluate the newly visible side of each hit."""
from collections import defaultdict

import numpy as np
from matplotlib.figure import Figure

from badminton.depth2_cases import create_case
from badminton.reconstruct import write_json,write_rows
from scripts.depth2_evaluate import read
from scripts.depth3_rally_develop import OUT
from scripts.depth3_rally_window import reacquire


def table(group):
    n=sum(r["common"] for r in group)
    ns=sum(r["short"] for r in group)
    clock=np.concatenate([r["clock_errors_ms"] for r in group])
    return dict(cases=len(group),common=n,xyz_rmse_m=np.sqrt(sum(r["xyz_sse"] for r in group)/n),
                short_los_rmse_m=np.sqrt(sum(r["short_los_sse"] for r in group)/ns),
                clock_mae_ms=np.mean(abs(clock)),clock_rmse_ms=np.sqrt(np.mean(clock**2)))


def coords(rows,method):
    groups=defaultdict(list)
    for r in rows:
        if r["method"]==method:
            groups[r["seed"],r["schedule"]].append(r)
    schedules=list(dict.fromkeys(k[1] for k in groups))
    seeds=sorted(set(k[0] for k in groups))
    scores=np.array([[[sum(x["xyz_sse"] for x in groups[s,a]),sum(x["common"] for x in groups[s,a])]
                       for a in schedules] for s in seeds])
    idx=np.random.default_rng(887120).integers(len(seeds),size=(10000,len(seeds)))
    draw=scores[idx].sum(axis=1)
    delta=np.sqrt(draw[:,1,0]/draw[:,1,1])-np.sqrt(draw[:,0,0]/draw[:,0,1])
    return np.quantile(delta,[.025,.975]).tolist()


def main():
    directory=OUT/"window-audit"
    directory.mkdir(exist_ok=True)
    summary=[]
    stability=[]
    ownership=[]
    intervals=[]
    manual_cases={}
    for dirname,scope in (("window-acquisition-development","window"),("native-acquisition-development","all_visible")):
        rows=read(OUT/dirname/"runs.json")
        tests=read(OUT/dirname/"perturbations.json")
        for schedule in ("old",scope):
            for method in ("baseline","feet_posture_white"):
                for subset in ("all","nonempty","even_uniform_pixels","odd_precise_neighbours"):
                    group=[r for r in rows if r["schedule"]==schedule and r["method"]==method
                           and (subset=="all" or subset=="nonempty" and r["added_points"]>0
                                or subset=="even_uniform_pixels" and r["seed"]%2==0
                                or subset=="odd_precise_neighbours" and r["seed"]%2==1)]
                    summary.append(dict(study=scope,schedule=schedule,method=method,subset=subset,**table(group)))
                for scenario in ("manual_clean","combined"):
                    group=[r for r in rows if r["schedule"]==schedule and r["method"]==method and r["scenario"]==scenario]
                    misses=n=0
                    for r in group:
                        key=r["seed"],scenario
                        if key not in manual_cases:
                            manual_cases[key]=create_case(*key)
                        c=manual_cases[key]
                        _,added=reacquire(c,scope)
                        estimated=c.true_contact_times[1:]+np.asarray(r["clock_errors_ms"])/1000
                        owner=np.searchsorted(estimated,c.score_time[added],side="right")
                        misses+=np.count_nonzero(owner!=c.owner[added])
                        n+=int(added.sum())
                    ownership.append(dict(study=scope,schedule=schedule,method=method,scenario=scenario,reacquired=n,wrong_owner=int(misses)))
                for scenario in ("manual_clean","occlusion","combined"):
                    group=[r for r in tests if (r["schedule"],r["method"],r["scenario"],r["pattern"])==
                           (schedule,method,scenario,"independent_jitter")]
                    for filter_name,arm in (("all",group),("changed_input_only",[r for r in group if r["added_points"]])):
                        n=sum(r["common"] for r in arm)
                        if n:
                            stability.append(dict(study=scope,schedule=schedule,method=method,scenario=scenario,
                                 group=filter_name,cases=len(arm),matched=n,planned=sum(r["planned"] for r in arm),
                                 available=sum(r["available"] for r in arm),
                                 rms_m=np.sqrt(sum(r["path_change_sse"] for r in arm)/n),
                                 p90_m=np.quantile([r["path_change_m"] for r in arm if r["common"]],.9)))
        for method in ("baseline","feet_posture_white"):
            lo,hi=coords(rows,method)
            intervals.append(dict(study=scope,method=method,delta_lo_m=lo,delta_hi_m=hi))
    write_rows(directory/"summary.csv",summary)
    write_rows(directory/"jitter.csv",stability)
    write_json(directory/"assignment.json",ownership)
    write_json(directory/"bootstrap.json",intervals)
    f=Figure(figsize=(10,3.7),layout="constrained")
    axs=f.subplots(1,3)
    for ax,(metric,label) in zip(axs,(("xyz_rmse_m","3D RMSE (m)"),("short_los_rmse_m","Short-flight LOS RMSE (m)"),
                                      ("clock_rmse_ms","Contact-window RMSE (ms)"))):
        for i,method in enumerate(("baseline","feet_posture_white")):
            values=[]
            for study,schedule in (("window","old"),("window","window"),("all_visible","all_visible")):
                item=next(r for r in summary if (r["study"],r["schedule"],r["method"],r["subset"])==
                          (study,schedule,method,"all"))
                values.append(item[metric])
            ax.bar(np.arange(3)+(i-.5)*.34,values,.34,label="Baseline" if i==0 else "Depth2 selected")
        ax.set(xticks=np.arange(3),xticklabels=["Guard","Manual\nwindow","Native\nvisible"],ylabel=label)
    axs[0].legend(fontsize=8)
    f.savefig(directory/"acquisition.png",dpi=160)


if __name__=="__main__":
    main()
