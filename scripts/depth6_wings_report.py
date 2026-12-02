"""Equal-phase short-shot comparisons, camera/visibility strata and independent model controls."""
from collections import defaultdict

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from badminton.reconstruct import write_json,write_rows
from scripts.depth2_evaluate import read,source_digest
from scripts.depth6_wings import CFG,OUT,ROOT
from badminton.depth6_wings import wing_case


def middle_comparisons(nominal,exact):
    methods=("baseline","feet_posture_white")
    cfg=read(CFG)
    records={**{("manual",r["seed"],r["scenario"],r["view"],r["scale"],r["method"]):r for r in nominal},
             **{("exact",r["seed"],r["scenario"],r["view"],r["scale"],r["method"]):r for r in exact}}
    summary=[]
    for view in cfg["views"]:
        for sc in cfg["scenarios"]:
            for clock in ("manual","exact"):
                for m in (*methods,"feet_white") if clock=="manual" else methods:
                    for a in cfg["wing_scales"]:
                        stats=[]
                        points=[]
                        own,plan,full_sse,full_n=0,0,0.,0
                        contacts=[]
                        for seed in cfg["development_seeds"]:
                            target=records[clock,seed,sc,view,a,m]
                            original=records[clock,seed,sc,view,1.,m]
                            keys=[(h,seed,sc,view,k,mm) for h in ("manual","exact")
                                  for k in cfg["wing_scales"] for mm in methods]
                            if m=="feet_white":
                                keys.extend(("manual",seed,sc,view,k,m) for k in cfg["wing_scales"])
                            values=target["short_xyz_and_los_squared"]
                            ref=original["short_xyz_and_los_squared"]
                            use=[i for i in range(len(values)) if all(records[key]["short_xyz_and_los_squared"][i] is not None for key in keys)]
                            err=np.array([values[i] for i in use]).reshape(-1,2)
                            base=np.array([ref[i] for i in use]).reshape(-1,2)
                            stats.append(np.r_[err.sum(axis=0),base.sum(axis=0),len(use)])
                            points.extend(err.tolist())
                            own+=target["short"]["available"]
                            plan+=len(values)
                            full_sse+=target["all_pair"]["xyz_sse"]
                            full_n+=target["all_pair"]["available"]
                            if (target.get("contact_errors_m") is not None and
                                all(s in ("ok","supported_by_neighbours") for s in target.get("status",[]))):
                                contacts.append(target["contact_errors_m"][1:])
                        stats=np.array(stats)
                        total=stats.sum(axis=0)
                        xyz,los=np.sqrt(total[:2]/total[-1])
                        rng=np.random.default_rng(876103)
                        idx=rng.integers(len(stats),size=(10000,len(stats)))
                        draw=stats[idx].sum(axis=1)
                        draw=draw[draw[:,-1]>0]
                        diff=(np.sqrt(draw[:,:2]/draw[:,-1,None])-np.sqrt(draw[:,2:4]/draw[:,-1,None]))
                        conf=np.quantile(diff,[.025,.975],axis=0)
                        p=np.sqrt(np.array(points))
                        anchor=np.sqrt(np.mean(np.asarray(contacts)**2,axis=0)) if contacts else [None,None]
                        summary.append(dict(view=view,scenario=sc,clock=clock,method=m,scale=a,
                            short_planned=plan,short_own=own,short_cross_duration_and_clock_common=int(total[-1]),
                            short_xyz_rmse_m=xyz,short_los_rmse_m=los,short_los_p90_m=np.quantile(p[:,1],.9),
                            delta_los_from_scale1_m=los-np.sqrt(total[3]/total[-1]),
                            delta_los_seed_ci95_low=conf[0,1],delta_los_seed_ci95_high=conf[1,1],
                            full_native_pair_n=full_n,full_native_pair_xyz_rmse_m=np.sqrt(full_sse/full_n),
                            fully_supported_rallies=len(contacts),hit2_xyz_rmse_m=anchor[0],hit3_xyz_rmse_m=anchor[1]))
    return summary


def geometry_stats(features):
    cfg=read(CFG)
    output=[]
    for view in cfg["views"]:
        for sc in cfg["scenarios"]:
            for a in cfg["wing_scales"]:
                g=[r for r in features if (r["view"],r["scenario"],r["scale"])==(view,sc,a)]
                for wing,index in ((0,0),(2,1)):
                    f=[r["geometry"][wing] for r in g]
                    h=[r["wing_information"][index] for r in g]
                    d=dict(view=view,scenario=sc,scale=a,wing=wing+1,
                           total_native=sum(x["native"] for x in f),total_visible=sum(x["in_image"] for x in f),
                           total_train=sum(x["training"] for x in f))
                    for k in ("duration_s","apex_m","observation_span_s","largest_gap_including_ends_s","launch_speed_m_s"):
                        d["median_"+k]=float(np.median([x[k] for x in f]))
                    for k in ("los_sd_m","los_sd_with_clock_m","condition_number","clock_los_sd_m","anchor_training_gap_s"):
                        finite=[x[k] for x in h if x[k] is not None]
                        d["median_"+k]=float(np.median(finite)) if finite else None
                    d["minimum_rank"]=min(x["rank"] for x in h)
                    output.append(d)
    return output


def oracle_stats(rows):
    cfg=read(CFG)
    out=[]
    for v in cfg["views"]:
        for a in cfg["wing_scales"]:
            for m in ("baseline","feet_posture_white"):
                for tag in ("ordinary","camera","drag","camera_drag"):
                    group=[r for r in rows if (r["view"],r["method"],r["scale"],r["model"])==(v,m,a,tag)]
                    n=sum(r["common_short"]["available"] for r in group)
                    out.append(dict(view=v,scale=a,method=m,model=tag,common_short=n,planned=sum(r["short"]["planned"] for r in group),
                            short_los_rmse_m=np.sqrt(sum(r["common_short"]["los_sse"] for r in group)/n),
                            short_xyz_rmse_m=np.sqrt(sum(r["common_short"]["xyz_sse"] for r in group)/n)))
    return out


def weak_stats(rows,full):
    cfg=read(CFG)
    by=defaultdict(list)
    for r in rows:
        key=r["view"],r["scenario"],r["scale"],r["method"],r["seed"]
        by[key].append(r)
    out=[]
    for (v,s,a,m,seed),g in by.items():
        d=dict(view=v,scenario=s,scale=a,method=m,seed=seed)
        for part in ("all","short"):
            values=[np.sqrt(r[part+"_pair"]["xyz_sse"]/r[part+"_pair"]["available"]) for r in g if r[part+"_pair"]["available"]]
            d[part+"_maximum_transferred_m"]=max(values) if values else None
            d[part+"_minimum_pair_n"]=min(r[part+"_pair"]["available"] for r in g)
            d[part+"_planned"]=g[0][part]["planned"]
        out.append(d)
    fullout=[]
    for r in full:
        if r["status"]!="ok":
            continue
        for aim in ("whole","reported_short"):
            g=[x for x in r["records"] if x["aim"]==aim]
            d=dict(view=r["view"],scale=r["scale"],method=r["method"],aim=aim,
                   training=r["raw_training"],planned=r["planned"],local_gain=g[0]["local_searched_gain_m_per_px"],
                   max_halfstep_relative=max(r["halfstep_relative_errors"]))
            for part in ("all","short"):
                d[part+"_available_min"]=min(x[part]["available"] for x in g)
                d[part+"_max_rms_m"]=max(np.sqrt(x[part]["xyz_sse"]/x[part]["available"]) for x in g if x[part]["available"])
            d["clipped_observation_total_both_signs"]=sum(x.get("clipped_centers",0) for x in g)
            fullout.append(d)
    return out,fullout


def graph(middle,geo,dynamics):
    cfg=read(CFG)
    fig=Figure(figsize=(15.5,8.1),layout="constrained")
    ax=fig.subplots(2,3)
    colors=["#975335","#276888"]
    for i,v in enumerate(cfg["views"]):
        name="Fuzhou" if i==0 else "Oblique"
        for j,sc in enumerate(cfg["scenarios"]):
            sel=[r for r in middle if (r["view"],r["scenario"],r["method"],r["clock"])==(v,sc,"feet_posture_white","manual")]
            ax[0,0].plot([r["scale"] for r in sel],[r["short_los_rmse_m"] for r in sel],
                         "o-" if j==0 else "s--",color=colors[i],label=f"{name}, {sc}")
        for wing in (1,3):
            g=[r for r in geo if (r["view"],r["wing"],r["scenario"])==(v,wing,"manual_clean")]
            style="o-" if wing==1 else "s--"
            label=f"{name}, flight {wing}"
            for axis,field,factor in ((ax[0,1],"median_los_sd_m",1),(ax[0,2],"median_largest_gap_including_ends_s",1),
                                      (ax[1,0],"total_train",1/6),(ax[1,1],"median_los_sd_with_clock_m",1)):
                axis.plot([r["scale"] for r in g],[r[field]*factor for r in g],style,color=colors[i],label=label)
    for model in ("ordinary","camera","drag","camera_drag"):
        g=[r for r in dynamics if (r["view"],r["method"],r["model"])==("stage4_oblique","feet_posture_white",model)]
        ax[1,2].plot([r["scale"] for r in g],[r["short_los_rmse_m"] for r in g],"o-",label=model)
    for axis,title in zip(ax.ravel(),("Middle-flight LOS RMSE (m)","Ideal wing endpoint LOS SD (m)","Longest gap incl. endpoints (s)",
             "Mean fitted centers per wing","Ideal LOS SD incl. clock shift (m)","Combined pressure, model oracle LOS RMSE (m)")):
        axis.set_title(title,fontsize=11)
        axis.set_xticks([1,1.5,2],["1×","1.5×","2×"])
        axis.grid(axis="y",alpha=.25)
    ax[0,0].legend(fontsize=7)
    ax[0,1].legend(fontsize=7)
    ax[1,2].legend(fontsize=7)
    fig.savefig(OUT/"duration-and-visible-information.png",dpi=145)


def visibility_figure():
    fig=Figure(figsize=(10.4,6.3),layout="constrained")
    axes=fig.subplots(2,2)
    for j,view in enumerate(("fuzhou","stage4_oblique")):
        for i,scale in enumerate((1.,2.)):
            c,_,_=wing_case(87001,"manual_clean",scale,view)
            ax=axes[j,i]
            w,h=c.true_camera.image_size
            uv=c.true_camera.project(c.true_states[:,:3])
            ax.add_patch(Rectangle((0,0),w,h,facecolor="#edf1ed",edgecolor="#566758",linewidth=1.5))
            for owner,color in enumerate(("#246689","#b6562d","#379479")):
                idx=c.owner==owner
                obs=idx&c.fit_mask
                ax.plot(uv[idx,0],uv[idx,1],"--",color=color,linewidth=1,alpha=.75)
                ax.scatter(c.observations.uv[obs,0],c.observations.uv[obs,1],s=10,color=color,label=f"Flight {owner+1}")
            ax.set_xlim(-20,w+20)
            ax.set_ylim(h+20,min(-30.,uv[:,1].min()-20))
            ax.set_aspect("equal")
            ax.set_title(f'{"Fuzhou" if j==0 else "Stage 4 oblique"}, wing duration {scale:g}×')
            ax.set_xlabel("Image u (px)")
            ax.set_ylabel("Image v (px)")
    axes[0,0].legend(fontsize=7,loc="lower left")
    fig.savefig(OUT/"native-visible-wings.png",dpi=145)


def shrinkage_stats(rows):
    cfg=read(CFG)
    stats=[]
    for view in cfg["views"]:
        for sc in cfg["scenarios"]:
            for scale in cfg["wing_scales"]:
                for m in ("fixed","hierarchical_dates"):
                    g=[r for r in rows if (r["view"],r["scenario"],r["scale"],r["method"])==(view,sc,scale,m)]
                    n=sum(r["common_short"]["available"] for r in g)
                    full=sum(r["common_all"]["available"] for r in g)
                    stats.append(dict(view=view,scenario=sc,scale=scale,method=m,common_short=n,common_all=full,
                        short_los_rmse_m=np.sqrt(sum(r["common_short"]["los_sse"] for r in g)/n),
                        full_xyz_rmse_m=np.sqrt(sum(r["common_all"]["xyz_sse"] for r in g)/full),
                        log_drag_rmse=np.sqrt(np.mean([np.log(np.array(r["estimated_drag_per_m"])/r["true_drag_per_m"])**2 for r in g]))))
    return stats


def main():
    nominal=read(OUT/"nominal.json")
    exact=read(OUT/"exact-clock-oracle.json")
    middle=middle_comparisons(nominal,exact)
    geo=geometry_stats(read(OUT/"acquisition-information.json"))
    dyn=oracle_stats(read(OUT/"model-oracle.json"))
    probes,full=weak_stats(read(OUT/"transferred-weak.json"),read(OUT/"full-direction/summary.json"))
    shrunk=shrinkage_stats(read(OUT/"historical-shrinkage.json"))
    for f,data in (("short-matched",middle),("visibility-information",geo),("model-oracle-summary",dyn),
                   ("phase-probes",probes),("full-probes",full),("historical-shrinkage-summary",shrunk)):
        write_rows(OUT/(f+".csv"),data)
    graph(middle,geo,dyn)
    visibility_figure()
    src=["configs/depth6/wings.json","badminton/depth6_wings.py","badminton/depth6_wing_information.py",
         "scripts/depth6_wings.py","scripts/depth6_wings_exact.py","scripts/depth6_wings_weak.py",
         "scripts/depth6_wings_model_oracle.py","scripts/depth6_wings_report.py","scripts/depth6_wings_drag.py",
         "scripts/depth6_wings_audit.py",
         "badminton/depth2_cases.py","badminton/rally.py","badminton/depth2_rally.py","scripts/depth4_pixel_audit.py"]
    write_json(OUT/"manifest.json",dict(source_hashes={p:source_digest(ROOT/p) for p in src},
        result_hashes={p.name:source_digest(p) for p in OUT.glob("*.json") if p.name!="manifest.json"},
        scope="Six original development seeds. Each camera/clock/stress kept separate. No independent test seeds."))


if __name__=="__main__":
    main()
