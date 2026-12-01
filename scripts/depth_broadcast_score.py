"""Score all predeclared real broadcast arms at the same native coordinates."""
import csv
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from badminton.camera import Camera
from badminton.court import net_height
from badminton.posterior import flight_states
from badminton.reconstruct import write_json
from scripts.depth_broadcast_features import CFG, OUT, ROOT, read_json
from scripts.stage7a_real_net import summary


def reference_pixels(tag):
    movie=ROOT/read_json(ROOT/"configs/stage7/video.json")["test"][tag]
    info=read_json(ROOT/"configs/stage7/real_events.json")[tag]
    uv=np.full((info["frames"],2),np.nan)
    with (movie.parent.parent/"csv"/(movie.stem+"_ball.csv")).open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["Visibility"])==1:
                uv[int(row["Frame"])]=[float(row["X"]),float(row["Y"])]
    return uv


def stats(error):
    valid=np.isfinite(error)
    return dict(n=len(error),available=int(valid.sum()),missing=int((~valid).sum()),
                sum_sq_px2=float(error[valid].sum()),available_rmse_px=float(np.sqrt(error[valid].mean())) if valid.any() else None,
                full_rmse_px=float(np.sqrt(error.mean())) if len(error) and valid.all() else None)


def project(fit):
    xyz=np.array(fit["position_m"],float)
    ok=np.isfinite(xyz).all(axis=1)
    uv=np.full((len(xyz),2),np.nan)
    if ok.any():
        uv[ok]=Camera.from_dict(fit["camera"]).project(xyz[ok])
    return uv


def score_tag(tag):
    features=read_json(OUT/"features"/(tag+".json"))
    fits={m:read_json(OUT/"fits"/f"{tag}-{m}.json") for m in CFG["methods"]}
    uv=reference_pixels(tag)
    time=np.array(fits["reviewed_end"]["times_s"])
    held=np.isfinite(uv).all(axis=1) & (np.arange(len(time))%4==2)
    active=(time>=features["contacts"][0]["time_s"]-1e-7) & (time<=features["reviewed_terminal"]["time_s"]+1e-7)
    target=held & active
    errors={m:((project(f)-uv)**2).sum(axis=1) for m,f in fits.items()}
    old=read_json(ROOT/"results/stage7b/rallies"/(tag+".json"))["fit"]
    errors["frozen_7b"]=((project(old)-uv)**2).sum(axis=1)
    with (ROOT/"results/stage7a/real"/(tag+".csv")).open(encoding="utf-8-sig",newline="") as stream:
        rows=[r for r in csv.DictReader(stream) if r["variant"]=="joint_terminal"]
    errors["frozen_7a"]=np.array([float(r["holdout_sse_px2"]) if r["holdout_sse_px2"] else np.nan for r in rows])
    # Full automatic stage 7B sometimes has zero available predictions; its
    # archived failures must not empty everyone else's formal common support.
    common=target & np.logical_and.reduce([np.isfinite(errors[m]) for m in CFG["methods"]])
    base_xyz=np.array(fits["reviewed_end"]["position_m"],float)
    row={}
    for mode,sse in errors.items():
        paired=target & np.isfinite(sse) & np.isfinite(errors["reviewed_end"])
        out=dict(expected=stats(sse[target]),same_new_methods=stats(sse[common]),
                 pair_vs_reviewed_end=dict(candidate=stats(sse[paired]),benchmark=stats(errors["reviewed_end"][paired])),
                 post_end_predictions=int(np.logical_and.reduce((np.isfinite(sse),held,time>features["reviewed_terminal"]["time_s"]+1e-7)).sum()))
        if mode in fits:
            fit=fits[mode]
            if any(i%4==2 for i in fit["fit_frame_ids"]):
                raise AssertionError("Evaluation centre fed to solver")
            supported=np.array(fit["segment_status"])=="ok"
            sd=np.asarray(fit["contact_ray_sd_m"],float)
            xyz=np.array(fit["position_m"],float)
            eligible=target & np.isfinite(xyz).all(axis=1) & np.isfinite(base_xyz).all(axis=1)
            delta=xyz[eligible]-base_xyz[eligible]
            rays=base_xyz[eligible]-Camera.from_dict(fit["camera"]).center
            rays/=np.linalg.norm(rays,axis=1,keepdims=True)
            rd=(rays*delta).sum(axis=1)
            out.update(segments=dict(Counter(fit["segment_status"])),net=summary(fit["net"]),
                       known_net=summary(fit["net"][int(features["left_censored"]):]),
                       ray_sd_m=sd[supported & np.isfinite(sd)].tolist(),same_frame_displacement=dict(
                       n=len(rd),radial_sq_m2=float(rd@rd),transverse_sq_m2=float(np.sum((delta-rd[:,None]*rays)**2))),
                       terminal_kind=fit["terminal_kind"],terminal_time_s=fit["terminal_time_s"])
        row[mode]=out
    widths=[r for r in fits["reviewed_end"]["window_depth_widths"] if r is not None]
    return row,widths


def pool(records):
    n=sum(r["n"] for r in records)
    available=sum(r["available"] for r in records)
    sse=sum(r["sum_sq_px2"] for r in records)
    return dict(n=n,available=available,missing=n-available,
                available_rmse_px=(sse/available)**.5 if available else None,
                full_rmse_px=(sse/n)**.5 if n and available==n else None)


def aggregate(cases):
    result={}
    for m in next(iter(cases.values())):
        rows=[r[m] for r in cases.values()]
        out={k:pool([r[k] for r in rows]) for k in ("expected","same_new_methods")}
        out["pair_vs_reviewed_end"]={k:pool([r["pair_vs_reviewed_end"][k] for r in rows]) for k in ("candidate","benchmark")}
        out["post_end_predictions"]=sum(r["post_end_predictions"] for r in rows)
        if m in CFG["methods"]:
            sd=[s for r in rows for s in r["ray_sd_m"]]
            out["median_conditional_ray_sd_m"]=float(np.median(sd)) if sd else None
            out["segments"]=dict(sum((Counter(r["segments"]) for r in rows),Counter()))
            for key in ("net","known_net"):
                out[key]=dict(sum((Counter(r[key]["counts"]) for r in rows),Counter()))
            minima=[r["net"]["lowest_m"] for r in rows if r["net"]["lowest_m"] is not None]
            out["min_clearance_m"]=min(minima) if minima else None
            disps=[r["same_frame_displacement"] for r in rows]
            n=sum(r["n"] for r in disps)
            out["difference_vs_benchmark_m"]={k:(sum(r[k+"_sq_m2"] for r in disps)/n)**.5 if n else None
                                             for k in ("radial","transverse")}
        result[m]=out
    return result


def plot(widths):
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    ax=axes[0]
    for m,label,color in (("reviewed_end","End benchmark","#666666"),("wrist_reach","Wrist reach","#ba5a31"),
                          ("feasible_passage","Wrist + feasible net","#217b70")):
        fit=read_json(OUT/"fits"/f"bangkok_1_03_02-{m}.json")
        for j in (7,8):
            if fit["segment_status"][j]!="ok":
                continue
            t=np.linspace(0,fit["contact_times_s"][j+1]-fit["contact_times_s"][j],80)
            xyz=flight_states(fit["launches"][j],t,fit["k_m_inv"][j])
            ax.plot(xyz[:,0],xyz[:,2],color=color,label=label if j==7 else None,ls="-" if j==7 else "--")
    ax.plot([0,0],[0,net_height(0)],color="black",lw=2)
    ax.set(xlabel="Court longitudinal position (m)",ylabel="Model height (m)",title="Bangkok 3–2, strokes 8 and 9")
    ax.legend(fontsize=8)
    ax=axes[1]
    x=[r["foot_m"] for r in widths]; y=[r["foot_and_wrist_m"] for r in widths]
    ax.scatter(x,y,color="#217b70",alpha=.65,s=23)
    lim=max(x)*1.04
    ax.plot([0,lim],[0,lim],color="gray",ls=":")
    ax.set(xlim=(-.1,lim),ylim=(-.1,lim),xlabel="Foot envelope along ray (m)",ylabel="Intersection with wrist reach (m)",
           title=f"Working geometric sets, {len(x)} contact rays")
    fig.savefig(OUT/"broadcast.png",dpi=160)
    plt.close(fig)


def main():
    cases,widths={},[]
    for tag in CFG["rallies"]:
        cases[tag],w=score_tag(tag)
        widths.extend(w)
    report=dict(all=aggregate(cases),by_match={group:aggregate({k:cases[k] for k in tags}) for group,tags in CFG["groups"].items()},
                cases=cases,ray_support=dict(n=len(widths),foot_median_m=float(np.median([r["foot_m"] for r in widths])),
                    joint_median_m=float(np.median([r["foot_and_wrist_m"] for r in widths])),
                    empty_foot=sum(r["foot_m"]==0 for r in widths),empty_joint=sum(r["foot_and_wrist_m"]==0 for r in widths)))
    write_json(OUT/"summary.json",report)
    plot(widths)


if __name__=="__main__":
    main()
