"""Common-time summaries, file checks, and figures for sparse second-view pilots."""
import csv
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from badminton.depth2_cases import ROOT
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest


OUT = ROOT/"results/depth7/sparse-view"


def pooled(rows):
    available=sum(r["available"] for r in rows)
    short=sum(r["short_available"] for r in rows)
    return dict(cases=len(rows),planned=sum(r["planned"] for r in rows),available=available,
                xyz_rmse_m=float(np.sqrt(sum(r["xyz_sse"] for r in rows)/available)),
                los_rmse_m=float(np.sqrt(sum(r["los_sse"] for r in rows)/available)),
                short_available=short,short_planned=sum(r["short_planned"] for r in rows),
                short_los_rmse_m=float(np.sqrt(sum(r["short_los_sse"] for r in rows)/short)))


def main():
    rows=read(OUT/"runs.json")
    challenges=read(OUT/"challenges.json")
    clocks=read(OUT/"clock-controls.json")["rows"]
    designs=read(OUT/"designs.json")
    full=read(OUT/"augmented-challenge.json")
    protocol=read(OUT/"protocol.json")
    mismatches={p:(h,source_digest(ROOT/p)) for p,h in protocol["source_hashes"].items() if h!=source_digest(ROOT/p)}
    if mismatches:
        raise AssertionError(mismatches)
    assert all(r["available"]==r["planned"] for r in rows+challenges+clocks)
    assert all(all(r["visible"]) for r in designs)
    cfg=protocol["config"]
    accuracy=[]
    for sc in cfg["scenarios"]:
        accuracy.append(dict(scenario=sc,clock_sd_s=0.,packet_size=0,**pooled([r for r in rows if r["scenario"]==sc and r["method"]=="mono"])))
        for sd in cfg["clock_sd_s"]:
            for size in cfg["packet_sizes"]:
                group=[r for r in rows if r["scenario"]==sc and r["packet_size"]==size and r["clock_sd_s"]==sd]
                accuracy.append(dict(scenario=sc,clock_sd_s=sd,packet_size=size,**pooled(group)))
    sensitivity=[]
    for seed in cfg["development_seeds"]:
        for size,sd in [(0,0.)]+[(n,c) for c in cfg["clock_sd_s"] for n in cfg["packet_sizes"]]:
            group=[r for r in challenges if r["seed"]==seed and r["packet_size"]==size and r["clock_sd_s"]==sd]
            assert len(group)==4
            sensitivity.append(dict(seed=seed,packet_size=size,clock_sd_s=sd,
                maximum_tested_rms_m=max(r["path_change_m"] for r in group),
                maximum_point_m=max(r["maximum_point_change_m"] for r in group),
                planned=sum(r["planned"] for r in group),available=sum(r["available"] for r in group)))
    timing=[]
    for sc in cfg["scenarios"]:
        for sd in cfg["clock_sd_s"][1:]:
            for size in cfg["packet_sizes"]:
                for handling in ("estimate_offset","ignore_offset","known_offset_oracle"):
                    group=[r for r in (rows if handling=="estimate_offset" else clocks) if r["scenario"]==sc
                           and r["clock_sd_s"]==sd and r["packet_size"]==size and
                           (handling=="estimate_offset" or r["handling"]==handling)]
                    timing.append(dict(scenario=sc,clock_sd_s=sd,packet_size=size,handling=handling,**pooled(group)))
    for name,group in (("accuracy",accuracy),("sensitivity",sensitivity),("timing",timing)):
        with (OUT/(name+".csv")).open("w",newline="",encoding="utf-8") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(group[0]))
            writer.writeheader()
            writer.writerows(group)
    write_json(OUT/"summary.json",dict(accuracy=accuracy,sensitivity=sensitivity,timing=timing,
        full_directions=[{k:r[k] for k in ("source","amplitude_px","sign","path_change_m","maximum_point_change_m","available","planned")}
                         for r in full["records"]],
        actual_clock_offsets_s=[dict(seed=r["seed"],scenario=r["scenario"],sigma=r["clock_sd_s"],actual=r["actual_shared_offset_s"]) for r in designs],
        all_60_nominal_coverage=[sum(r["available"] for r in rows),sum(r["planned"] for r in rows)],
        all_120_transferred_challenge_coverage=[sum(r["available"] for r in challenges),sum(r["planned"] for r in challenges)],
        maximum_seam_m=max(r.get("max_seam_m",0.) for r in rows),
        source_hashes={p:source_digest(ROOT/p) for p in ["scripts/depth7_sparse_report.py","badminton/depth7_sparse_view.py"]}))
    fig=Figure(figsize=(12,7),layout="constrained")
    axes=fig.subplots(2,2)
    for ax,sc in zip(axes[0],cfg["scenarios"]):
        base=next(r["xyz_rmse_m"] for r in accuracy if r["scenario"]==sc and r["packet_size"]==0)
        ax.axhline(base,color="#555",ls="--",label="Monocular")
        for sd in cfg["clock_sd_s"]:
            group=[r for r in accuracy if r["scenario"]==sc and r["clock_sd_s"]==sd and r["packet_size"]]
            ax.plot([r["packet_size"] for r in group],[r["xyz_rmse_m"] for r in group],"o-",label=f"Clock SD {1000*sd:g} ms")
        ax.set(title=sc+" (3 development rallies)",xlabel="Additional second-view frames",ylabel="3D position RMSE (m)",xticks=[1,2,3])
        ax.legend(fontsize=8)
    ax=axes[1,0]
    for seed in cfg["development_seeds"]:
        group=[r for r in sensitivity if r["seed"]==seed and (r["clock_sd_s"]==.005 or not r["packet_size"])]
        group.sort(key=lambda r:r["packet_size"])
        ax.plot([r["packet_size"] for r in group],[r["maximum_tested_rms_m"] for r in group],"o-",label=str(seed))
    ax.set(title="Archived left-view 3 px shapes, 5 ms clock SD",xlabel="Additional second-view frames",ylabel="Maximum tested path RMS change (m)",xticks=[0,1,2,3])
    ax.legend(fontsize=8)
    ax=axes[1,1]
    for source in ("left_only","both_views"):
        group=[max(r["path_change_m"] for r in full["records"] if r["source"]==source and r["amplitude_px"]==a) for a in (1,2,3)]
        ax.plot([1,2,3],group,"o-",label=source)
    ax.set(title="New directions of augmented estimator, 87001",xlabel="Maximum displacement of each ball center (px)",
           ylabel="Maximum signed path RMS change (m)",xticks=[1,2,3])
    ax.legend(fontsize=8)
    fig.savefig(OUT/"sparse-view-value.png",dpi=160)
    # Show the worst single-time change so that a small path RMS is not mistaken
    # for a bound at every frame.
    fig=Figure(figsize=(10,3.5),layout="constrained")
    left,right=fig.subplots(1,2)
    reference=np.array(full["nominal"]["prediction_m"])
    for source in ("left_only","both_views"):
        row=max((r for r in full["records"] if r["source"]==source and r["amplitude_px"]==3),key=lambda r:r["maximum_point_change_m"])
        with np.load(OUT/"augmented-jacobian.npz",allow_pickle=False) as ar:
            times=ar["score_time_s"]
        left.plot(times,np.linalg.norm(np.array(row["prediction_m"])-reference,axis=1),label=source)
    selected=next(d for d in designs if d["seed"]==87001 and d["scenario"]=="manual_clean" and d["clock_sd_s"]==.005)
    for t in selected["times_s"]:
        left.axvline(t,color="gray",ls=":",alpha=.5)
    left.set(xlabel="Native time (s)",ylabel="3D displacement (m)",title="Worst-point signed 3 px responses")
    left.legend(fontsize=8)
    right.plot(reference[:,0],reference[:,2],label="Nominal trajectory")
    for number,index in enumerate(selected["indices"],1):
        right.plot(reference[index,0],reference[index,2],"o",color="#b45b36")
        right.annotate(str(number),reference[index,[0,2]],xytext=(5,5),textcoords="offset points")
    right.set(xlabel="Court length coordinate (m)",ylabel="Height (m)",title="Frame order chosen from monocular inputs")
    fig.savefig(OUT/"sparse-view-local-failure.png",dpi=160)


if __name__=="__main__":
    main()
