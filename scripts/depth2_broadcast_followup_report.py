"""Summarize matched ground-anchor predictions, end-to-end ROI challenges and replay integrity."""
import numpy as np
from matplotlib.figure import Figure

from badminton.camera import Camera
from badminton.replay_data import broadcast_samples
from scripts.depth2_broadcast_features import OUT,ROOT,read_json,write_json
from scripts.depth2_broadcast_ground import DEST,SPEC
from scripts.depth2_broadcast_oblique import SPEC as OBL,record
from scripts.depth2_broadcast_recovery_score import labels
from scripts.stage75_real_review import native_track
from scripts.validate_stage9a_data import verify_variant


def matched_ground():
    results={}
    for group in ("development","transfer"):
        matches=[]
        for tag in SPEC[group]:
            fits=[read_json(DEST/"fits"/(tag+"-"+name+".json")) for name in ("warm","ground")]
            old,new = fits
            t=np.array(old["times_s"])
            ref=native_track(ROOT/record(tag)[0]["video"],len(t)) if tag in OBL["development"]+OBL["confirmation"] else labels(tag,len(t))[0]
            panel=(t>=old["contacts"][0]["time_s"]-1e-7)&(t<=old["reviewed_terminal"]["time_s"]+1e-7)&(np.arange(len(t))%4==2)&np.isfinite(ref).all(1)
            positions=[np.array(f["position_m"],float) for f in fits]
            cams=[Camera.from_dict(f["camera"]) for f in fits]
            old_ok,new_ok=[np.isfinite(p).all(1) for p in positions]
            ok=old_ok&new_ok&panel
            errors=[float(((c.project(p[ok])-ref[ok])**2).sum()) for c,p in zip(cams,positions)]
            delta=positions[1][ok]-positions[0][ok]
            ray=positions[0][ok]-cams[0].center
            ray/=np.linalg.norm(ray,axis=1,keepdims=True)
            radial=np.sum(delta*ray,axis=1)
            matches.append(dict(tag=tag,panel_n=int(panel.sum()),common=int(ok.sum()),lost=int((panel&old_ok&~new_ok).sum()),
                                gained=int((panel&new_ok&~old_ok).sum()),old_sse=errors[0],new_sse=errors[1],
                                radial_delta_rms_m=float(np.sqrt(np.mean(radial**2)))))
        common=sum(x["common"] for x in matches)
        results[group]=dict(cases=matches,common=common,old_rmse_px=(sum(x["old_sse"] for x in matches)/common)**.5,
                            new_rmse_px=(sum(x["new_sse"] for x in matches)/common)**.5)
    return results


def make_plot():
    dev=read_json(DEST/"development.json"); transfer=read_json(DEST/"transfer.json")
    fig=Figure(figsize=(11.2,4.7),layout="constrained")
    ax,bx=fig.subplots(1,2)
    for j,tag in enumerate(SPEC["development"]+SPEC["transfer"]):
        rows=[x for x in dev+transfer if x["tag"]==tag]
        levels=[x["landing_error_m"] for x in rows]
        ax.plot(levels,[j,j],color="#9ca9af",zorder=1)
        ax.scatter(levels[0],j,s=38,label="Warm control" if j==0 else None,color="#a96734")
        ax.scatter(levels[1],j,s=38,label="Automatic ground-window RGB" if j==0 else None,color="#008778")
    shortnames=["Kapal*","Victor*","Yonex*","Test M1 / 05–02","Test M1 / 05–03","Test M2 / 03–03",
                "Test M2 / 04–04","Pro M2 / 00–02","Pro M2 / 02–03"]
    ax.set(yticks=range(len(shortnames)),yticklabels=shortnames,xlabel="Ground-position discrepancy (m)")
    ax.invert_yaxis();ax.axhline(4.5,color="#9da5ad",ls=":",lw=.7);ax.legend(fontsize=8)
    ax.set_title("Final landing vs source pixel on floor")
    rgb=read_json(OUT/"rgb"/"finite-refits.json")["changes"]
    baseline=read_json(OUT/"stability-development.json")["rows"]
    tag="fuzhou_3_07_05"
    for region,style in (("global","-"),("short_flight","--")):
        for src,color,label in ((baseline,"#a96734","Raw"),(rgb,"#008778","Remeasured ROI")):
            values=[]
            for amp in (1,2,3):
                rows=[r for r in src if r["tag"]==tag and r["region"]==region and
                      abs(r.get("amplitude_px",r.get("signed_amplitude_px")))==amp]
                values.append(max(r.get("p90_m",r.get("xyz_p90_m")) for r in rows))
            bx.plot([1,2,3],values,style,marker="o",color=color,label=label+" / "+region)
    bx.set(title="Fuzhou 3–07–05, full cold refits",xlabel="Prescribed detection displacement (px)",ylabel="Worst directional 3D P90 change (m)",xticks=[1,2,3])
    bx.legend(fontsize=8);bx.grid(alpha=.2)
    fig.savefig(OUT/"ground-rgb.png",dpi=160)


def plot_competition():
    folder=OUT/"rgb"/"competition"
    tag="bangkok_1_03_02"
    if not (folder/"decomposition.json").is_file():
        return
    fig=Figure(figsize=(11,4.3),layout="constrained")
    ax,bx=fig.subplots(1,2)
    for suffix,name,color,style in (("nominal-selected","Original centres","#89939b",":"),
                            ("challenge-selected","Shifted, lower cost","#007c79","-"),
                            ("challenge-alternative","Shifted, other start","#b66539","--")):
        f=read_json(folder/(tag+"-"+suffix+".json"))
        positions=np.array(f["position_m"],float)
        distance=np.linalg.norm(positions-np.array(f["camera"]["center_world_m"]),axis=1)
        frames=np.arange(len(distance))
        use=(frames>=318)&(frames<=344)
        ax.plot(frames[use],distance[use],style,color=color,label=name)
    ax.axvline(330,ls=":",color=".35",lw=1)
    ax.set(xlabel="Original video frame",ylabel="Distance to camera (m)",title="Same perturbed input, two different fits")
    ax.legend(fontsize=8)
    rows=read_json(folder/"decomposition.json")["fixed_video_times"]
    x=np.arange(len(rows))
    bx.bar(x-.2,[r["time_component_ray_m"] for r in rows],width=.38,label="Elapsed-time component",color="#007c79")
    bx.bar(x+.2,[r["state_component_ray_m"] for r in rows],width=.38,label="Equal-age state component",color="#b66539")
    bx.scatter(x,[r["signed_radial_m"] for r in rows],marker="D",color="#25364b",label="Observed sum",s=34)
    bx.axhline(0,color=".4",lw=.8)
    bx.set(xticks=x,xticklabels=[str(r["frame"]) for r in rows],xlabel="Original video frame",ylabel="Signed radial shift (m)",
           title="Changed hit clock vs changed flight state")
    bx.legend(fontsize=8)
    fig.savefig(folder/"branches.png",dpi=160)


if __name__=="__main__":
    write_json(DEST/"matched.json",matched_ground())
    make_plot()
    plot_competition()
    counts={}
    for sample,path in broadcast_samples(include_depth2=True):
        variants=[v for v in sample["variants"] if v["id"].startswith("depth2-")]
        if variants:
            counts[sample["id"]]=dict(methods=len(variants),positions=sum(verify_variant(sample,v) for v in variants))
    write_json(OUT/"replay-validation.json",counts)
    print(len(counts),sum(r["methods"] for r in counts.values()),sum(r["positions"] for r in counts.values()))
