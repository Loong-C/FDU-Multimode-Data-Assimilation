"""Coverage audit, paired comparison and court-coordinate replay, from stored estimates."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure

from badminton.court import court_wireframe
from badminton.reconstruct import write_json
from badminton.render_real import video_writer
from scripts.stage65_broadcast import OUT


TITLES = {"baseline":"Original", "boundary":"Boundary", "robust":"Soft-L1", "combined":"Combined",
          "combined_crossing":"Combined + net"}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def paired(subset):
    """Additional complete-pairs estimate on exactly the same frames for all variants."""
    names = list(TITLES)
    by_shot = defaultdict(dict)
    for row in subset:
        by_shot[row["shot_id"]][row["variant"]] = row
    full = {sid: group for sid, group in by_shot.items()
            if all(name in group and group[name]["status"] == "ok" for name in names)}
    metrics = {}
    for name in names:
        total = sum(int(group[name]["scored_points"]) for group in full.values())
        sse = sum(float(group[name]["sse_px2"]) for group in full.values())
        metrics[name] = np.sqrt(sse/total) if total else None
    return dict(intended_shots=len(by_shot), paired_shots=len(full), paired_holdout=total,
                failed_or_unpaired_shots=sorted(set(by_shot)-set(full)), rmse_px=metrics)


def scored_strata(group, tracks, failed_shots):
    """Break down the same paired endpoint by pre-fit event membership; retain both strata."""
    sums = defaultdict(list)
    for row in group:
        if row["shot_id"] in failed_shots:
            continue
        for p in tracks[(row["shot_id"],row["variant"])]:
            if p["role"] == "holdout":
                sums[(row["variant"],p["free_flight"])].append(float(p["holdout_sse_px2"]))
    result = {}
    for method in TITLES:
        result[method] = {}
        for flag, name in (("0","ambiguous"),("1","free_flight")):
            squared = sums[(method,flag)]
            result[method][name] = dict(count=len(squared),rmse_px=np.sqrt(np.mean(squared)) if squared else None)
    return result


def ortho(xyz):
    points = np.asarray(xyz)
    # Fixed oblique view of a 13.4 m court. Horizontal, lateral and vertical scales
    # are shared across panels and the whole replay.
    u = 299 + 29*points[:,0] - 30*points[:,1]
    v = 355 + 9*points[:,0] + 12*points[:,1] - 35*points[:,2]
    return np.rint(np.column_stack((u,v))).astype(np.int32)


def label(panel, message, where, color=(218,222,228), scale=.49):
    cv2.putText(panel, message, where, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def replay(out, rally, rows, tracks, checks):
    """Replay every nominal frame, including failures and cutaways."""
    w, h = 600, 494
    base = np.full((h,w,3), (37,32,28),np.uint8)
    for name, xyz in court_wireframe().items():
        net = name.startswith(("net","post"))
        cv2.polylines(base,[ortho(xyz)],False,(147,177,171) if net else (87,93,96),1,cv2.LINE_AA)
    label(base,"near baseline", (61,350), (146,149,152), .41)
    label(base,"far baseline", (453,433), (146,149,152), .41)
    cut = set(checks[rally]["audit"]["other_view_frames"])
    selected = [r for r in rows if r["rally_id"] == rally and r["variant"] == "baseline"]
    selected.sort(key=lambda r:int(r["first_frame"]))
    with video_writer(out/"rally-3d.mp4",w*2,h,25) as dest:
        for row in selected:
            sid = row["shot_id"]
            first, stop = int(row["first_frame"]), int(row["stop_frame_exclusive"])
            prepared=[]
            for method, color in (("baseline",(129,180,248)),("combined",(135,222,90))):
                track=tracks[(sid,method)]
                xyz=np.array([[float(r[k]) for k in ("x_m","y_m","z_m")] for r in track])
                pixels=ortho(xyz) if len(xyz) else None
                last_visible=max((int(r["frame"]) for r in track if r["role"] != "missing"),default=-1)
                prepared.append((method,color,xyz,pixels,last_visible))
            for i in range(stop-first):
                frame=first+i
                panels=[]
                for method,color,xyz,pixels,last_visible in prepared:
                    panel=base.copy()
                    label(panel,f"Fuzhou 2019    /    Rally {rally}    /    #{int(sid.rsplit('_',1)[-1])}",(18,28),scale=.57)
                    label(panel,TITLES[method],(18,57),color,.68)
                    msg = "No converged estimate"
                    if pixels is not None:
                        cv2.polylines(panel,[pixels[:i+1]],False,color,2,cv2.LINE_AA)
                        cv2.circle(panel,tuple(pixels[i]),4,color,-1,cv2.LINE_AA)
                        if xyz[i,2] < -1e-8:
                            msg="ODE extension below ground"
                        elif row["open_terminal"]=="True" and frame>last_visible:
                            msg="Terminal ODE extension after last visible centre"
                        elif row["open_terminal"]=="True":
                            msg="Terminal stroke: unresolved interaction with net / floor"
                        elif frame in cut:
                            msg="Broadcast cutaway: shuttle missing"
                        else:
                            msg="Independent per-stroke trajectory"
                    label(panel,f"Frame {frame:03d}   |   {msg}",(14,h-19),scale=.44)
                    panels.append(panel)
                dest.write(np.hstack(panels).tobytes())


def render(out):
    rows = read_rows(out/"shots.csv")
    tracks = defaultdict(list)
    for row in read_rows(out/"predictions.csv"):
        tracks[(row["shot_id"],row["variant"])].append(row)
    checks = json.loads((out/"camera-checks.json").read_text(encoding="utf-8"))
    groups = {cohort:[r for r in rows if r["split"] == cohort] for cohort in ("development","diagnostic")}
    for name, terminal in (("independent_between_contacts","False"),("independent_terminal","True")):
        groups[name] = [r for r in rows if r["split"] == "independent" and r["open_terminal"] == terminal]
    pairs = {name:paired(group) for name,group in groups.items() if group}
    for name, group in groups.items():
        if group:
            pairs[name]["holdout_by_event_window"] = scored_strata(group,tracks,pairs[name]["failed_or_unpaired_shots"])
    terminal_audit = []
    for row in rows:
        if row["open_terminal"] != "True":
            continue
        track = tracks[(row["shot_id"],row["variant"])]
        visible = [int(p["frame"]) for p in track if p["role"] != "missing"]
        underground = [p for p in track if float(p["z_m"]) < -1e-8]
        terminal_audit.append(dict(shot_id=row["shot_id"], variant=row["variant"], status=row["status"],
            first_frame=int(row["first_frame"]), stop_frame_exclusive=int(row["stop_frame_exclusive"]),
            last_visible=max(visible) if visible else None,
            below_ground_frames=len(underground),
            first_below_ground_frame=int(underground[0]["frame"]) if underground else None,
            below_ground_holdouts=sum(p["role"]=="holdout" for p in underground)))
    write_json(out/"paired-and-terminal-audit.json",dict(common_success=pairs, terminal=terminal_audit))
    fig=Figure(figsize=(max(6.6,3.25*len(pairs)),3.9),layout="constrained")
    axes=np.atleast_1d(fig.subplots(1,len(pairs)))
    labels=["Original","Boundary","Soft-L1","Both","Both + net"]
    titles={"development":"Development","diagnostic":"Old diagnosis","independent_terminal":"New terminal strokes",
            "independent_between_contacts":"New between contacts"}
    for ax,(name,data) in zip(axes,pairs.items()):
        y=[v if v is not None else 0 for v in data["rmse_px"].values()]
        ax.barh(range(5),y,color=["#68829a","#c78a56","#937998","#238571","#548d85"])
        ax.invert_yaxis()
        ax.set_yticks(range(5),labels)
        for i,val in enumerate(y):
            ax.text(val+max(y)*.025,i,f"{val:.2f}",va="center",fontsize=9)
        ax.set_xlim(0,max(y)*1.34+.02)
        ax.set_title(f"{titles[name]}\n{data['paired_shots']}/{data['intended_shots']} strokes, {data['paired_holdout']} centres",fontsize=10)
        ax.set_xlabel("Paired held-out RMSE (px)")
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"heldout-comparison.png",dpi=145)
    replay(out,sorted(checks)[0],rows,tracks,checks)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",type=Path,default=OUT)
    render(parser.parse_args().directory)
