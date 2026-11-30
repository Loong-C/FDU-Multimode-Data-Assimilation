"""Recompute paired endpoints and render local broadcast/3D replays from stored Stage 7A estimates."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure

from badminton.court import court_wireframe
from badminton.real_study import write_table
from badminton.reconstruct import write_json
from badminton.render_real import video_writer
from scripts.stage7a_real import CONFIG, MODES, MOVIES, OUT, load_reference, read_json_preserving_bom


def pixels3d(xyz):
    xyz=np.atleast_2d(xyz)
    return np.rint(np.column_stack((256+25*xyz[:,0]-25*xyz[:,1],410+9*xyz[:,0]+10*xyz[:,1]-37*xyz[:,2]))).astype(np.int32)


def txt(img,s,xy,col=(237,236,228),size=.51):
    cv2.putText(img,str(s),xy,cv2.FONT_HERSHEY_SIMPLEX,size,col,1,cv2.LINE_AA)


def render_one(ref,rows,fit):
    name=ref.rally
    background=np.full((540,512,3),(45,38,31),np.uint8)
    for k,xyz in court_wireframe().items():
        cv2.polylines(background,[pixels3d(xyz)],False,(155,172,153) if k.startswith(("net","post")) else (99,107,107),1,cv2.LINE_AA)
    cap=cv2.VideoCapture(str(ref.movie))
    tau=np.array(fit["contact_times_s"])
    launch=np.array(fit["launches"],float)
    points=[]
    MOVIES.mkdir(parents=True,exist_ok=True)
    try:
        with video_writer(MOVIES/(name+"-sync.mp4"),1472,540,ref.fps) as dest:
            for i,row in enumerate(rows):
                ok,bgr=cap.read()
                if not ok or int(row["frame"]) != i:
                    raise ValueError(f"{name}: replay frame ID mismatch")
                left=cv2.resize(bgr,(960,540))
                cv2.rectangle(left,(0,0),(960,39),(36,32,29),-1)
                txt(left,f"{name}    |    source frame {i}    |    {i/ref.fps:.2f} s",(16,25))
                right=background.copy()
                label=row["quality"]
                owner=np.searchsorted(tau,i/ref.fps,side="right")-1
                txt(right,"Joint 3D estimate",(18,29),size=.7)
                txt(right,"Manual centres and contact candidates",(18,54))
                txt(right,"Cyan  estimated path     Gold  racket contact",(18,82),(176,202,198),.46)
                # A failed interval breaks the curve. The source video continues through dead ball and omitted frames.
                if row["x_m"]:
                    new=pixels3d([[float(row[k]) for k in ("x_m","y_m","z_m")]])[0]
                    if not points or points[-1] is None:
                        points.append([new])
                    else:
                        points[-1].append(new)
                    uv=tuple(np.rint([.75*float(row[k]) for k in ("u_hat","v_hat")]).astype(int))
                    cv2.drawMarker(left,uv,(250,234,64),cv2.MARKER_CROSS,13,2,cv2.LINE_AA)
                elif points and points[-1] is not None:
                    points.append(None)
                for chain in points:
                    if chain:
                        cv2.polylines(right,[np.asarray(chain)],False,(218,203,75),2,cv2.LINE_AA)
                for j,hit in enumerate(tau):
                    if hit<=i/ref.fps and fit["segments"][j]=="ok" and np.isfinite(launch[j,:3]).all():
                        cv2.circle(right,tuple(pixels3d(launch[j,:3])[0]),3,(60,178,238),-1,cv2.LINE_AA)
                if row["x_m"]:
                    cv2.circle(right,tuple(new),5,(246,242,212),-1,cv2.LINE_AA)
                if int(row["visible"]):
                    uv=tuple(np.rint(.75*ref.obs.uv[i]).astype(int))
                    cv2.circle(left,uv,7,(208,113,241) if int(row["scheduled_holdout"]) else (92,222,109),1,cv2.LINE_AA)
                txt(left,"Green  fit-scheduled centre     Purple  held out     Cyan  projection",(12,522))
                txt(right,f"Flight {owner+1:02d}   |   {label}" if owner>=0 else "Before first contact",(18,509))
                dest.write(np.hstack((left,right)).tobytes())
            if cap.read()[0]:
                raise ValueError(f"{name}: replay shorter than original clip")
    finally:
        cap.release()


def publish(out,make_video=True):
    config=read_json_preserving_bom(CONFIG/"real.json")
    all_metrics={}
    per_stroke=[]
    for rally in config["test_rallies"]:
        case=read_json_preserving_bom(out/(rally+".json"))
        all_metrics[rally]=case["variants"]
        ref=load_reference(rally)
        by_mode=defaultdict(list)
        with (out/(rally+".csv")).open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                by_mode[row["variant"]].append(row)
        clocks=[int(round(c.time_s*ref.fps)) for c in ref.obs.contacts]
        end=ref.event_info["terminal"]["frame"]
        for mode,table in by_mode.items():
            for j,first in enumerate(clocks):
                stop=clocks[j+1] if j+1<len(clocks) else end+1
                samples=[r for r in table[first:stop] if int(r["scheduled_holdout"]) and int(r["visible"])]
                squared=[float(r["holdout_sse_px2"]) for r in samples if r["holdout_sse_px2"]]
                per_stroke.append(dict(rally=rally,method=mode,flight=j+1,is_last=int(j==len(clocks)-1),
                    start_frame=first,stop_exclusive=stop,expected=len(samples),predicted=len(squared),
                    status=case["variants"][mode]["segments"][j],sse=sum(squared),
                    full_rmse_px=np.sqrt(np.mean(squared)) if len(squared)==len(samples) and squared else None))
        if make_video:
            render_one(ref,by_mode["joint_terminal"],all_metrics[rally]["joint_terminal"])
    summary={}
    for group,keys in {"all":config["test_rallies"],**config["groups"]}.items():
        summary[group]={}
        for mode in MODES:
            fits=[all_metrics[key][mode] for key in keys]
            pair={}
            for s in fits[0]["scores"]:
                metrics=[f["scores"][s] for f in fits]
                n=sum(m["predicted"] for m in metrics)
                total=sum(m["expected"] for m in metrics)
                se=sum(m["sse_px2"] for m in metrics)
                rmse=np.sqrt(se/n) if n else None
                pair[s]=dict(predicted=n,expected=total,sse_px2=se,available_rmse_px=rmse,full_rmse_px=rmse if n==total else None)
            delta=[v for f in fits for v in f["timing_errors_frames"]]
            gaps=[v for f in fits for v in f["continuous_join_gaps_m"]]
            summary[group][mode]=dict(rallies=len(keys),complete_sources=sum(k.startswith("bangkok") for k in keys),
                    complete_success=sum(f["strict_complete_success"] for f,k in zip(fits,keys) if k.startswith("bangkok")),
                    source_covered_success=sum(f["strict_complete_success"] for f in fits),
                    all_segments_supported=sum(f["all_segments_supported"] for f in fits),
                    ok_shots=sum(sum(st=="ok" for st in f["segments"]) for f in fits),
                    total_shots=sum(len(f["segments"]) for f in fits), seconds=sum(f["seconds"] for f in fits),
                    n_time_ref=len(delta),hit_time_mae_frames=np.mean(np.abs(delta)) if delta else None,
                    n_junctions=len(gaps),median_gap_m=np.median(gaps) if gaps else None, scores=pair)
    write_json(out/"summary.json",summary)
    write_table(out/"strokes.csv",per_stroke)
    fig=Figure(figsize=(9.2,3.4),layout="constrained")
    axes=fig.subplots(1,2)
    labels=["Independent","Fixed time","Event times","Shared k","Per-shot k","Terminal"]
    for ax,group,title in zip(axes,("clipped_service","complete_other_match"),("Fuzhou / clipped opening","Bangkok / complete source")):
        line=[summary[group][m]["scores"]["all_flight"] for m in MODES]
        y=np.arange(len(MODES));x=[v["available_rmse_px"] or 0 for v in line]
        ax.barh(y,x,color=["#6e8191"]*5+["#218a7b"])
        ax.set_yticks(y,labels);ax.invert_yaxis()
        ax.set_title(title)
        for i,v in enumerate(line):
            ax.text(x[i]+.01*max(x),i,f"{v['predicted']}/{v['expected']}",va="center",fontsize=8)
        ax.set_xlim(0,max(x)*1.36+.1)
        ax.set_xlabel("Available active-flight RMSE (px), with coverage")
    fig.savefig(out/"real-comparison.png",dpi=150)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--no-replay",action="store_true")
    args=p.parse_args()
    publish(args.out,not args.no_replay)
