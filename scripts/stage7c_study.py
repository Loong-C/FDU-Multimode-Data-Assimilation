"""Seal visual/acoustic fits from raw outputs before opening the independent BFMD review."""
import argparse
from time import perf_counter

import numpy as np
from badminton.av_rally import fuse_bundle,local_windows
from badminton.event_scores import event_metrics
from badminton.real_shots import read_json
from badminton.reconstruct import ROOT,write_json
from scripts.stage7b_study import pixel_score,projection,timed_hits

CACHE=ROOT/"data/work/stage7/bfmd"
OUT=ROOT/"results/stage7c"
CONFIG=ROOT/"configs/stage7"


def predict(tag):
    folder=CACHE/tag
    obs=read_json(folder/"observations.json")
    audio=read_json(folder/"audio.json")
    clock=perf_counter()
    fused,times,fit=fuse_bundle(obs,audio["candidates"])
    fit["elapsed_s"]=perf_counter()-clock
    write_json(folder/"fusion-joint.json",fit)
    write_json(folder/"fusion-timing.json",dict(time_s=times,audio=fused["audio"]))
    for method,bundle in [("vision",obs),("fusion",fused)]:
        clock=perf_counter()
        output=local_windows(bundle)
        output["elapsed_s"]=perf_counter()-clock
        write_json(folder/(method+"-windows.json"),output)
    (OUT/"rallies").mkdir(parents=True,exist_ok=True)
    # Timeline and original positions are sufficient to re-evaluate without model weights.
    export={name:read_json(folder/filename) for name,filename in {
        "observations":"observations.json","vision_joint":"fit.json","fusion_joint":"fusion-joint.json",
        "time_fusion":"fusion-timing.json","vision_windows":"vision-windows.json",
        "fusion_windows":"fusion-windows.json"}.items()}
    write_json(OUT/"rallies"/(tag+".json"),export)


def manual_centres(tag,n):
    path=CONFIG/"bfmd-manual-centres.json"
    if not path.exists():
        raise FileNotFoundError("Independent spatial review is required for final scoring")
    review=read_json(path)
    rows=review["reviews"][tag]
    truth=np.full((n,2),np.nan)
    for row in rows:
        if row["uv_px"] is not None:
            truth[row["frame"]]=row["uv_px"]
    return truth,len(rows)


def score(tag):
    from scripts.stage7c_reference import load_reference
    ref=load_reference(tag)
    if ref["status"]!="ok":
        raise ValueError(f"Reference alignment unresolved: {tag}")
    data=read_json(OUT/"rallies"/(tag+".json"))
    obs=data["observations"]
    audio=read_json(CACHE/tag/"audio.json")
    peaks=[a["time_s"] for a in audio["candidates"]]
    truth=np.array(ref["hit_times_s"])
    clocks=dict(vision_candidates=[e["time_s"] for e in obs["contacts"]],audio_only=peaks,
                time_fusion=data["time_fusion"]["time_s"])
    clocks.update({k:timed_hits(data[k]) for k in ("vision_joint","fusion_joint")})
    measures={k:event_metrics(truth,times) for k,times in clocks.items()}
    tight={k:event_metrics(truth,times,.05) for k,times in clocks.items()}
    n=ref["n_frames"];frame=np.arange(n);times=np.asarray(obs["times_s"])
    known=np.asarray(ref["uv"],float);active=np.asarray(ref["active_mask"])
    hold=(frame%4==2)&np.isfinite(known).all(axis=1)
    local_manual,manual_count=manual_centres(tag,n)
    reviewed=np.isfinite(local_manual).all(axis=1)
    predicted={k:projection(data[k]) for k in ("vision_joint","fusion_joint","vision_windows","fusion_windows")}
    tracks={}
    for method,p in predicted.items():
        f=data[method]
        local="windows" in f
        terminal=f.get("terminal_kind")
        end=f.get("terminal_time_s")
        resolved=(terminal==ref["terminal_kind"] or (terminal=="inferred_ground" and ref["terminal_kind"]=="ground"))
        metrics=dict(whole=pixel_score(p,known,hold),active=pixel_score(p,known,hold&active),
                     last_flight=pixel_score(p,known,hold&active&(times>=truth[-1])),
                     manual=pixel_score(p,local_manual,reviewed),manual_active=pixel_score(p,local_manual,reviewed&active))
        hit=measures.get(method)
        complete=bool(not local and metrics["active"]["predicted"]==metrics["active"]["expected"] and
                      hit["fp"]==hit["fn"]==0 and all(s=="ok" for s in f["segment_status"]) and
                      resolved and end is not None and abs(end-ref["terminal_time_s"])<=.10)
        tracks[method]=dict(**metrics,complete_success=complete,seconds=f.get("elapsed_s"),end_kind=terminal,
                            end_time_s=end,windows=f.get("windows"))
    common={}
    for mode in ("joint","windows"):
        a,b=predicted["vision_"+mode],predicted["fusion_"+mode]
        use=np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
        common[mode]={name:{"vision":pixel_score(a,xy,m&use),"fusion":pixel_score(b,xy,m&use)}
                      for name,xy,m in [("active",known,active&hold),("manual",local_manual,reviewed&active)]}
    ball=np.array(obs["uv"],float)
    near_miss=[i for i,t in enumerate(truth) if not np.isfinite(ball[np.abs(times-t)<=1.05/ref["fps"]]).all(axis=1).any()]
    missed={m:sum(i in near_miss for i,j in s["matches"]) for m,s in measures.items()}
    return dict(n_frames=n,reference_hits=truth.tolist(),events=measures,events_50ms=tight,
                associated_audio=len(data["time_fusion"]["audio"]),spatial=tracks,common=common,
                manual_sampled=manual_count,manual_localized=int(reviewed.sum()),
                no_visual_center_within_one_frame=dict(expected=len(near_miss),matched=missed),
                reference_terminal=dict(kind=ref["terminal_kind"],time_s=ref["terminal_time_s"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step",required=True,choices=["observe","predict","score"])
    parser.add_argument("--tag",action="append")
    args=parser.parse_args()
    tags=args.tag or read_json(CONFIG/"audio.json")["test"]
    if args.step=="observe":
        from badminton.audio_hits import detect_audio
        from badminton.video_rally import run_video
        for tag in tags:
            movie=ROOT/"data/raw/bfmd"/("demo_"+tag+".mp4")
            run_video(movie,CACHE/tag,holdout=True)
            write_json(CACHE/tag/"audio.json",detect_audio(movie))
    elif args.step=="predict":
        for tag in tags:
            predict(tag)
    else:
        scores={tag:score(tag) for tag in tags}
        write_json(OUT/("comparison.json" if not args.tag else "scores-"+"-".join(tags)+".json"),scores)


if __name__=="__main__":
    main()
