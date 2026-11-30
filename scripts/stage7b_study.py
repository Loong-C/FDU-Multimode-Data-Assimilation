"""Run all raw MP4 predictions; score sealed predictions and assisted replacements separately."""
import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from badminton.camera import Camera
from badminton.event_scores import event_metrics
from badminton.real_study import ground_xy
from badminton.reconstruct import ROOT,write_json
from badminton.reconstruct_rally import finite_values
from badminton.video_rally import run_video,solve_video_bundle
from badminton.real_shots import read_json

CONFIG=ROOT/"configs/stage7"
CACHE=ROOT/"data/work/stage7/auto"
OUT=ROOT/"results/stage7b"


def pixel_score(estimate,reference,eligible):
    good=eligible & np.isfinite(estimate).all(axis=1)
    n=int(good.sum())
    sse=float(np.square(estimate[good]-reference[good]).sum())
    rmse=(sse/n)**.5 if n else None
    return dict(expected=int(eligible.sum()),predicted=n,sse=sse,available_rmse_px=rmse,
                full_rmse_px=rmse if n==eligible.sum() else None)


def projection(fit):
    xyz=np.array(fit["position_m"],float)
    out=np.full((len(xyz),2),np.nan)
    if fit["camera"]:
        cam=Camera.from_dict(fit["camera"])
        good=np.isfinite(xyz).all(axis=1) & ((xyz@cam.R[2]+cam.t[2])>1e-7)
        out[good]=cam.project(xyz[good]) if good.any() else out[good]
    return out


def timed_hits(fit):
    return [t for j,t in enumerate(fit["contact_times_s"]) if fit["segment_status"][j]=="ok" and
            (j==0 or fit["segment_status"][j-1]=="ok")]


def evaluate(fit,uv,hold,active,hits,times,complete):
    pred=projection(fit)
    whole=pixel_score(pred,uv,hold)
    flight=pixel_score(pred,uv,hold&active)
    last=pixel_score(pred,uv,hold&active&(times>=hits[-1]))
    event=event_metrics(hits,timed_hits(fit))
    resolved=fit["terminal_kind"] in ("net","ground","collision","inferred_ground","inferred_ground_root")
    return dict(whole=whole,flight=flight,last_flight=last,events_with_supported_adjacent_flights=event,
                terminal_kind=fit["terminal_kind"],segments=fit["segment_status"],seconds=fit.get("elapsed_s"),
                complete_success=bool(complete and flight["predicted"]==flight["expected"] and resolved and
                                      event["fn"]==event["fp"]==0 and all(s=="ok" for s in fit["segment_status"])))


def extra_reference(movie):
    meta=read_json(CONFIG/"video-extra-reference.json")
    uv=np.full((meta["frames"],2),np.nan)
    with (movie.parent.parent/"csv"/(movie.stem+"_ball.csv")).open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["Visibility"]=="1":
                uv[int(row["Frame"])]=[float(row["X"]),float(row["Y"])]
    return meta,uv


def controls(ref,bundle,players):
    cam,obs=ref.camera,ref.obs
    contact=[asdict(c) for c in obs.contacts]
    known_feet=finite_values(obs.feet_xy_m)
    base=dict(camera=cam.to_dict(),source="assisted component diagnostic",times_s=obs.times_s.tolist(),
              uv=finite_values(obs.uv),fit_mask=(~ref.hold_schedule).tolist(),contacts=contact,
              feet_xy_m=known_feet,terminal=asdict(obs.terminal))
    event_feet=[[None,None] for _ in bundle["contacts"]]
    matches=event_metrics([c["time_s"] for c in contact],[c["time_s"] for c in bundle["contacts"]])["matches"]
    for i,j in matches:
        event_feet[j]=known_feet[i]
    # Controlled feet comparison uses the human contact time and side, supplied identically to both arms.
    measured=[];errors=[]
    for c,xy in zip(contact,obs.feet_xy_m):
        if not np.isfinite(xy).all():
            measured.append([None,None]);continue
        i=int(np.clip(round(c["time_s"]*ref.fps),0,len(players)-1))
        px=players[i,0 if xy[0]>0 else 1]
        if not np.isfinite(px).all():
            measured.append([None,None]);continue
        ground=ground_xy(cam,px)
        measured.append(ground.tolist()); errors.append(float(np.linalg.norm(ground-xy)))
    variants=dict(assisted=base,replace_centres=dict(base,uv=bundle["uv"]),
                  replace_camera=dict(base,camera=bundle["camera"]),
                  replace_events=dict(base,contacts=bundle["contacts"],feet_xy_m=event_feet),
                  replace_feet=dict(base,feet_xy_m=measured))
    return variants,dict(count=len(errors),reference_count=int(np.isfinite(obs.feet_xy_m).all(axis=1).sum()),
                         differences_m=errors)


def score_one(rally,movie):
    from scripts.stage7a_real import load_reference
    dest=CACHE/rally
    bundle,fit=(read_json(dest/name) for name in ("observations.json","fit.json"))
    t=np.array(bundle["times_s"]); manual=None
    if rally=="bangkok_1_05_02":
        meta,uv=extra_reference(movie)
        hits=np.array(meta["hit_frames"])/meta["fps"]
        end=meta["terminal_frame"]/meta["fps"]
        truth_note=meta["use"]+" Last-flight endpoint provisional."
    else:
        manual=load_reference(rally)
        uv=manual.obs.uv
        hits=np.array([c.time_s for c in manual.obs.contacts])
        end=manual.obs.terminal.time_s
        truth_note=manual.obs.contacts[0].source
        if rally.startswith("fuzhou"):
            hits=np.array([f for f in manual.event_info["reference_hit_frames"] if f is not None])/manual.fps
            truth_note=manual.event_info["reference_source"]+"; clipped nominal serve excluded from timed-event scoring"
    first=manual.obs.contacts[0].time_s if manual else hits[0]
    active=(t>=first-1e-7)&(t<=end+1e-7)
    held=(np.arange(len(t))%4==2)&np.isfinite(uv).all(axis=1)
    complete=rally.startswith("bangkok")
    result=dict(reference_source=truth_note,source_complete=complete,
                raw_events=event_metrics(hits,[c["time_s"] for c in bundle["contacts"]]),
                pure_video=evaluate(fit,uv,held,active,hits,t,complete))
    if manual:
        variants,feet=controls(manual,bundle,np.load(dest/"players.npz")["feet_px"])
        result["feet"]=feet
        for key,inputs in variants.items():
            start=perf_counter()
            trial=solve_video_bundle(inputs)
            trial["elapsed_s"]=perf_counter()-start
            result[key]=evaluate(trial,uv,held,active,hits,t,complete)
    (OUT/"rallies").mkdir(exist_ok=True,parents=True)
    write_json(OUT/"rallies"/(rally+".json"),dict(observations=bundle,fit=fit,scores=result))
    return result


def terminal_order_control(rally):
    """Post hoc assisted diagnostic. Test whether a known end alone explains the rejected event lists."""
    from scripts.stage7a_real import load_reference
    ref=load_reference(rally)
    bundle=read_json(CACHE/rally/"observations.json")
    players=np.load(CACHE/rally/"players.npz")["feet_px"]
    raw=controls(ref,bundle,players)[0]["replace_events"]
    end=ref.obs.terminal.time_s
    keep=[i for i,c in enumerate(raw["contacts"]) if c["time_s"]<end]
    data=dict(raw,contacts=[raw["contacts"][i] for i in keep],feet_xy_m=[raw["feet_xy_m"][i] for i in keep])
    result=solve_video_bundle(data)
    uv,t=ref.obs.uv,ref.obs.times_s
    expected=ref.hold_schedule & np.isfinite(uv).all(axis=1) & (t>=ref.obs.contacts[0].time_s-1e-7) & (t<=end+1e-7)
    return dict(manual_end_s=end,excluded_candidates_s=[c["time_s"] for i,c in enumerate(raw["contacts"]) if i not in keep],
                segment_status=result["segment_status"],optimizer_message=result["optimizer_message"],
                flight=pixel_score(projection(result),uv,expected))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step",choices=["predict","score","aggregate","end-order"],required=True)
    parser.add_argument("--rally",action="append")
    args=parser.parse_args()
    cases=read_json(CONFIG/"video.json")["test"]
    if args.rally:
        cases={k:cases[k] for k in args.rally}
    if args.step=="end-order":
        record={k:terminal_order_control(k) for k in cases if k!="bangkok_1_05_02"}
        write_json(OUT/"terminal-order-sensitivity.json",dict(design="Post hoc; human terminal time available",
                                                             rallies=record))
        return
    for rally,rel in cases.items():
        if args.step=="predict":
            run_video(ROOT/rel,CACHE/rally,holdout=True)
        elif args.step=="score":
            report=score_one(rally,ROOT/rel)
            print(rally,report["pure_video"]["flight"],flush=True)
    if args.step in ("score","aggregate") and not args.rally:
        write_json(OUT/"comparison.json",{k:read_json(OUT/"rallies"/(k+".json"))["scores"] for k in cases})


if __name__=="__main__":
    main()
