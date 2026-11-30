"""Six frozen real-rally ablations using manual centres, player feet and event candidates.

The reference loader is also an evaluation-only adapter for raw-video experiments.
Run with python -m scripts.stage7a_real. Local synchronized MP4s can be regenerated.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import Camera, fit_camera
from badminton.observations import ContactWindow, StrokeObservations
from badminton.posterior import fit_map, flight_states
from badminton.rally import RallyObservations, TerminalEvent, fit_rally
from badminton.real_shots import foot_proxy, read_gray, read_json
from badminton.real_study import ground_xy, write_table
from badminton.reconstruct import ROOT, write_json
from scripts.stage65_broadcast import RAW, calibrated_view, selected_events

CONFIG = ROOT/"configs/stage7"
OUT = ROOT/"results/stage7a/real"
MOVIES = ROOT/"artifacts/stage7"
MODES = ("independent_65","joint_fixed_time","joint_time","joint_shared_drag","joint_per_stroke_drag","joint_terminal")


@dataclass
class Reference:
    rally: str
    movie: Path
    fps: float
    camera: Camera
    obs: RallyObservations
    hold_schedule: np.ndarray
    event_info: dict
    camera_audit: dict


def _bangkok_camera(movie, count):
    control = read_json(CONFIG/"real_bangkok_camera.json")
    train = control["train"]
    world, pixels = (np.asarray(x) for x in zip(*train))
    cam = fit_camera(world,pixels,(1280,720))
    xyz, uv = (np.asarray(x) for x in zip(*control["holdout"]))
    # Anchor checks use a 51x51 search per court feature on every source frame.
    from scripts.inspect_stage3_view import camera_change
    cap = cv2.VideoCapture(str(movie))
    anchors = np.rint(np.vstack((pixels,uv))).astype(int)
    try:
        ref = read_gray(cap,0)
        cap.set(cv2.CAP_PROP_POS_FRAMES,0)
        shifts, unresolved = [], []
        for i in range(count):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {i} in {movie}")
            delta = camera_change(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),ref,anchors)
            if "scale" in delta:
                shifts.append(delta)
            else:
                unresolved.append(i)
    finally:
        cap.release()
    audit = dict(holdout_points=len(uv),holdout_rmse_px=float(np.sqrt(np.mean(np.sum((cam.project(xyz)-uv)**2,axis=1)))),
                 unresolved_frames=unresolved,max_translation_px=max(d["centre_translation_px"] for d in shifts),
                 max_scale_change=max(abs(1.-d["scale"]) for d in shifts),checked_frames=count)
    return cam,audit


def load_reference(rally):
    """Human-assisted reference. Automatic inference should load this only *after* prediction."""
    info = read_json(CONFIG/"real_events.json")[rally]
    fps, count = info["fps"], info["frames"]
    dataset, rally_id = rally.split("_",1)
    if dataset == "fuzhou":
        root = RAW
        movie = root/"video"/(rally_id+".mp4")
        geometry = read_json(ROOT/"configs/stage3-fuzhou.json")
        old_camera = Camera.from_dict(read_json(ROOT/"results/stage3/camera.json"))
        cap = cv2.VideoCapture(str(ROOT/geometry["video"]))
        try:
            ref = read_gray(cap,geometry["calibration_frame"])
        finally:
            cap.release()
        cam, audit = calibrated_view(movie,count,fps,geometry,ref,old_camera)
        events = selected_events(ROOT/"data/raw/shuttleset/set3.csv",rally_id,info["shuttleset_offset"])
        times = [e["frame"] for e in events]
        feet = [foot_proxy(e,cam)[1] for e in events]
        source = "ShuttleSet published human hits aligned to nominal clip zero"
    else:
        root = ROOT/"data/raw/monotrack/TrackNetV2/Test/match3"
        movie = root/"video"/(rally_id+".mp4")
        cam, audit = _bangkok_camera(movie,count)
        times = info["contact_frames"]
        feet = [ground_xy(cam,xy) if xy is not None else [np.nan,np.nan] for xy in info["feet_uv"]]
        source = "training-centre turn candidates reviewed on original video"
    with (root/"csv"/(rally_id+"_ball.csv")).open(encoding="utf-8-sig",newline="") as f:
        uv = np.full((count,2),np.nan)
        for row in csv.DictReader(f):
            if int(row["Visibility"]) == 1:
                uv[int(row["Frame"])] = [float(row["X"]),float(row["Y"])]
    fr = np.arange(count)
    windows = [ContactWindow.from_frames(t/fps,2,fps,source) for t in times]
    end = info["terminal"]
    sigma = (end["review_range"][1]-end["review_range"][0])/(2*fps)
    terminal = TerminalEvent(end["kind"],end["frame"]/fps,end["source"],sigma_s=sigma)
    observed = RallyObservations(fr/fps,uv,windows,source="manual native TrackNet image centre",
                                 terminal=terminal,feet_xy_m=feet)
    return Reference(rally,movie,fps,cam,observed,fr%4 == 2,info,audit)


def independent(ref, mask):
    obs = ref.obs
    n = len(obs.contacts)
    tau = np.array([c.time_s for c in obs.contacts])
    states = np.full((n,6),np.nan)
    xyz = np.full((len(obs.times_s),3),np.nan)
    assigned = np.searchsorted(tau,obs.times_s,side="right")-1
    status = np.full(len(assigned),"before_first_contact",dtype=object)
    labels = []
    for i, contact in enumerate(obs.contacts):
        next_hit = obs.contacts[i+1] if i+1<n else None
        feet = [p if np.isfinite(p).all() else None for p in obs.feet_xy_m]
        seg = StrokeObservations(obs.times_s,obs.uv,contact,next_hit,source=obs.source)
        take = assigned==i
        try:
            model = seg.fit_model(ref.camera,mask,player=feet[i],receiver=feet[i+1] if next_hit else None)
            states[i]=fit_map(model,max_nfev=1500).x
            xyz[take]=flight_states(states[i],obs.times_s[take]-tau[i],.217)[:,:3]
            label="ok"
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            label=str(exc)
        status[take]=label
        labels.append(label)
    return xyz,status,tau,states,np.full(n,.217),labels


def python_values(a):
    a=np.array(a,dtype=object)
    for i,x in np.ndenumerate(a):
        if x is not None and not np.isfinite(x):
            a[i]=None
    return a.tolist()


def timing_errors(ref,tau,segment_status):
    # A rejected fit cannot contribute a timing accuracy even if its last iterate is finite.
    return [float(t*ref.fps-r) for j,(r,t) in enumerate(zip(ref.event_info["reference_hit_frames"],tau))
            if r is not None and segment_status[j]=="ok" and (j==0 or segment_status[j-1]=="ok")]


def score(ref,xyz,status,tau,launch,k,segment_status):
    obs=ref.obs
    frame=np.arange(len(obs.times_s))
    expected=np.array([round(c.time_s*ref.fps) for c in obs.contacts])
    end=ref.event_info["terminal"]["frame"]
    held=ref.hold_schedule & np.isfinite(obs.uv).all(axis=1)
    strata=np.select([frame<expected[0],frame<expected[-1],frame<=end],
                     ["before_service","between_hits","last_flight"],default="after_first_collision")
    uvhat=np.full_like(obs.uv,np.nan)
    good=np.isfinite(xyz).all(axis=1)
    if good.any():
        zcam=xyz[good]@ref.camera.R[2]+ref.camera.t[2]
        good[np.flatnonzero(good)[zcam<=0]]=False
        uvhat[good]=ref.camera.project(xyz[good])
    sse=np.sum((uvhat-obs.uv)**2,axis=1)
    metric={}
    for key,mask in [("whole_clip",held),("all_flight",held & np.isin(strata,["between_hits","last_flight"]))]+[(s,held&(strata==s)) for s in ("before_service","between_hits","last_flight","after_first_collision")]:
        used=mask & good
        se=float(np.sum(sse[used]))
        n=int(used.sum())
        conditional=np.sqrt(se/n) if n else None
        metric[key]=dict(expected=int(mask.sum()),predicted=n,sse_px2=se,available_rmse_px=conditional,
                         full_rmse_px=conditional if n==mask.sum() else None)
    gaps=[]
    for i in range(len(tau)-1):
        if segment_status[i]==segment_status[i+1]=="ok":
            last=flight_states(launch[i],[tau[i+1]-tau[i]],k[i])[0,:3]
            gaps.append(float(np.linalg.norm(last-launch[i+1,:3])))
    delta=timing_errors(ref,tau,segment_status)
    rows=[dict(frame=i,t_s=obs.times_s[i],quality=str(status[i]),stratum=str(strata[i]),visible=int(np.isfinite(obs.uv[i,0])),
          scheduled_holdout=int(ref.hold_schedule[i]),x_m=xyz[i,0] if good[i] else None,y_m=xyz[i,1] if good[i] else None,
          z_m=xyz[i,2] if good[i] else None,u_hat=uvhat[i,0] if good[i] else None,v_hat=uvhat[i,1] if good[i] else None,
          holdout_sse_px2=sse[i] if held[i] and good[i] else None) for i in frame]
    return metric,gaps,delta,rows


def run_case(rally):
    ref=load_reference(rally)
    obs=ref.obs
    train=~ref.hold_schedule
    metrics, rows, fits={},{},{}
    # Limit BLAS inside each rally worker to avoid nested process/thread oversubscription.
    with threadpool_limits(limits=1):
        for mode in MODES:
            tic=perf_counter()
            other={}
            try:
                if mode=="independent_65":
                    xyz,status,tau,launch,k,labels=independent(ref,train)
                else:
                    drag={"joint_shared_drag":"shared","joint_per_stroke_drag":"per_stroke","joint_terminal":"shared"}.get(mode,"fixed")
                    # Initialise the end-aware model from data within the event, as its final flight support differs.
                    warm=None if mode=="joint_terminal" else fits.get("joint_time",fits.get("joint_fixed_time"))
                    fit=fit_rally(ref.camera,obs,train,estimate_times=mode!="joint_fixed_time",drag=drag,
                                  use_terminal=mode=="joint_terminal",warm_start=warm)
                    fits[mode]=fit
                    xyz,status=fit.predict(obs.times_s)
                    tau,launch,k,labels=fit.contact_times_s,fit.launches,fit.k,fit.segment_status
                    other=dict(nfev=fit.nfev,end_kind=fit.terminal_kind,end_time_s=fit.terminal_time_s,
                               optimiser_message=fit.optimizer_message,time_sd_s=python_values(fit.contact_time_sd_s),
                               contact_xyz_sd_m=python_values(fit.contact_position_sd_m))
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                tau=np.array([c.time_s for c in obs.contacts])
                launch=np.full((len(tau),6),np.nan)
                k=np.full(len(tau),.217)
                labels=["solver_failed"]*len(tau)
                status=np.full(len(obs.times_s),"solver_failed",dtype=object)
                xyz=np.full((len(status),3),np.nan)
                other=dict(error=str(exc))
            estimate=score(ref,xyz,status,tau,launch,k,labels)
            score_rows,gaps,delta,rows[mode]=estimate
            resolved=other.get("end_kind") in ("ground","net","collision")
            success=all(label=="ok" for label in labels) and score_rows["all_flight"]["full_rmse_px"] is not None and resolved
            metrics[mode]=dict(segments=list(labels),continuous_join_gaps_m=gaps,timing_errors_frames=delta,
                               contact_times_s=tau.tolist(),launches=python_values(launch),drag=k.tolist(),
                               strict_complete_success=success,all_segments_supported=all(x=="ok" for x in labels),
                               seconds=perf_counter()-tic,scores=score_rows,**other)
    return rally,metrics,rows,ref.camera_audit,ref.camera.to_dict()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--no-replay",action="store_true")
    args=p.parse_args()
    config=read_json_preserving_bom(CONFIG/"real.json")
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rally,metrics,by_mode,audit,cam in pool.map(run_case,config["test_rallies"]):
            write_json(args.out/(rally+".json"),dict(rally=rally,camera=cam,camera_audit=audit,variants=metrics))
            write_table(args.out/(rally+".csv"),[dict(variant=m,**r) for m,table in by_mode.items() for r in table])
    from scripts.stage7a_real_replay import publish
    publish(args.out,make_video=not args.no_replay)


def read_json_preserving_bom(path):
    import json
    return json.loads(path.read_text(encoding="utf-8-sig"))


if __name__=="__main__":
    main()
