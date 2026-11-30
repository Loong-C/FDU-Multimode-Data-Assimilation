"""Audit frozen automatic rally outputs against raw source clocks and separate scoring references."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment

from badminton.reconstruct import ROOT, write_json
from scripts.stage7_video_replay import replay


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def hit_score(truth,estimates,tolerance=.1):
    # Unmatched rows occupy their own dummy columns. Their penalty exceeds the
    # cost of every feasible match combined, so maximum cardinality wins.
    n,m=len(truth),len(estimates)
    d=np.abs(np.asarray(truth)[:,None]-np.asarray(estimates)[None,:])
    penalty=n+m+1
    cost=np.where(d<=tolerance+1e-12,d,2*penalty)
    i,j=linear_sum_assignment(np.column_stack((cost,np.full((n,n),penalty))))
    use=j<m
    error=d[i[use],j[use]]
    return dict(tp=len(error),fn=n-len(error),fp=m-len(error),mae_ms=float(error.mean()*1000) if len(error) else None)


def independent_xyz(fit):
    t=np.array(fit["times_s"])
    xyz=np.array(fit["position_m"],float)
    valid=np.isfinite(xyz).all(1)
    assert np.array_equal(valid,np.isfinite(xyz).any(1))
    assert np.array_equal(valid,np.array(fit["frame_status"])=="ok")
    delta=0.
    if valid.any():
        tau=np.asarray(fit["contact_times_s"])
        owner=np.searchsorted(tau,t,side="right")-1
        for k in np.unique(owner[valid]):
            assert k>=0 and fit["segment_status"][k]=="ok"
            ind=np.flatnonzero((owner==k)&valid)
            elapsed=t[ind]-tau[k]
            drag=fit["k_m_inv"][k]
            def dynamics(time,state):
                v=state[3:]
                return np.r_[v,-drag*np.linalg.norm(v)*v+[0.,0.,-9.81]]
            sim=solve_ivp(dynamics,(0,max(.00001,elapsed[-1])),fit["launches"][k],method="DOP853",
                          t_eval=elapsed,rtol=1e-11,atol=1e-12)
            assert sim.success
            delta=max(delta,float(np.linalg.norm(sim.y[:3].T-xyz[ind],axis=1).max()))
        assert delta<5e-5,delta
    return xyz,delta


def reproject(xyz,cam):
    out=np.full((len(xyz),2),np.nan)
    if cam:
        good=np.isfinite(xyz).all(1) & (xyz@np.array(cam["R"])[2]+cam["t"][2]>1e-7)
        if good.any():
            rv,_=cv2.Rodrigues(np.asarray(cam["R"]))
            uv,_=cv2.projectPoints(xyz[good],rv,np.asarray(cam["t"]),np.asarray(cam["K"]),
                                  np.asarray([cam["k1"],0.,0.,0.]))
            out[good]=uv[:,0,:]
    return out


def score(projected,uv,eligible):
    mask=eligible & np.isfinite(uv).all(1)
    good=mask & np.isfinite(projected).all(1)
    sse=float(np.square(projected[good]-uv[good]).sum())
    error=float(np.sqrt(sse/good.sum())) if good.any() else None
    return dict(expected=int(mask.sum()),predicted=int(good.sum()),sse=sse,
                available_rmse_px=error,full_rmse_px=error if mask.sum()==good.sum() else None)


def check_reported(expected,reported):
    for name,value in expected.items():
        if value is None:
            assert reported[name] is None,name
        else:
            np.testing.assert_allclose(value,reported[name],rtol=1e-8,atol=1e-6,err_msg=name)


def verify_replay(movie,video,n,fps):
    source=cv2.VideoCapture(str(movie))
    render=cv2.VideoCapture(str(video))
    rgb_deltas=[]
    try:
        assert render.isOpened() and np.isclose(render.get(cv2.CAP_PROP_FPS),fps,atol=.001)
        count=0
        while True:
            ok,left=source.read()
            available,panel=render.read()
            assert ok==available
            if not ok:
                break
            assert panel.shape[0]==432
            if count%int(round(fps))==0 or count==n-1:
                ref=cv2.resize(left,(panel.shape[1]-448,432),interpolation=cv2.INTER_AREA)
                delta=np.abs(ref.astype(float)-panel[:,:ref.shape[1],:].astype(float)).mean()
                rgb_deltas.append(float(delta))
            count+=1
        assert count==n and max(rgb_deltas)<10.,(count,n,rgb_deltas)
        def audio_digest(path):
            p=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-i",str(path),"-map","0:a:0",
                              "-c:a","copy","-f","hash","-hash","sha256","-"],capture_output=True,text=True)
            if p.returncode:
                if "matches no streams" in p.stderr:
                    return None
                raise RuntimeError(p.stderr)
            return p.stdout.strip()
        audio=audio_digest(movie)
        assert audio==audio_digest(video)
        return dict(frames=count,max_mean_native_rgb_difference=max(rgb_deltas),checked_source_frames=len(rgb_deltas),
                    original_audio_packet_hash=audio)
    finally:
        source.release()
        render.release()


def baseline_reference(tag,movie,t):
    uv=np.full((len(t),2),np.nan)
    for r in rows(movie.parent.parent/"csv"/(movie.stem+"_ball.csv")):
        if int(r["Visibility"]):
            uv[int(r["Frame"])]=float(r["X"]),float(r["Y"])
    if tag=="bangkok_1_05_02":
        spec=read(ROOT/"configs/stage7/video-extra-reference.json")
        hits=spec["hit_frames"]
        end=spec["terminal_frame"]
        first=hits[0]
    else:
        spec=read(ROOT/"configs/stage7/real_events.json")[tag]
        end=spec["terminal"]["frame"]
        if tag.startswith("bangkok"):
            hits=spec["contact_frames"]
            first=hits[0]
        else:
            hits=[f for f in spec["reference_hit_frames"] if f is not None]
            a,b=map(int,movie.stem.split("_")[1:])
            matching=[int(float(r["frame_num"])) for r in rows(ROOT/"data/raw/shuttleset/set3.csv")
                      if int(r["roundscore_A"])==a and int(r["roundscore_B"])==b]
            first=min(matching)-spec["shuttleset_offset"]
    frame=np.arange(len(t))
    return dict(status="ok",uv=uv,hit_times_s=np.asarray(hits)/spec["fps"],
                active_mask=(frame>=first)&(frame<=end),hit_frames=hits)


def verify_c_scores(tag,dest,published):
    """Reproject all four methods, check common supports and independent manual/secondary references."""
    from scripts.stage7c_reference import load_reference
    ref=load_reference(tag)
    assert ref["status"]=="ok"
    truth=ref["hit_times_s"]
    times=ref["times_s"]
    n=len(times)
    active=ref["active_mask"]
    scheduled=np.arange(n)%4==2
    native=np.asarray(ref["uv"],float)
    manual=np.full((n,2),np.nan)
    manual_rows=read(ROOT/"configs/stage7/bfmd-manual-centres.json")["reviews"][tag]
    for row in manual_rows:
        assert row["frame"]%4==2
        if row["uv_px"] is not None:
            manual[row["frame"]]=row["uv_px"]
    assert len(manual_rows)==published["manual_sampled"] and np.isfinite(manual).all(1).sum()==published["manual_localized"]
    obs=read(dest/"observations.json")
    clocks={"vision_candidates":[e["time_s"] for e in obs["contacts"]],
            "audio_only":[e["time_s"] for e in read(dest/"audio.json")["candidates"]],
            "time_fusion":read(dest/"fusion-timing.json")["time_s"]}
    projections={}
    for model,name in (("vision_joint","fit"),("fusion_joint","fusion-joint"),
                       ("vision_windows","vision-windows"),("fusion_windows","fusion-windows")):
        fit=read(dest/(name+".json"))
        assert len(fit["frame_status"])==n and np.isfinite(np.asarray(fit["position_m"],float)).all(1).tolist()==[
            s=="ok" for s in fit["frame_status"]]
        np.testing.assert_allclose(fit["times_s"],times,rtol=0,atol=.001)
        proj=reproject(np.asarray(fit["position_m"],float),fit["camera"])
        projections[model]=proj
        if model.endswith("_joint"):
            clocks[model]=[t for i,t in enumerate(fit["contact_times_s"])
                           if fit["segment_status"][i]=="ok" and (i==0 or fit["segment_status"][i-1]=="ok")]
        for key,uv,eligible in (("whole",native,scheduled),("active",native,scheduled&active),
                                ("last_flight",native,scheduled&active&(times>=truth[-1])),
                                ("manual",manual,np.ones(n,bool)),("manual_active",manual,active)):
            check_reported(score(proj,uv,eligible),published["spatial"][model][key])
    for scope in ("joint","windows"):
        paired={key:projections[f"{key}_{scope}"] for key in ("vision","fusion")}
        both=np.isfinite(paired["vision"]).all(1)&np.isfinite(paired["fusion"]).all(1)
        for key,uv,eligible in (("active",native,scheduled&active),("manual",manual,active)):
            for method,proj in paired.items():
                check_reported(score(proj,uv,eligible&both),published["common"][scope][key][method])
    for key,clock in clocks.items():
        for tol,name in ((.1,"events"),(.05,"events_50ms")):
            check_reported(hit_score(truth,clock,tol),published[name][key])
    return dict(spatial_models=list(projections),native_and_manual_strata=5,common_support_scopes=2,
                event_streams=list(clocks),tolerances_ms=[50,100],manual_reference_rows=len(manual_rows))


def isolated_raw_repeat(movie,sealed):
    """Repeat a sealed B run with a fresh filename, empty cache, and Python-side data access guard."""
    from badminton.video_players import WEIGHTS
    from badminton.video_rally import run_video
    original_capture=cv2.VideoCapture
    forbidden=[ROOT/"data/raw",ROOT/"configs",ROOT/"results",ROOT/"artifacts",
               ROOT/"data/work/stage7/auto",ROOT/"data/work/stage7/bfmd"]
    weights=WEIGHTS.resolve()
    guard=[False]
    def audit_open(event,args):
        if guard[0] and event in ("open","os.listdir","os.scandir") and isinstance(args[0],(str,Path)):
            location=Path(args[0]).resolve()
            if location!=weights and any(location.is_relative_to(folder) for folder in forbidden):
                raise PermissionError(f"Unexpected research-data access during isolated video inference: {location}")
    sys.addaudithook(audit_open)
    with TemporaryDirectory(dir=ROOT/"data/work/stage7") as temporary:
        root=Path(temporary)
        input_file=root/"input.mp4"
        shutil.copyfile(movie,input_file)
        def capture(path,*args,**kwargs):
            if Path(path).resolve()!=input_file:
                raise PermissionError(f"Unexpected video input: {path}")
            return original_capture(path,*args,**kwargs)
        try:
            guard[0]=True
            with patch.object(cv2,"VideoCapture",capture):
                bundle,fit=run_video(input_file,root/"fresh-output",holdout=True)
        finally:
            guard[0]=False
        prior_obs=read(sealed/"observations.json")
        prior_fit=read(sealed/"fit.json")
        assert bundle["contacts"]==prior_obs["contacts"] and bundle["fit_mask"]==prior_obs["fit_mask"]
        assert fit["times_s"]==prior_fit["times_s"] and bundle["times_s"]==prior_obs["times_s"]
        np.testing.assert_allclose(np.array(bundle["uv"],float),np.array(prior_obs["uv"],float),equal_nan=True)
        assert fit["frame_status"]==prior_fit["frame_status"]
        a,b=[np.array(f["position_m"],float) for f in (fit,prior_fit)]
        np.testing.assert_allclose(a,b,atol=1e-5,rtol=0,equal_nan=True)
        return dict(frames=len(a),contact_candidates=len(bundle["contacts"]),source_frame_clock_identical=True,
                    max_absolute_axis_delta_m=float(np.nanmax(np.abs(a-b))) if np.isfinite(a).any() else None,
                    inputs="Fresh anonymously named MP4, empty cache, same verified weights. Raw reference data, existing outputs, results and configs guarded during Python opens; OpenCV capture restricted to the new MP4.")


def audit(stage,tag,movie,dest,fit_file,render,scored):
    fit=read(fit_file)
    bundle=read(dest/"observations.json")
    src=cv2.VideoCapture(str(movie))
    try:
        assert src.isOpened()
        n=int(src.get(cv2.CAP_PROP_FRAME_COUNT))
        fps=src.get(cv2.CAP_PROP_FPS)
    finally:
        src.release()
    t=np.asarray(fit["times_s"])
    assert len(t)==n and np.array_equal(bundle["times_s"],t) and np.allclose(t,np.arange(n)/fps,atol=.001)
    view=np.asarray(bundle["view_mask"],bool)
    training=np.asarray(bundle["fit_mask"],bool)
    schedule=np.arange(n)%4==2
    assert np.array_equal(training,view & ~schedule)
    used=np.asarray(fit["fit_mask"],bool)
    assert not (used & ~training).any()
    labels=rows(dest/"shuttle/shuttle.csv")
    assert [int(r["frame"]) for r in labels]==list(range(n))
    np.testing.assert_allclose(t,[float(r["t_s"]) for r in labels],rtol=0,atol=1e-8)
    detector_uv=np.array([[float(r[k]) if r[k] else np.nan for k in ("u_px","v_px")] for r in labels])
    np.testing.assert_allclose(np.asarray(bundle["uv"],float),detector_uv,rtol=0,atol=0,equal_nan=True)
    if fit.get("contacts_input"):
        expected_used=training & np.isfinite(detector_uv).all(axis=1) & (t>=fit["contacts_input"][0]["latest_s"])
        terminal=fit["terminal_input"]
        if terminal and terminal["kind"]!="unknown" and terminal["time_s"] is not None:
            expected_used &= t<=terminal["time_s"]
        np.testing.assert_array_equal(used,expected_used)
    xyz,change=independent_xyz(fit)
    pred=reproject(xyz,fit["camera"])
    assert not np.isfinite(xyz[~view]).any()
    output=dict(source_frames=n,heldout_frame_count=int(schedule.sum()),fit_schedule=int(training.sum()),
                fit_mask_count=int(used.sum()),status_counts=dict(Counter(fit["frame_status"])),
                visual_contact_candidates=len(bundle["contacts"]),fitted_contact_times=len(fit["contact_times_s"]),
                available_frames=int(np.isfinite(xyz).all(1).sum()),max_independent_ode_delta_m=change)
    if stage=="b":
        ref=baseline_reference(tag,movie,t)
    else:
        from scripts.stage7c_reference import load_reference
        ref=load_reference(tag)
    output["reference_status"]=ref["status"]
    if ref["status"]=="ok":
        hits=ref["hit_times_s"]
        active=ref["active_mask"]
        last=t>=hits[-1]
        for name,stratum in (("whole",schedule),("flight",schedule & active),("last_flight",schedule & active & last)):
            output[name]=score(pred,ref["uv"],stratum)
        output["raw_events"]=hit_score(hits,[c["time_s"] for c in bundle["contacts"]])
        supported=[time for i,time in enumerate(fit["contact_times_s"])
                   if fit["segment_status"][i]=="ok" and (i==0 or fit["segment_status"][i-1]=="ok")]
        output["supported_events"]=hit_score(hits,supported)
        if scored and stage=="b":
            record=read(scored)[tag]
            for name in ("whole","flight","last_flight"):
                check_reported(output[name],record["pure_video"][name])
            check_reported(output["raw_events"],record["raw_events"])
            check_reported(output["supported_events"],record["pure_video"]["events_with_supported_adjacent_flights"])
    variant="" if stage=="b" else "-"+fit_file.stem
    target=ROOT/"artifacts/stage7"/f"pure-{tag}{variant}-sync.mp4"
    if render:
        replay(movie,fit_file,target,tag+variant)
    if target.exists():
        output["replay"]=dict(file=str(target.relative_to(ROOT)).replace("\\","/"),**verify_replay(movie,target,n,fps))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["b","c"])
    parser.add_argument("--clip",action="append")
    parser.add_argument("--render",action="store_true")
    parser.add_argument("--isolate",action="store_true",help="Also repeat one B source with a fresh filename and guarded data access")
    args=parser.parse_args()
    is_b=args.stage=="b"
    if is_b:
        cases={k:ROOT/v for k,v in read(ROOT/"configs/stage7/video.json")["test"].items()}
    else:
        cases={k:ROOT/f"data/raw/bfmd/demo_{k}.mp4" for k in ("kapal","yonex","victor")}
    out=ROOT/f"results/stage7{args.stage}"
    comparison=out/"comparison.json"
    scored=comparison if comparison.is_file() else None
    if args.isolate:
        if not is_b:
            parser.error("--isolate applies to stage b")
        benchmark="fuzhou_3_07_05"
        isolation=isolated_raw_repeat(cases[benchmark],ROOT/"data/work/stage7/auto"/benchmark)
        write_json(out/"raw-isolation.json",dict(rally=benchmark,passed=True,**isolation))
    report={}
    shuttle_checks={}
    c_scores={}
    for tag,movie in cases.items():
        if args.clip and tag not in args.clip:
            continue
        dest=ROOT/"data/work/stage7"/("auto" if is_b else "bfmd")/tag
        if not is_b:
            from scripts.validate_stage7_shuttle import verify_movie
            table,metadata,ties=verify_movie(movie,dest/"shuttle")
            shuttle_checks[tag]=dict(frames=len(table),sha256=metadata["output_sha256"],
                                     video_sha256=metadata["cache_key"]["video_sha256"],contour_ties=ties)
        for method in (["fit"] if is_b else ["fit","fusion-joint"]):
            name=tag if is_b else f"{tag}/{method}"
            result=audit(args.stage,tag,movie,dest,dest/(method+".json"),args.render,scored)
            print(name,result["available_frames"],result.get("flight"),flush=True)
            report[name]=result
        if not is_b and scored is not None:
            c_scores[tag]=verify_c_scores(tag,dest,read(scored)[tag])
    if not args.clip:
        out.mkdir(exist_ok=True,parents=True)
        write_json(out/"raw-validation.json",dict(passed=True,compared_to_scoring=scored is not None,
                                                 rallies=report,independent_heatmap_checks=shuttle_checks,
                                                 four_way_scores=c_scores))


if __name__=="__main__":
    main()
