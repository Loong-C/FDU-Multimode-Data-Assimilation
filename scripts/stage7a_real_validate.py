"""Independent DOP853 and raw-pixel audit of the saved real-rally outputs and synchronized video clocks."""
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.integrate import solve_ivp

from badminton.flight import GRAVITY
from badminton.reconstruct import write_json
from scripts.stage7a_real import CONFIG, MOVIES, OUT, read_json_preserving_bom


def bangkok_cross_clip_check():
    """Compare background paint in the two videos sharing the manually measured controls."""
    from scripts.inspect_stage3_view import camera_change
    geometry=read_json_preserving_bom(CONFIG/"real_bangkok_camera.json")
    anchors=np.array([uv for _,uv in geometry["train"]+geometry["holdout"]],int)
    medians=[]
    for name in ("1_03_02","1_02_00"):
        movie=Path("data/raw/monotrack/TrackNetV2/Test/match3/video")/(name+".mp4")
        cap=cv2.VideoCapture(str(movie))
        samples=[]
        try:
            n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for i in np.linspace(0,n-1,9).round().astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
                ok,frame=cap.read()
                assert ok
                samples.append(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
        finally:
            cap.release()
        medians.append(np.median(samples,axis=0).astype(np.uint8))
    return camera_change(medians[1],medians[0],anchors)


def audit(rally,info):
    source,slug=rally.split("_",1)
    data=Path("data/raw")/("tracknetv3/Professional/match4" if source=="fuzhou" else "monotrack/TrackNetV2/Test/match3")
    with (data/"csv"/(slug+"_ball.csv")).open(encoding="utf-8-sig") as stream:
        labels={int(r["Frame"]):[float(r["X"]),float(r["Y"])] for r in csv.DictReader(stream) if int(r["Visibility"])==1}
    case=read_json_preserving_bom(OUT/(rally+".json"))
    cam=case["camera"]
    rvec=cv2.Rodrigues(np.array(cam["R"]))[0]
    frames,fps=info["frames"],info["fps"]
    with (OUT/(rally+".csv")).open(encoding="utf-8-sig") as stream:
        records=list(csv.DictReader(stream))
    dxmax=dumax=0.
    for method,d in case["variants"].items():
        rows=[r for r in records if r["variant"]==method]
        assert [int(r["frame"]) for r in rows]==list(range(frames))
        times=np.arange(frames)/fps
        tau=np.array(d["contact_times_s"]); owner=np.searchsorted(tau,times,side="right")-1
        truth=np.array([[np.nan,np.nan] if i not in labels else labels[i] for i in range(frames)])
        seen=np.array([r["x_m"]!="" for r in rows])
        pred=np.full_like(truth,np.nan)
        for j in range(len(tau)):
            take=np.flatnonzero((owner==j)&seen)
            if not len(take):
                continue
            v0=np.array(d["launches"][j]); k=d["drag"][j]
            t=times[take]-tau[j]
            def deriv(t,x):
                return np.r_[x[3:], [0,0,-GRAVITY]-k*np.linalg.norm(x[3:])*x[3:]]
            xyz=solve_ivp(deriv,(0,max(t[-1],1e-6)),v0,t_eval=t,method="DOP853",rtol=1e-10,atol=1e-12).y[:3].T.copy()
            uv=cv2.projectPoints(xyz,rvec,np.array(cam["t"]),np.array(cam["K"]),np.array([cam["k1"],0.,0.,0.]))[0][:,0,:]
            for idx,pt,px in zip(take,xyz,uv):
                row=rows[idx]
                dxmax=max(dxmax,float(np.linalg.norm(pt-[float(row[a]) for a in ("x_m","y_m","z_m")])))
                dumax=max(dumax,float(np.linalg.norm(px-[float(row[a]) for a in ("u_hat","v_hat")])))
            pred[take]=uv
        sched=(np.arange(frames)%4==2)&np.isfinite(truth).all(1)
        for i,row in enumerate(rows):
            assert int(row["scheduled_holdout"])==int(i%4==2) and int(row["visible"])==int(i in labels)
        for name,stat in d["scores"].items():
            strata=np.array([r["stratum"] for r in rows])
            target=sched if name=="whole_clip" else sched & (np.isin(strata,["between_hits","last_flight"]) if name=="all_flight" else strata==name)
            actual=target & np.isfinite(pred).all(1)
            assert target.sum()==stat["expected"] and actual.sum()==stat["predicted"]
            if actual.any():
                rmse=np.sqrt(np.mean(np.sum((pred[actual]-truth[actual])**2,axis=1)))
                assert abs(rmse-stat["available_rmse_px"])<2e-4
            assert (stat["full_rmse_px"] is not None)==bool(actual.any() and target.sum()==actual.sum())
    assert dxmax<2e-5 and dumax<2e-4
    video=cv2.VideoCapture(str(MOVIES/(rally+"-sync.mp4")))
    try:
        assert abs(video.get(cv2.CAP_PROP_FPS)-fps)<.01
        count=0
        while True:
            ok,img=video.read()
            if not ok:
                break
            assert img.shape[:2]==(540,1472)
            count+=1
        assert count==frames
    finally:
        video.release()
    return dict(original_frames=frames,decoded_replay_frames=count,target_pixels=int(sched.sum()),variants=len(case["variants"]),
                max_independent_world_delta_m=dxmax,max_independent_pixel_delta_px=dumax)


if __name__=="__main__":
    config=read_json_preserving_bom(CONFIG/"real_events.json")
    report={k:audit(k,v) for k,v in config.items()}
    write_json(OUT/"validation.json",dict(passed=True,rallies=report,
               bangkok_cross_clip_background=bangkok_cross_clip_check()))
