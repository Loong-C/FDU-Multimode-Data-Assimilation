"""Render and independently decode synchronized comparisons from sealed Stage 7.5 predictions."""
import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import imageio_ffmpeg
import numpy as np

from badminton.court import court_wireframe
from badminton.event_scores import match_times
from badminton.real_shots import read_json
from badminton.reconstruct import ROOT, write_json
from scripts.stage75_real import OUT, PROTOCOL, digest, output_file, text_digest


INK=(232,239,239)
MUTED=(170,183,184)
BG=(31,34,34)
OLD=(221,157,101)
KEPT=(208,221,218)
NEW=(111,222,133)
DROP=(103,119,251)
AUDIO=(115,196,250)
GAP=(231,156,208)
REF=(200,200,200)
LEFT=768
HEIGHT=432
WIDTH=1280
HEADER=53
TOTAL=706


def label(canvas,words,x,y,colour=INK,scale=.48):
    cv2.putText(canvas,str(words),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,colour,1,cv2.LINE_AA)


def xy3d(xyz):
    p=np.atleast_2d(xyz)
    return np.rint(np.c_[260+24*p[:,0]-24*p[:,1],254+6*p[:,0]+13*p[:,1]-29*p[:,2]]).astype(np.int32)


def event_audit(candidates,fit,truth,stage7_fitted):
    selected=fit["selected_indices"]
    fitted=fit["contact_times_s"]
    if len(selected)!=len(fitted) or len(set(selected))!=len(selected):
        raise ValueError("Event identities are missing or duplicated")
    baseline=[j for j,c in enumerate(candidates) if c["baseline"]]
    before=match_times(truth,[candidates[j]["time_s"] for j in baseline])
    if len(stage7_fitted)!=len(baseline):
        raise ValueError("Frozen Stage 7 output has lost event identities")
    before_fitted=match_times(truth,stage7_fitted)
    after=match_times(truth,fitted)
    prior={baseline[j]:r for r,j in before}
    old_fit={baseline[j]:r for r,j in before_fitted}
    final={selected[j]:r for r,j in after}
    refined=dict(zip(selected,fitted))
    rows=[]
    abstained=fit.get("optimizer_message")=="camera_rejected"
    for i,c in enumerate(candidates):
        action=("kept" if i in refined else "dropped") if c["baseline"] else ("added" if i in refined else "unused")
        if abstained:
            action="unassessed"
        rows.append(dict(id=c["id"],sources=c["sources"],baseline=c["baseline"],action=action,
                         nominal_s=c["time_s"],window_s=[c["earliest_s"],c["latest_s"]],
                         fitted_s=refined.get(i),reference_index_before=prior.get(i),
                         reference_index_stage7_fitted=old_fit.get(i),
                         reference_index_after=final.get(i)))
    missing_ref=set(range(len(truth)))-set(prior.values())
    recovered=[dict(id=c["id"],reference_s=float(truth[c["reference_index_after"]]),time_s=c["fitted_s"],
                    also_missed_by_stage7_fitted=c["reference_index_after"] not in old_fit.values())
               for c in rows if c["action"]=="added" and c["reference_index_after"] in missing_ref]
    return rows,recovered


def timeline(layer,rows,truth,t):
    x0,x1=232,WIDTH-22
    y0=HEADER+HEIGHT+28
    def x(s):
        return int(round(x0+(x1-x0)*np.clip((s-t[0])/(t[-1]-t[0]),0,1)))
    lanes=["Visual / velocity proposals","Occlusion proposals","Audio proposals",
           "Stage 7 visual hits","Stage 7.5 fitted hits","Reviewed hits (evaluation)"]
    ys=[y0+j*26 for j in range(len(lanes))]
    for title,y in zip(lanes,ys):
        label(layer,title,16,y+4,INK,.47)
        cv2.line(layer,(x0,y),(x1,y),(64,71,71),1)
    for c in rows:
        h=x(c["nominal_s"])
        for j,modalities,colour in [(0,{"vision","dynamics","onset"},MUTED),(1,{"gap"},GAP),(2,{"audio"},AUDIO)]:
            if modalities.intersection(c["sources"]):
                cv2.line(layer,(h,ys[j]-5),(h,ys[j]+5),colour,1,cv2.LINE_AA)
        if c["baseline"]:
            if c["action"]=="dropped":
                cv2.drawMarker(layer,(h,ys[3]),DROP,cv2.MARKER_TILTED_CROSS,8,1,cv2.LINE_AA)
            elif c["action"]=="unassessed":
                cv2.circle(layer,(h,ys[3]),4,MUTED,1,cv2.LINE_AA)
            else:
                cv2.circle(layer,(h,ys[3]),3,OLD,-1,cv2.LINE_AA)
        if c["fitted_s"] is not None:
            xf=x(c["fitted_s"])
            tint=NEW if c["action"]=="added" else KEPT
            cv2.line(layer,(h,ys[4]-8),(xf,ys[4]-4),tint,1,cv2.LINE_AA)
            if c["action"]=="added":
                cv2.drawMarker(layer,(xf,ys[4]),NEW,cv2.MARKER_CROSS,9,2,cv2.LINE_AA)
            else:
                cv2.circle(layer,(xf,ys[4]),3,KEPT,-1,cv2.LINE_AA)
    for when in truth:
        cv2.line(layer,(x(when),ys[5]-6),(x(when),ys[5]+6),REF,2,cv2.LINE_AA)
    label(layer,"x  dropped baseline hit",16,TOTAL-16,DROP)
    label(layer,"+  newly selected hit",260,TOTAL-16,NEW)
    label(layer,"Dot  retained hit",504,TOTAL-16,KEPT)
    label(layer,"Tilt above fitted mark = time refinement",746,TOTAL-16,MUTED)
    return x,ys[0]-10,ys[-1]+10


def flight_panel(layer,t,frame,fit,tint,width):
    positions=fit["_xyz"]
    tau=fit["contact_times_s"]
    # An isolated failed interval or a new window starts a fresh curve.
    lo=max(0,int(np.searchsorted(t,t[frame]-1.15)))
    previous=None
    for k in range(lo,frame+1):
        point=positions[k]
        if not np.isfinite(point).all():
            previous=None
            continue
        tip=tuple(xy3d(point)[0])
        owner=np.searchsorted(tau,t[k],side="right")
        if previous is not None and owner==previous[1]:
            cv2.line(layer,previous[0],tip,tint,width,cv2.LINE_AA)
        previous=(tip,owner)
        if k==frame:
            cv2.circle(layer,tip,4 if width==1 else 5,tint,width,cv2.LINE_AA)


def frame_message(rows,now):
    if rows and all(r["action"]=="unassessed" for r in rows):
        return "Camera rejected: contacts unassessed",MUTED
    events=[r for r in rows if r["action"]!="unused"]
    if not events:
        return "No selected or baseline hits",MUTED
    def instant(c):
        return c["fitted_s"] if c["fitted_s"] is not None else c["nominal_s"]
    c=min(events,key=lambda r:abs(instant(r)-now))
    if abs(instant(c)-now)>.21:
        return "",MUTED
    if c["action"]=="dropped":
        verdict="matched review" if c["reference_index_before"] is not None else "no review match"
        return f"Dropped {c['nominal_s']:.2f} s  |  {verdict}",DROP
    verdict="review match" if c["reference_index_after"] is not None else "unmatched"
    return f"{c['action'].title()} {c['nominal_s']:.2f} > {c['fitted_s']:.2f} s  |  {verdict}",NEW if c["action"]=="added" else KEPT


def audio_hash(path):
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-i",str(path),"-map","0:a:0",
         "-c:a","copy","-f","hash","-hash","sha256","-"]
    proc=subprocess.run(cmd,capture_output=True,text=True)
    if proc.returncode:
        if "matches no streams" in proc.stderr:
            return None
        raise RuntimeError(proc.stderr)
    return proc.stdout.strip()


def verify(movie,output,t):
    from badminton.audio_hits import read_clocked_pcm
    a=cv2.VideoCapture(str(movie)); b=cv2.VideoCapture(str(output))
    delta=[]; pts=[]; count=0
    try:
        assert a.isOpened() and b.isOpened()
        fps=a.get(cv2.CAP_PROP_FPS)
        assert abs(fps-b.get(cv2.CAP_PROP_FPS))<.001
        while True:
            ok,p=a.read(); rendered,q=b.read()
            if ok!=rendered:
                raise ValueError("Source and replay have different frame counts")
            if not ok:
                break
            pts.append(b.get(cv2.CAP_PROP_POS_MSEC)*.001)
            if count%round(fps)==0 or count==len(t)-1:
                small=cv2.resize(p,(LEFT,HEIGHT),interpolation=cv2.INTER_AREA)
                diff=cv2.absdiff(q[HEADER:HEADER+HEIGHT,:LEFT],small).mean()
                delta.append(float(diff))
            count+=1
        assert count==len(t) and max(delta)<10.
        e=float(np.max(np.abs(np.asarray(pts)-pts[0]-t)))
        assert e<.001,e
    finally:
        a.release();b.release()
    packets=audio_hash(movie)
    assert audio_hash(output)==packets
    sound=None
    if packets is not None:
        _,rate,source_runs,source_clock=read_clocked_pcm(movie)
        _,out_rate,output_runs,output_clock=read_clocked_pcm(output)
        assert rate==out_rate and source_clock["decoded_samples"]==output_clock["decoded_samples"]
        np.testing.assert_allclose(source_runs,output_runs,atol=1/rate,rtol=0.)
        sound=dict(sample_rate_hz=rate,decoded_samples=source_clock["decoded_samples"],
                   contiguous_runs_relative_to_video=source_runs)
    return dict(frames=count,fps=fps,max_source_clock_error_s=e,checked_source_images=len(delta),
                max_image_mean_absolute_difference=max(delta),source_and_replay_audio_packet_hash=packets,
                source_and_replay_decoded_audio_clock=sound)


def render(tag,mode,arm,seal):
    from scripts.stage75_real_score import reference
    file=output_file(tag,mode)
    old_file=output_file(tag,mode,"stage7"); new_file=output_file(tag,mode,arm)
    for path in (file,old_file,new_file):
        if text_digest(path)!=seal["sha256"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Unsealed observations or predictions: {path}")
    obs,old,new=map(read_json,(file,old_file,new_file))
    t=np.asarray(obs["times_s"])
    ref=reference(tag,len(t))
    truth=ref["hits"]
    pool=obs["candidates_av" if arm=="audio" else "candidates"]
    rows,recovered=event_audit(pool,new,truth,old["selected_event_times_s"])
    counts=dict(Counter(e["action"] for e in rows))
    for f in (old,new):
        f["_xyz"]=np.asarray(f["position_m"],float)
        assert f["_xyz"].shape==(len(t),3)
    movie=ROOT/read_json(PROTOCOL)["rallies"][tag]["movie"]
    path=ROOT/"artifacts/stage75"/f"{tag}-{mode}-{arm}-sync.mp4"
    path.parent.mkdir(parents=True,exist_ok=True)
    template=np.full((TOTAL,WIDTH,3),BG,np.uint8)
    label(template,tag.replace("_"," "),16,32,INK,.80)
    method="AV search" if arm=="audio" else "Visual search"
    if arm=="audio" and obs["audio_status"]=="no_audio_stream":
        method+=" / no audio stream"
    label(template,f"{mode.upper()}    |    {method}",395,31,MUTED,.55)
    right=template[HEADER:HEADER+HEIGHT,LEFT:]
    label(right,"Reconstructed flight   /   oblique view",16,34,INK,.62)
    label(right,"Stage 7",16,65,OLD,.55)
    label(right,"Stage 7.5",145,65,NEW,.55)
    for key,points in court_wireframe().items():
        colour=(132,147,141) if key.startswith(("net","post")) else (94,109,102)
        cv2.polylines(right,[xy3d(points)],False,colour,1,cv2.LINE_AA)
    x,top,bottom=timeline(template,rows,truth,t)
    cap=cv2.VideoCapture(str(movie))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        assert cap.isOpened() and len(t)==int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert np.max(abs(t-np.arange(len(t))/fps))<.001
        with TemporaryDirectory(dir=path.parent) as tmp:
            target=Path(tmp)/"render.mp4"
            command=[imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24",
                     "-s",f"{WIDTH}x{TOTAL}","-r",str(Fraction(fps).limit_denominator(100000)),"-i","-",
                     "-i",str(movie),"-map","0:v:0","-map","1:a:0?","-c:a","copy","-c:v","libx264",
                     "-preset","veryfast","-threads","2","-pix_fmt","yuv420p","-crf","21","-movflags","+faststart",str(target)]
            with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
                try:
                    for i,now in enumerate(t):
                        ok,frame=cap.read()
                        if not ok:
                            raise ValueError(f"Source ends before frame {i}")
                        view=template.copy()
                        view[HEADER:HEADER+HEIGHT,:LEFT]=cv2.resize(frame,(LEFT,HEIGHT),interpolation=cv2.INTER_AREA)
                        panel=view[HEADER:HEADER+HEIGHT,LEFT:]
                        flight_panel(panel,t,i,old,OLD,1)
                        flight_panel(panel,t,i,new,NEW,2)
                        label(panel,"Stage 7     "+old["frame_status"][i].replace("_"," "),16,363,OLD)
                        label(panel,"Stage 7.5   "+new["frame_status"][i].replace("_"," "),16,387,NEW)
                        message,colour=frame_message(rows,now)
                        label(panel,message,16,416,colour,.54)
                        label(view,f"Frame {i} / {len(t)-1}     {now:.2f} s",950,31,INK,.56)
                        cv2.line(view,(x(now),top),(x(now),bottom),(228,230,240),1,cv2.LINE_AA)
                        encoder.stdin.write(view.tobytes())
                finally:
                    encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("FFmpeg replay encoder failed")
            audit=verify(movie,target,t)
            target.replace(path)
    finally:
        cap.release()
    return dict(rally=tag,arm=arm,mode=mode,file=path.relative_to(ROOT).as_posix(),sha256=digest(path),
                source_sha256=digest(movie),observations_sha256=text_digest(file),stage7_sha256=text_digest(old_file),
                stage75_sha256=text_digest(new_file),source_clock_verification=audit,event_actions=counts,
                new_hits_matching_previously_unmatched_reference=recovered,events=rows,
                selected_unmatched=sum(c["fitted_s"] is not None and c["reference_index_after"] is None for c in rows),
                missed_reviewed_hits=len(truth)-sum(c["reference_index_after"] is not None for c in rows),
                unmatched_baseline_hits_removed=sum(c["action"]=="dropped" and c["reference_index_before"] is None for c in rows),
                stage7_finite_frames=int(np.isfinite(old["_xyz"]).all(1).sum()),
                stage75_finite_frames=int(np.isfinite(new["_xyz"]).all(1).sum()))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rally",action="append")
    cli.add_argument("--mode",choices=["holdout","deployment"],default="holdout")
    cli.add_argument("--arm",choices=["geometry_terminal","audio"],default="audio")
    args=cli.parse_args()
    seal=read_json(OUT/"seal.json")
    movies=[]
    for tag in args.rally or ("bangkok_1_03_02","kapal","match1_1_02_00","yonex"):
        movie=render(tag,args.mode,args.arm,seal)
        movies.append(movie)
        print(tag,movie["event_actions"],movie["new_hits_matching_previously_unmatched_reference"],flush=True)
    write_json(ROOT/"results/stage75/replays.json",dict(
        interpretation="Selections are identified by candidate ID. A new recovery is a non-baseline nomination selected within 100 ms of a scored contact unmatched by the frozen nominal visual list. Reviewed contacts are drawn only after all predictions are sealed.",
        verification="All frames decoded, original FPS and per-frame clock checked, source panel compared at one-second intervals and original audio packet checksum compared where present.",replays=movies))


if __name__=="__main__":
    main()
