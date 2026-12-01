"""Third frozen round: transfer an oblique floor-line camera and the V2 body fit."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np

from badminton.camera import Camera
from badminton.depth2_broadcast_oblique import calibrate
from badminton.observations import ContactWindow
from badminton.rally import TerminalEvent
from badminton.reconstruct_rally import finite_values
from badminton.video_court import calibrate_video
from badminton.video_players import track_players
from badminton.video_rally import main_interval,read_shuttle
from scripts.depth2_broadcast_features import OUT,ROOT,archive_hash,read_json,write_json
from scripts.depth2_broadcast_recovery import protocol_hashes,solve
from scripts.depth2_broadcast_recovery_data import record_pose
from scripts.depth2_broadcast_recovery_score import inspect_fit
from scripts.stage75_real_review import native_track
from scripts.stage7a_real_net import summary

SPEC=read_json(ROOT/"configs/depth2/broadcast-oblique.json")
TARGET=OUT/"oblique"


def hashes():
    names=("configs/depth2/broadcast-oblique.json","badminton/depth2_broadcast_oblique.py","scripts/depth2_broadcast_oblique.py")
    return dict(protocol_hashes(),**{k:archive_hash(ROOT/k) for k in names})


def record(tag):
    for file in SPEC["timing_sources"]:
        table=read_json(ROOT/file)
        for r in table["clips"]:
            if r["id"]==tag:
                return r,table["reference_type"]
    raise KeyError(tag)


def extract(tag):
    meta,note=record(tag)
    movie=ROOT/meta["video"]
    assert sha256(movie.read_bytes()).hexdigest()==meta["video_sha256"]
    path=(tag.replace("test_match2_","timing_test_").replace("professional_match2_","timing_professional_"))
    cache=ROOT/"data/work/hit_detection"/path
    obs=read_json(cache/"shuttle.json")
    assert obs["cache_key"]["video_sha256"]==meta["video_sha256"]
    assert sha256((cache/"shuttle.csv").read_bytes()).hexdigest()==obs["output_sha256"]["shuttle.csv"]
    t,uv,_=read_shuttle(cache/"shuttle.csv")
    assert len(t)==meta["decoded_frames"] and not meta["camera_cuts"]
    court=calibrate_video(movie)
    reason=court.get("reason")
    corrected=False
    if court.get("camera") is None:
        try:
            court=calibrate(movie)
            corrected=True
        except (ValueError,np.linalg.LinAlgError) as exc:
            court=dict(camera=None,stable_mask=[False]*len(t),reason=str(exc),diagnostics={})
    view=main_interval(court["stable_mask"])
    fitmask=view&(np.arange(len(t))%4!=2)
    sensed=uv.copy()
    sensed[~fitmask]=np.nan
    windows=[]
    for item in meta["contacts"]+meta.get("interval_only_contacts",[]):
        lo,hi=item["range_inclusive"]
        mid=t[item["frame"]] if "frame" in item else (t[lo]+t[hi])/2
        source=note if "frame" in item else note+"; midpoint initializes interval-only contact"
        windows.append(asdict(ContactWindow(mid,t[lo],t[hi],source)))
    windows.sort(key=lambda h:h["time_s"])
    end=meta["terminal"];lo,hi=end["range_inclusive"]
    terminal=asdict(TerminalEvent(end["kind"],t[end["frame"]],note,max(float(t[hi]-t[lo])/2,.5/meta["fps"])))
    rows,phase=[],[]
    if court.get("camera"):
        cam=Camera.from_dict(court["camera"])
        feet,_=track_players(movie,cam,view)
        rows,phase=record_pose(movie,cam,view,fitmask,t,sensed,feet,windows)
    data=dict(camera=court.get("camera"),times_s=t.tolist(),uv=finite_values(sensed),fit_mask=fitmask.tolist(),
              view_mask=view.tolist(),video_sha256=meta["video_sha256"],prior_camera_failure=reason,
              camera_failure=court.get("reason"),used_oblique=corrected,camera_audit=court["diagnostics"],
              terminal=terminal,variants=dict(original=dict(rows=rows,phase_costs=phase,contacts=windows)))
    dest=TARGET/"inputs"/(tag+".json")
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n",encoding="utf8")
    return data


def run(job):
    tag,arm=job
    d=read_json(TARGET/"inputs"/(tag+".json"))
    r,note=record(tag)
    f=solve(d,"original",arm)
    f.update(tag=tag,mode=arm,video_sha256=d["video_sha256"],contacts=d["variants"]["original"]["contacts"],
             feet_xy_m=[v["foot_xy"] or [None,None] for v in d["variants"]["original"]["rows"]],reviewed_terminal=d["terminal"])
    (TARGET/"fits"/f"{tag}-{arm}.json").write_text(json.dumps(f,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n",encoding="utf8")
    t=np.array(f["times_s"])
    uv=native_track(ROOT/r["video"],len(t))
    pred,audit=inspect_fit(f,t)
    a=(t>=f["contacts"][0]["time_s"]-1e-7)&(t<=d["terminal"]["time_s"]+1e-7)
    panel=a&(np.arange(len(t))%4==2)&np.isfinite(uv).all(1)
    available=panel&np.isfinite(pred).all(1)
    ss=float(np.sum((pred[available]-uv[available])**2))
    print(tag,arm,sum(available),"/",sum(panel),f["segment_status"].count("ok"),"/",len(f["contacts"]),flush=True)
    return dict(tag=tag,arm=arm,panel_n=int(panel.sum()),predicted=int(available.sum()),sse_px2=ss,
                rmse_px=(ss/available.sum())**.5 if available.any() else None,numeric_audit=audit,
                active_n=int(a.sum()),active_predicted=int((a&np.isfinite(pred).all(1)).sum()),
                net=summary(f["net"]),status=dict(Counter(f["segment_status"])),camera_audit=d["camera_audit"],
                used_oblique=d["used_oblique"],camera_failure=d["camera_failure"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=["development","confirmation"])
    cli.add_argument("--workers",type=int,default=3)
    cli.add_argument("--reextract",action="store_true")
    args=cli.parse_args()
    if args.phase=="confirmation":
        assert read_json(TARGET/"selection.json")["sha256"]==hashes()
    tags=SPEC[args.phase]
    for tag in tags:
        if args.reextract or not (TARGET/"inputs"/(tag+".json")).exists():
            extract(tag)
    (TARGET/"fits").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(run,[(t,a) for t in tags for a in ("body","known_returns")]))
    write_json(TARGET/(args.phase+".json"),rows)
    if args.phase=="development":
        write_json(TARGET/"selection.json",dict(sha256=hashes(),development=tags,confirmation=SPEC["confirmation"]))
