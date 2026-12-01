"""Post-failure data preparation; preserve archived observations and event versions."""
from dataclasses import asdict
from hashlib import sha256
import json

import cv2
import numpy as np

from badminton.camera import Camera
from badminton.depth2_broadcast_camera import neutral_court
from badminton.observations import ContactWindow
from badminton.rally import TerminalEvent
from badminton.reconstruct_rally import finite_values
from badminton.video_court import calibrate_video
from badminton.video_players import _floor,track_players
from badminton.video_rally import main_interval,read_shuttle
from scripts.depth2_broadcast_features import CFG,OLD,OUT,ROOT,WEIGHT,estimate_phase,infer_pose,read_json,source

PROTOCOL=read_json(ROOT/"configs/depth2/broadcast-recovery.json")
DEST=OUT/"recovery"


def metadata(tag):
    if tag=="petronas":
        from scripts.stage7c_reference import _labels
        align=read_json(ROOT/"results/stage7c/reference/alignment.json")["clips"][tag]
        start,n=align["source_start_frame"],align["n_frames"]
        labels=_labels(tag)
        hit=sorted(k-start for k,v in labels.items() if "hit" in v and 0<=k-start<n)
        end,kind=min((k-start,"ground" if "bounce" in v else "net") for k,v in labels.items()
                     if hit[-1]<k-start<n and {"net_hit","bounce"} & v)
        fps=align["fps"]; source_note="publisher BFMD manual shot_type; verified source registration"
        contacts=[asdict(ContactWindow.from_frames(i/fps,2,fps,source_note)) for i in hit]
        terminal=asdict(TerminalEvent(kind,end/fps,source_note,2/fps))
        cache=ROOT/"data/work/stage7/bfmd"/tag
        return ROOT/"data/raw/bfmd/demo_petronas.mp4",cache/"shuttle",cache,contacts,terminal
    if tag.startswith("test_match1"):
        protocol=read_json(ROOT/"configs/hit-events/extra-match.json")
        row=next(c for c in protocol["clips"] if c["id"]==tag)
        fps=row["fps"]
        note=protocol["reference_type"]
        contacts=[]
        for c in row["contacts"]:
            a,b=c["range_inclusive"]
            contacts.append(asdict(ContactWindow(c["frame"]/fps,a/fps,b/fps,note)))
        term=row["terminal"];a,b=term["range_inclusive"]
        terminal=asdict(TerminalEvent(term["kind"],term["frame"]/fps,note,max(.5,(b-a)/2)/fps))
        return ROOT/row["video"],ROOT/"data/work/hit_detection"/tag,None,contacts,terminal
    feat=read_json(OUT/"features"/(tag+".json"))
    _,_,cache,movie=source(tag)
    return movie,cache/"shuttle",cache,feat["contacts"],feat["terminal"]


def record_pose(movie,cam,view,mask,t,uv,feet,hits):
    assert sha256(WEIGHT.read_bytes()).hexdigest()==OLD["pose_sha256"]
    net=cv2.dnn.readNet(str(WEIGHT))
    ids=[int(abs(t-h["time_s"]).argmin()) for h in hits]
    phase,phase_costs,proxies=estimate_phase(cam,ids,uv,feet,mask,False)
    cap=cv2.VideoCapture(str(movie))
    rows=[]
    try:
        for j,f in enumerate(ids):
            side=(phase+j)%2
            floor=_floor(cam,feet[f,side]) if view[f] and np.isfinite(feet[f,side]).all() else None
            row=dict(frame=f,side=side,foot_xy=None if floor is None else floor.tolist(),wrists=[],refined_uv=None,
                     refined_frame=None,ball_proxy_uv=proxies[j])
            if floor is not None:
                for i in range(max(0,f-2),min(len(t),f+3)):
                    if not view[i] or not np.isfinite(feet[i,side]).all():
                        continue
                    cap.set(cv2.CAP_PROP_POS_FRAMES,i)
                    ok,img=cap.read()
                    if not ok:
                        raise ValueError(f"missing frame {i}")
                    row["wrists"].extend(dict(frame=i,**w) for w in infer_pose(net,img,cam,feet[i,side],CFG["features"]))
            rows.append(row)
    finally:
        cap.release()
    return rows,phase_costs


def prepare(tag):
    movie,detector,cache,contacts,end=metadata(tag)
    t,uv,confidence=read_shuttle(detector/"shuttle.csv")
    meta=read_json(detector/"shuttle.json")
    digest=sha256(movie.read_bytes()).hexdigest()
    assert digest==meta["cache_key"]["video_sha256"]
    # CSVs may be checked out CRLF/LF on different hosts; detector CSVs are binary-hashed at extraction.
    assert sha256((detector/"shuttle.csv").read_bytes()).hexdigest()==meta["output_sha256"]["shuttle.csv"]
    court=read_json(cache/"court.json") if cache is not None else calibrate_video(movie)
    original_reason=court.get("reason")
    neutral=False
    if court.get("camera") is None:
        try:
            court=neutral_court(movie)
            neutral=True
        except (ValueError,np.linalg.LinAlgError,cv2.error) as exc:
            court=dict(camera=None,status="rejected",reason=str(exc),stable_mask=[False]*len(t))
    cam=Camera.from_dict(court["camera"]) if court["camera"] is not None else None
    view=main_interval(court["stable_mask"])
    mask=view & (np.arange(len(t))%4!=2)
    sensed=uv.copy()
    sensed[~mask]=np.nan
    variants={"original":contacts}
    if tag=="match1_1_01_00":
        f=PROTOCOL["match1_revised_missing_hit_frame"];a,b=PROTOCOL["match1_revised_window"]
        added=asdict(ContactWindow(t[f],t[a],t[b],"Post-hoc AI visual confirmation of far overhead in original frames 568-570"))
        variants["revised"]=sorted(contacts+[added],key=lambda x:x["time_s"])
    associations={}
    if cam:
        if cache is not None and not neutral:
            with np.load(cache/"players.npz") as tracked:
                feet=tracked["feet_px"]
        else:
            feet,_=track_players(movie,cam,view)
        for key,hit in variants.items():
            rows,phase=record_pose(movie,cam,view,mask,t,sensed,feet,hit)
            associations[key]=dict(rows=rows,phase_costs=phase,contacts=hit)
    else:
        associations={k:dict(rows=[],phase_costs=[],contacts=v) for k,v in variants.items()}
    data=dict(video_sha256=digest,camera=court["camera"],prior_camera_failure=original_reason,used_achromatic=neutral,
              camera_audit=court.get("diagnostics",{}),camera_failure=court.get("reason"),times_s=t.tolist(),
              uv=finite_values(sensed),fit_mask=mask.tolist(),view_mask=view.tolist(),terminal=end,variants=associations)
    path=DEST/"inputs"/(tag+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n",encoding="utf8")
    return data
