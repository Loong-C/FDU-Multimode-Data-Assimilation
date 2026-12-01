"""Source-clock automatic body landmarks at supplied hit windows (no scoring labels)."""
from dataclasses import asdict
from hashlib import sha256

import cv2
import numpy as np
from scipy.special import expit

from badminton.camera import Camera
from badminton.depth_broadcast import upright_plane
from badminton.observations import ContactWindow
from badminton.rally import TerminalEvent
from badminton.real_shots import read_json
from badminton.reconstruct import ROOT, write_json
from badminton.video_players import _floor
from scripts.depth_broadcast_features import CFG as OLD, WEIGHT, archive_hash, estimate_phase, human_events

CFG=read_json(ROOT/"configs/depth2/broadcast.json")
OUT=ROOT/"results/depth2/broadcast"
EXTERNAL=CFG["external_reviewed"]+CFG["external_publisher_manual"]


def source(tag):
    if tag in EXTERNAL:
        item=read_json(ROOT/"configs/stage75/real.json")["rallies"][tag]
        path=ROOT/"results/stage75/real/observations"/f"{tag}-holdout.json"
        return read_json(path),path,ROOT/item["cache"],ROOT/item["movie"]
    path=ROOT/"results/stage7b/rallies"/(tag+".json")
    movie=ROOT/read_json(ROOT/"configs/stage7/video.json")["test"][tag]
    return read_json(path)["observations"],path,ROOT/"data/work/stage7/auto"/tag,movie


def events(tag, times):
    if tag not in EXTERNAL:
        return human_events(tag)
    if tag in CFG["external_publisher_manual"]:
        from scripts.stage7c_reference import _labels
        record=read_json(ROOT/"results/stage7c/reference/alignment.json")["clips"][tag]
        assert record["status"]=="ok" and len(times)==record["n_frames"]
        start=record["source_start_frame"]
        labels=_labels(tag)
        hits=sorted(f-start for f,v in labels.items() if "hit" in v and 0<=f-start<len(times))
        end,kind=min((f-start,"net" if "net_hit" in v else "ground")
                     for f,v in labels.items() if hits[-1]<f-start<len(times) and {"net_hit","bounce"} & v)
        note="BFMD publisher manual shot_type, verified clip frame registration"
    else:
        rec=read_json(ROOT/"configs/stage75/real-reference.json")[tag]
        assert rec["source_complete"] and not rec.get("omitted_video_transitions")
        hits,end,kind=rec["hit_frames"],rec["terminal_frame"],rec["terminal_kind"]
        note=rec["provenance"]
    period=float(np.median(np.diff(times)))
    windows=[asdict(ContactWindow.from_frames(times[i],2,1/period,note)) for i in hits]
    terminal=asdict(TerminalEvent(kind,times[end],note,2*period))
    return windows,terminal,False


def contact_ray(times, uv, mask, center_frame):
    """Find the smallest discrepancy of local incoming and outgoing linear extrapolations."""
    visible=np.flatnonzero(mask & np.isfinite(uv).all(axis=1))
    best=None
    for candidate in range(max(0,center_frame-2),min(len(times),center_frame+3)):
        t=times[candidate]
        anchors=[]
        for side in (-1,1):
            delta=(times[visible]-t)*side
            ids=visible[(delta>0)&(delta<=.19)]
            ids=ids[-4:] if side<0 else ids[:4]
            if len(ids)<2:
                break
            x=np.column_stack([np.ones(len(ids)),times[ids]-t])
            coeff=np.linalg.lstsq(x,uv[ids],rcond=None)[0]
            anchors.append(coeff[0])
        if len(anchors)==2:
            gap=np.linalg.norm(anchors[0]-anchors[1])
            if best is None or (gap,abs(candidate-center_frame))<best[:2]:
                best=(gap,abs(candidate-center_frame),candidate,np.mean(anchors,axis=0))
    return (None,None) if best is None else (best[2],best[3].tolist())


def infer_pose(net, frame, cam, px, cfg):
    """Return both independent image joints and the model's uncertain relative optical depth."""
    floor=_floor(cam,px)
    if floor is None:
        return []
    head=cam.project([*floor,cfg["nominal_body_height_m"]])
    width=np.linalg.norm(head-px)*cfg["square_crop_multiplier"]
    if width<8:
        return []
    offset=(head+px)/2-width/2
    matrix=np.array([[width/256,0,offset[0]],[0,width/256,offset[1]]])
    crop=cv2.warpAffine(frame,matrix,(256,256),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    net.setInput(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)[None].astype(np.float32)/255.)
    names=net.getUnconnectedOutLayersNames()
    output=dict(zip(names,net.forward(names)))
    if output["Identity_1"].item()<cfg["pose_score"]:
        return []
    image=output["Identity"].reshape(39,5)
    world=output["Identity_4"].reshape(39,3)
    joint_px=image[:,:2]*width/256+offset
    if np.linalg.norm(joint_px[[27,28]].mean(axis=0)-px)>.35*width:
        return []
    ankle_z=float(world[[27,28],2].mean())
    rows=[]
    for sh,el,wr in ((11,13,15),(12,14,16)):
        visible=float(expit(image[[sh,wr],3:5]).min())
        if visible<cfg["landmark_score"]:
            continue
        base=upright_plane(cam,floor,joint_px[[sh,el,wr]])
        if np.linalg.norm(base[-1]-base[0])>1.1:
            continue
        _,rays=cam.rays(joint_px[[el,wr]])
        dz=np.clip(world[[el,wr],2]-ankle_z,-cfg["network_depth_cap_m"],cfg["network_depth_cap_m"])
        correction=rays*(dz/(rays@cam.R[2]))[:,None]
        rows.append(dict(hand=wr-15,xyz=base[-1].tolist(),uv=joint_px[wr].tolist(),shoulder_uv=joint_px[sh].tolist(),
                         elbow_uv=joint_px[el].tolist(),elbow_xyz=base[1].tolist(),elbow_shift=correction[0].tolist(),wrist_shift=correction[1].tolist(),
                         elbow_visible=float(expit(image[el,3:5]).min()),visibility=visible))
    return rows


def moving_shaft(detector,gray,context,cam,floor,wrist):
    """Watch for moving line segments beyond the hand. A line need not come from a racket."""
    cfg=CFG["shaft"]
    w=np.asarray(wrist["uv"])
    forearm=w-np.array(wrist["elbow_uv"])
    length=np.linalg.norm(forearm)
    if length<1 or wrist["elbow_visible"]<CFG["features"]["landmark_score"] or not context:
        return None
    forearm/=length
    scale=cam.focal_px/(cam.R[2]@wrist["xyz"]+cam.t[2])
    radius=int(np.ceil(1.0*scale))
    x,y=np.round(w).astype(int)
    h,width=gray.shape
    left,right=max(0,x-radius),min(width,x+radius+1)
    top,bottom=max(0,y-radius),min(h,y+radius+1)
    crop=gray[top:bottom,left:right]
    if min(crop.shape,default=0)<12:
        return None
    segments=detector.detect(crop)[0]
    if segments is None:
        return None
    movement=np.max([cv2.absdiff(crop,img[top:bottom,left:right]) for img in context],axis=0)
    best=None
    for seg in segments.reshape(-1,2,2):
        p=seg+[left,top]
        if np.linalg.norm(p[0]-w)>np.linalg.norm(p[1]-w):
            p=p[::-1]
        direction=p[1]-p[0]
        span=np.linalg.norm(direction)
        near=np.linalg.norm(p[0]-w)/scale
        if not cfg["min_length_m"]<span/scale<cfg["max_length_m"] or near>cfg["max_near_wrist_m"]:
            continue
        direction/=span
        cosine=direction@forearm
        if cosine<cfg["min_distal_cosine"] or (p[0]-w)@direction<-.08*scale:
            continue
        points=np.rint(np.linspace(.1,.95,15)[:,None]*(p[1]-p[0])+p[0]-[left,top]).astype(int)
        intensity=np.median(movement[points[:,1],points[:,0]])
        if intensity<cfg["min_foreground_luma"]:
            continue
        score=(1-near/.35)*min(1.,intensity/30)*min(1.,span/(.45*scale))*(.55+.45*cosine)
        if score<cfg["score_threshold"] or (best and score<=best["score"]):
            continue
        tip_uv=w+direction*min(.68*scale,max(np.linalg.norm(p[1]-w),.42*scale))
        tip=upright_plane(cam,floor,tip_uv)
        best=dict(score=float(score), endpoints_uv=p.tolist(),tip_uv=tip_uv.tolist(),tip_xyz=tip.tolist())
    return best


def extract(tag,net):
    auto,path,cache,movie=source(tag)
    times=np.asarray(auto["times_s"])
    hit,end,censored=events(tag,times)
    view=np.asarray(auto["view_mask"],bool)
    mask=view & np.asarray(auto["fit_mask"],bool)
    assert not mask[np.arange(len(mask))%4==2].any()
    digest=sha256(movie.read_bytes()).hexdigest()
    assert digest==read_json(cache/"shuttle/shuttle.json")["cache_key"]["video_sha256"]
    frames=[int(abs(times-h["time_s"]).argmin()) for h in hit]
    rows=[dict(frame=f,side=None,foot_xy=None,ball_proxy_uv=None,refined_frame=None,refined_uv=None,wrists=[]) for f in frames]
    header=dict(tag=tag,video_sha256=digest,archive_sha256=archive_hash(path),contacts=hit,terminal=end,
                camera_accepted=bool(auto["camera"]),left_censored=censored,rows=rows)
    if not auto["camera"]:
        return header
    cam=Camera.from_dict(auto["camera"])
    with np.load(cache/"players.npz",allow_pickle=False) as data:
        feet=data["feet_px"]
    header["player_sha256"]=sha256((cache/"players.npz").read_bytes()).hexdigest()
    uv=np.asarray(auto["uv"],float)
    phase,scores,proxies=estimate_phase(cam,frames,uv,feet,mask,censored)
    header["phase_costs"]=scores
    cap=cv2.VideoCapture(str(movie))
    detector=cv2.createLineSegmentDetector()
    try:
        for j,(f,row) in enumerate(zip(frames,rows)):
            side=(phase+j)%2
            row.update(side=side,ball_proxy_uv=proxies[j])
            if censored and j==0:
                continue
            rframe,ruv=contact_ray(times,uv,mask,f)
            row.update(refined_frame=rframe,refined_uv=ruv)
            if not (view[f] and np.isfinite(feet[f,side]).all()):
                continue
            floor=_floor(cam,feet[f,side])
            if floor is None:
                continue
            row["foot_xy"]=floor.tolist()
            nearby={}
            for idx in range(max(0,f-5),min(len(times),f+6)):
                if not view[idx]:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
                ok,image=cap.read()
                if not ok:
                    raise ValueError(f"Failed to read {movie} frame {idx}")
                nearby[idx]=(image,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
            for i in range(max(0,f-2),min(len(times),f+3)):
                if not (view[i] and np.isfinite(feet[i,side]).all()):
                    continue
                image,gray=nearby[i]
                context=[nearby[idx][1] for idx in (i-3,i+3) if idx in nearby]
                floor_i=_floor(cam,feet[i,side])
                for wrist in infer_pose(net,image,cam,feet[i,side],CFG["features"]):
                    shaft=moving_shaft(detector,gray,context,cam,floor_i,wrist)
                    row["wrists"].append(dict(frame=i,shaft=shaft,**wrist))
    finally:
        cap.release()
    return header


def prepare(tags):
    if sha256(WEIGHT.read_bytes()).hexdigest()!=OLD["pose_sha256"]:
        raise ValueError("Unexpected pose model")
    net=cv2.dnn.readNet(str(WEIGHT))
    folder=OUT/"features"
    folder.mkdir(parents=True,exist_ok=True)
    for tag in tags:
        feat=extract(tag,net)
        write_json(folder/(tag+".json"),feat)
