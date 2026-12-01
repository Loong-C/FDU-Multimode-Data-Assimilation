"""Re-measure moving shuttle centroids in native RGB and replace the sole training observation."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_broadcast_pose import BodyContact
from badminton.rally import fit_rally
from badminton.reconstruct_rally import from_bundle
from badminton.video_rally import read_shuttle
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_broadcast_features import CFG,OUT,ROOT,archive_hash,read_json,source,write_json

SPEC=read_json(ROOT/"configs/depth2/broadcast-rgb.json")
DEST=OUT/"rgb"


def centre(frames,uv):
    # All measurements made in native pixels. The other times provide local background only.
    h,w=frames[3].shape
    scale=w/1280.
    radius=max(5,round(10*scale))
    x,y=np.rint(uv).astype(int)
    if not (radius<=x<w-radius and radius<=y<h-radius):
        return None
    roi=np.s_[y-radius:y+radius+1,x-radius:x+radius+1]
    current=frames[3][roi].astype(np.float32)
    bg=np.median(np.stack([frames[k][roi] for k in (0,1,5,6)]),axis=0)
    diff=current-bg
    yy,xx=np.indices(diff.shape)
    dist=np.hypot(xx+x-radius-uv[0],yy+y-radius-uv[1])
    surround=diff[dist>radius*.8]
    bias=np.median(surround)
    threshold=max(7.,3.*1.4826*np.median(np.abs(surround-bias)))
    mask=(diff>bias+threshold)&(dist<=radius)&(current>np.median(current)+7.)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    best=None
    for i in range(1,n):
        area=stats[i,cv2.CC_STAT_AREA]
        if not max(2,1.5*scale**2)<=area<=95*scale**2+3 or max(stats[i,2:4])>15*scale+1:
            continue
        py,px=np.nonzero(labels==i)
        weights=np.clip(diff[py,px]-bias,1.,110.)
        point=np.average(np.column_stack([px,py]),axis=0,weights=weights)+[x-radius,y-radius]
        displacement=np.linalg.norm(point-uv)
        if displacement<=.80*radius:
            merit=weights.sum()*np.exp(-.5*(displacement/max(2,3.5*scale))**2)
            if best is None or merit>best[0]:
                best=merit,point
    return None if best is None else best[1]


def extract(tag,shifted=False):
    auto,_,cache,movie=source(tag)
    expected=read_json(OUT/"features"/(tag+".json"))["video_sha256"]
    assert sha256(movie.read_bytes()).hexdigest()==expected
    t,uv,_=read_shuttle(cache/"shuttle"/"shuttle.csv")
    assert np.max(np.abs(t-np.array(auto["times_s"])))<1e-6
    offsets=[(0,0)]
    if shifted:
        offsets.extend((n if axis==0 else 0,n if axis==1 else 0) for n in (-3,-2,-1,1,2,3) for axis in (0,1))
    arrays=np.full((len(offsets),len(t),2),np.nan)
    found=np.zeros((len(offsets),len(t)),bool)
    window=deque(maxlen=7)
    cap=cv2.VideoCapture(str(movie))
    try:
        for j in range(len(t)):
            ok,frame=cap.read()
            if not ok:
                raise RuntimeError("Missing frame in registered source")
            window.append(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
            idx=j-3
            if len(window)!=7 or not np.isfinite(uv[idx]).all():
                continue
            for b,shift in enumerate(offsets):
                raw=uv[idx]+shift
                detected=centre(window,raw)
                if detected is not None:
                    arrays[b,idx]=detected-raw
                    found[b,idx]=True
    finally:
        cap.release()
    DEST.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(DEST/(tag+".npz"),uv=uv,delta=np.nan_to_num(arrays),found=found,
                        offsets=np.asarray(offsets),video_sha256=expected)


def fit(job):
    tag,weight=job
    auto=source(tag)[0]
    feat=read_json(OUT/"features"/(tag+".json"))
    t=np.array(auto["times_s"])
    with np.load(DEST/(tag+".npz")) as stored:
        xyz=stored["uv"]+weight*stored["delta"][0]
        found=stored["found"][0]
        raw=stored["uv"]
        assert str(stored["video_sha256"])==feat["video_sha256"]
    mask=np.array(auto["fit_mask"],bool)&np.array(auto["view_mask"],bool)
    bundle=dict(camera=auto["camera"],times_s=t,uv=xyz,fit_mask=mask,contacts=feat["contacts"],
                feet_xy_m=[r["foot_xy"] or [None,None] for r in feat["rows"]],terminal=feat["terminal"],
                source="native moving-foreground centroid fused once with the automatic detector")
    cam,obs,mask=from_bundle(bundle)
    reach=BodyContact(cam,feat["rows"],"forearm_tip",CFG)
    with threadpool_limits(limits=1):
        fitted=fit_rally(cam,obs,mask,fixed_k=CFG["fit"]["fixed_drag"],max_nfev=CFG["fit"]["max_nfev"],contact_evidence=reach)
        position,_=fitted.predict(t)
    available=np.isfinite(position).all(1)
    pred=np.full_like(xyz,np.nan)
    pred[available]=cam.project(position[available])
    ref,sparse=inputs_for_score(tag,feat)
    active=(t>=feat["contacts"][0]["time_s"]-1e-7)&(t<=feat["terminal"]["time_s"]+1e-7)
    panel=active&(np.arange(len(t))%4==2)&np.isfinite(ref).all(1)
    assert not np.any(panel&fitted.fit_mask)
    direct=panel&np.isfinite(xyz).all(1)
    trajectory=panel&available
    sparse_mask=active&np.isfinite(sparse).all(1)&available
    return dict(tag=tag,weight=weight,panel_n=int(panel.sum()),centre_n=int(direct.sum()),trajectory_n=int(trajectory.sum()),
                adjusted_centres=int((direct&found).sum()),centre_sse=float(((xyz[direct]-ref[direct])**2).sum()),
                trajectory_sse=float(((pred[trajectory]-ref[trajectory])**2).sum()),sparse_n=int(sparse_mask.sum()),
                sparse_sse=float(((pred[sparse_mask]-sparse[sparse_mask])**2).sum()),statuses=fitted.segment_status,
                mean_adjustment_px=float(np.linalg.norm((xyz-raw)[direct],axis=1).mean()) if direct.any() else None)


def pool(rows):
    pooled={}
    for weight in sorted({r["weight"] for r in rows}):
        subset=[r for r in rows if r["weight"]==weight]
        vals={k:sum(r[k] for r in subset) for k in ("panel_n","centre_n","trajectory_n","adjusted_centres","centre_sse",
                                                    "trajectory_sse","sparse_n","sparse_sse")}
        for name in ("centre","trajectory","sparse"):
            vals[name+"_rmse_px"]=(vals[name+"_sse"]/vals[name+"_n"])**.5 if vals[name+"_n"] else None
        pooled[str(weight)]=vals
    return pooled


def hashes():
    return {p:archive_hash(ROOT/p) for p in ("configs/depth2/broadcast-rgb.json","scripts/depth2_broadcast_rgb.py")}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("development","transfer"))
    cli.add_argument("--workers",type=int,default=3)
    cli.add_argument("--reextract",action="store_true")
    args=cli.parse_args()
    tags=SPEC[args.phase]
    weights=SPEC["weights"]
    if args.phase=="transfer":
        seal=read_json(DEST/"selection.json")
        assert seal["hashes"]==hashes()
        weights=sorted({0.,seal["weight"]})
    for tag in tags:
        if args.reextract or not (DEST/(tag+".npz")).exists():
            extract(tag,shifted=args.phase=="development")
    with ProcessPoolExecutor(max_workers=args.workers) as processes:
        rows=list(processes.map(fit,[(tag,w) for tag in tags for w in weights]))
    result=pool(rows)
    write_json(DEST/(args.phase+".json"),dict(cases=rows,pooled=result))
    if args.phase=="development":
        baseline=result["0.0"]
        eligible=[w for w in weights if result[str(w)]["trajectory_n"]>=baseline["trajectory_n"]
                  and result[str(w)]["trajectory_rmse_px"]<=1.02*baseline["trajectory_rmse_px"]]
        selected=min(eligible,key=lambda w:result[str(w)]["centre_rmse_px"])
        write_json(DEST/"selection.json",dict(weight=selected,hashes=hashes(),development=tags,transfer=SPEC["transfer"]))
    print(result)
