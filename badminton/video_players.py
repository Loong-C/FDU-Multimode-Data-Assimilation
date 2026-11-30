"""Track player feet in calibrated or uncalibrated singles footage using COCO SSDLite.

Run python -m badminton.video_players --prepare once to verify/download the public weights.
The image detector is run on original RGB frames. Short gaps between confident sampled
boxes are interpolated as player proxies, never as shuttle detections.
"""
import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .court import DOUBLES_HALF_WIDTH, HALF_LENGTH


ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/"data/raw/stage7-person/ssdlite320.pth"
URL="https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"


def prepare_weights():
    import torch
    if not WEIGHTS.is_file():
        WEIGHTS.parent.mkdir(parents=True,exist_ok=True)
        torch.hub.download_url_to_file(URL,str(WEIGHTS),hash_prefix="a79551df",progress=False)
    if sha256(WEIGHTS.read_bytes()).hexdigest() != "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2":
        raise ValueError("Unexpected SSDLite320 COCO model checksum")
    return WEIGHTS


@lru_cache(maxsize=1)
def _detector():
    import torch
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large
    if not WEIGHTS.is_file():
        raise FileNotFoundError("Prepare public COCO weights with python -m badminton.video_players --prepare")
    model=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=91)
    model.load_state_dict(torch.load(prepare_weights(),map_location="cpu",weights_only=True))
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type=="cpu":
        torch.set_num_threads(min(4,torch.get_num_threads()))
    return model.eval().to(device),device


def _floor(camera,xy):
    c,ray=camera.rays(xy)
    if abs(ray[2])<1e-8:
        return None
    distance=-c[2]/ray[2]
    return (c+distance*ray)[:2] if distance>0 else None


def _candidate(camera,foot,box_size,w,h):
    x,y=foot
    if camera is None:
        if not (.15*w < x < .85*w and .32*h < y < .99*h):
            return None
        side=int(y>.61*h)
        if not (.045*h < box_size[1] < .5*h):
            return None
        return side
    floor=_floor(camera,foot)
    if floor is None or abs(floor[0])>HALF_LENGTH+2.6 or abs(floor[1])>DOUBLES_HALF_WIDTH+1.6:
        return None
    try:
        top=camera.project([*floor,1.75])
    except ValueError:
        return None
    expected=max(5.,abs(foot[1]-top[1]))
    if not .38*expected < box_size[1] < 1.72*expected:
        return None
    return int(floor[0]<0)


def track_players(video,camera=None,main_view=None):
    """Return (feet_pixels[N,far/near,2], confidence[N,far/near]) on the unscaled source grid.

    Confidence is detector/association strength, not a calibrated error probability.
    Non-main views and long detection gaps return missing coordinates.
    """
    import torch
    net,device=_detector()
    cap=cv2.VideoCapture(str(video))
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w,h=[int(cap.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
    fps=cap.get(cv2.CAP_PROP_FPS)
    if n<=0 or fps<=0:
        cap.release()
        raise ValueError("Cannot decode video timing")
    view=np.ones(n,dtype=bool) if main_view is None else np.asarray(main_view,dtype=bool)
    if view.shape!=(n,):
        cap.release()
        raise ValueError("Expected one main-view decision per frame")
    feet=np.full((n,2,2),np.nan)
    conf=np.zeros((n,2))
    stride=max(1,int(round(fps*.10)))
    # Central broadcast area contains both singles players and retains padded bounds beyond sidelines.
    x0,x1=int(.13*w),int(.87*w); y0,y1=int(.1*h),min(h,int(.99*h))
    pending=[]; indices=[]

    def run_batch():
        with torch.inference_mode():
            result=net(pending)
        for (t,crop_x,crop_y,far_only),out in zip(indices,result):
            boxes=out["boxes"].detach().cpu().numpy()
            probs=out["scores"].detach().cpu().numpy()
            people=out["labels"].detach().cpu().numpy()==1
            for box,p in zip(boxes[people & (probs>=.24)],probs[people & (probs>=.24)]):
                left,top,right,bottom=box
                uv=np.array([crop_x+.5*(left+right),crop_y+bottom],dtype=float)
                side=_candidate(camera,uv,(right-left,bottom-top),w,h)
                if side is None or (far_only and side!=0):
                    continue
                score=float(p)
                prev=np.flatnonzero(conf[max(0,t-3*stride):t,side]>0)
                if len(prev):
                    old=max(0,t-3*stride)+prev[-1]
                    scale=w*(.035+.23*(t-old)/fps)
                    score*=.55+.45*np.exp(-.5*np.sum((uv-feet[old,side])**2)/scale**2)
                if score>conf[t,side]:
                    feet[t,side]=uv
                    conf[t,side]=score
        pending.clear();indices.clear()

    try:
        for t in range(n):
            ok,bgr=cap.read()
            if not ok:
                raise ValueError(f"Missing frame {t}")
            if view[t] and (t%stride==0 or t==n-1):
                for xa,ya,xb,yb,far_only in ((x0,y0,x1,y1,False),
                        (int(.23*w),int(.15*h),int(.77*w),int(.69*h),True)):
                    rgb=cv2.cvtColor(bgr[ya:yb,xa:xb],cv2.COLOR_BGR2RGB)
                    pending.append(torch.from_numpy(rgb).permute(2,0,1).to(device,dtype=torch.float32)/255.)
                    indices.append((t,xa,ya,far_only))
            if len(pending)>=6:
                run_batch()
        if pending:
            run_batch()
    finally:
        cap.release()
    for side in range(2):
        seen=np.flatnonzero(conf[:,side]>0)
        for a,b in zip(seen[:-1],seen[1:]):
            if b-a > max(2,round(.28*fps)) or not view[a:b+1].all() or b-a<2:
                continue
            f=np.arange(1,b-a)/(b-a)
            feet[a+1:b,side]=feet[a,side]+f[:,None]*(feet[b,side]-feet[a,side])
            conf[a+1:b,side]=.86*min(conf[a,side],conf[b,side])
    return feet,conf


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true",required=True)
    parser.parse_args()
    print(prepare_weights())
