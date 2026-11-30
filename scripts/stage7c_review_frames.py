"""Render local raw-only annotation sheets at the frozen sparse BFMD frame IDs."""
import json
from pathlib import Path

import cv2
import numpy as np

from badminton.reconstruct import ROOT


def candidates(image,bg):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    delta=np.maximum(gray.astype(float)-bg,0)
    ridge=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    mask=((delta>13)&(gray>87)&(ridge>13)).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    density=cv2.boxFilter((delta>15).astype(float),-1,(33,33))
    points=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if not 2<=area<=135 or max(w,h)>30 or min(w,h)>13:
            continue
        yy,xx=np.nonzero(labels[y:y+h,x:x+w]==i)
        xx+=x
        yy+=y
        weights=delta[yy,xx]
        u,v=np.rint(np.average(np.stack([xx,yy]),axis=1,weights=weights)).astype(int)
        score=np.sqrt(min(area,18))*np.sqrt(weights.mean()*ridge[yy,xx].mean())/(1+7*density[v,u])
        points.append((score,int(u),int(v)))
    found=[]
    for score,u,v in sorted(points,reverse=True):
        if all(np.hypot(u-a,v-b)>18 for a,b in found):
            found.append((u,v))
            if len(found)>=18:
                break
    return found


def picture(frames,points,tag,frame,output):
    image=frames[2].copy()
    gray=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames]
    motion=cv2.merge([gray[4],gray[2],gray[0]])
    def mark(view):
        view=view.copy()
        for n,(u,v) in enumerate(points,1):
            cv2.circle(view,(u,v),9,(0,200,250),1,cv2.LINE_AA)
            cv2.putText(view,str(n),(u+10,v-5),cv2.FONT_HERSHEY_SIMPLEX,.56,(0,210,250),2,cv2.LINE_AA)
        return view
    top=np.hstack([cv2.resize(mark(image),(840,472)),cv2.resize(motion,(840,472))])
    bottom=np.full((3*82,1680,3),26,np.uint8)
    for i,(u,v) in enumerate(points):
        col,row=i%6,i//6
        for j,im in enumerate(frames):
            crop=cv2.getRectSubPix(im,(51,51),(float(u),float(v)))
            left=col*280+j*51
            bottom[row*82+22:row*82+73,left:left+51]=crop
        cv2.putText(bottom,f"{i+1} ({u},{v})",(col*280+2,row*82+16),cv2.FONT_HERSHEY_SIMPLEX,.49,
                    (245,245,245),1,cv2.LINE_AA)
    cv2.putText(top,f"{tag}  f{frame}   t-2 / t-1 / t / t+1 / t+2",(12,25),cv2.FONT_HERSHEY_SIMPLEX,.6,
                (0,230,250),2,cv2.LINE_AA)
    cv2.imwrite(str(output),np.vstack([top,bottom]),[cv2.IMWRITE_JPEG_QUALITY,94])


def main():
    schedule=json.loads((ROOT/"configs/stage7/bfmd-manual-centres.json").read_text(encoding="utf-8"))["frames"]
    out=ROOT/"data/work/stage7c-manual-review"
    out.mkdir(exist_ok=True,parents=True)
    for tag,frames in schedule.items():
        cap=cv2.VideoCapture(str(ROOT/f"data/raw/bfmd/demo_{tag}.mp4"))
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        def get(i):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(np.clip(i,0,count-1)))
            ok,frame=cap.read()
            if not ok:
                raise ValueError(i)
            return frame
        try:
            bg=np.median([cv2.cvtColor(get(i),cv2.COLOR_BGR2GRAY) for i in np.linspace(0,count-1,25)],axis=0)
            for i in frames:
                seq=[get(i+j) for j in range(-2,3)]
                points=candidates(seq[2],bg)
                picture(seq,points,tag,i,out/f"{tag}-{i:03d}.jpg")
        finally:
            cap.release()


if __name__=="__main__":
    main()
