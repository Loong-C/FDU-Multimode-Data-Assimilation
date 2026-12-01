"""Detect metric floor-line hypotheses without symmetric long-side slope assumptions."""
from itertools import combinations

import cv2
import numpy as np

from .court import net_height
from .video_court import LINES,OUTLINE,_map,_metric_camera,_refine,_stability


def line_families(mask):
    h,w=mask.shape
    found=cv2.HoughLinesP(mask,1,np.pi/720,threshold=26,minLineLength=round(.075*w),maxLineGap=12)
    if found is None:
        raise ValueError("no paint segments")
    result=[]
    for horizontal in (True,False):
        candidates=[]
        for a,b in found.reshape(-1,2,2).astype(float):
            a,b=(a,b) if horizontal else (a[::-1],b[::-1])
            dx=b[0]-a[0]
            if abs(dx)<30:
                continue
            m=(b[1]-a[1])/dx
            if abs(m)>(.32 if horizontal else 1.55):
                continue
            q=a[1]-m*a[0]
            candidates.append((abs(dx),m,q))
        ref=.5*w if horizontal else .70*h
        groups=[]
        for span,m,q in sorted(candidates,reverse=True):
            if span<(.13*w if horizontal else .15*h):
                continue
            at=m*ref+q
            if any(abs(m-other[1])<.035 and abs(at-other[3])<3.5 for other in groups):
                continue
            groups.append((span,m,q,at))
        result.append(groups[:20])
    return result


def hypothesis(mask):
    h,w=mask.shape
    cross,long=line_families(mask)
    distance=cv2.distanceTransform(1-mask,cv2.DIST_L2,3)
    f=np.linspace(.04,.96,17)[None,:,None]
    sample=(1-f)*LINES[:,:1]+f*LINES[:,1:]
    def meet(a,b):
        _,ma,qa,_=a
        _,mb,qb,_=b
        x=(mb*qa+qb)/(1-ma*mb)
        return [x,ma*x+qa]
    best,H=0.,None
    for line1,line2 in combinations(cross,2):
        far,near=sorted((line1,line2),key=lambda p:p[3])
        if not .22*h<near[3]-far[3]<1.15*h or abs(near[1]-far[1])>.24:
            continue
        for l1,l2 in combinations(long,2):
            left,right=sorted((l1,l2),key=lambda p:p[3])
            quad=np.float32([meet(far,left),meet(far,right),meet(near,right),meet(near,left)])
            top=quad[1,0]-quad[0,0];bottom=quad[2,0]-quad[3,0]
            if not .25*w<bottom<1.30*w or not .33<top/bottom<.97:
                continue
            if np.any(quad<[-.17*w,-.08*h]) or np.any(quad>[1.17*w,1.16*h]):
                continue
            candidate=cv2.getPerspectiveTransform(OUTLINE,quad)
            pix=np.rint(_map(candidate,sample)).astype(int)
            u,v=pix[:,:,0],pix[:,:,1]
            inside=(u>=0)&(u<w)&(v>=0)&(v<h)
            if inside.mean()<.78 or np.min(inside.sum(axis=1))<5:
                continue
            strength=np.zeros_like(u,dtype=float)
            strength[inside]=np.exp(-.5*(distance[v[inside],u[inside]]/1.8)**2)
            support=strength.sum(axis=1)/inside.sum(axis=1)
            score=.8*support.mean()+.2*np.quantile(support,.15)
            if score>best:
                H,best=candidate,score
    if H is None or best<.70:
        raise ValueError(f"oblique metric field template rejected ({best:.3f})")
    return H,best


def fit_view(image):
    h,w=image.shape[:2]
    size=(800,round(h*800/w))
    raw=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    ridge=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    mask=((ridge>18)&(gray>90)).astype(np.uint8)
    H,score=hypothesis(mask)
    best=None
    for _ in range(4):
        H,xyz,uv=_refine(H,ridge)
        native=(uv+.5)*[w/size[0],h/size[1]]-.5
        H,_=cv2.findHomography(xyz[:,:2],native)
        cam,rmse=_metric_camera(H,xyz,native,(w,h))
        if best is None or rmse<best[1]:
            best=cam,rmse
        H,_=cv2.findHomography(xyz[:,:2],(cam.project(xyz)+.5)*[size[0]/w,size[1]/h]-.5)
    cam,rmse=best
    if rmse>w/800*1.8:
        raise ValueError("oblique floor reprojection rejected")
    return cam,dict(paint_score=float(score),floor_fit_rmse_px=float(rmse))


def calibrate(movie):
    cap=cv2.VideoCapture(str(movie))
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    samples=np.unique(np.linspace(0,n-1,min(11,n)).astype(int))
    try:
        images=[]
        for i in samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
            ok,img=cap.read()
            if not ok:
                raise ValueError("unreadable video frame")
            images.append(img)
        models=[]
        for frames in (images[::2],images[1::2],images):
            median=np.median(np.stack(frames),axis=0).astype(np.uint8)
            cam,audit=fit_view(median)
            models.append(cam)
        lattice=np.array([[x,y,z] for x in (-5,0,5) for y in (-2,0,2) for z in (0,1.55,3)])
        temporal=np.sqrt(np.mean(np.sum((models[0].project(lattice)-models[1].project(lattice))**2,axis=1)))
        raw=cv2.Canny(cv2.cvtColor(median,cv2.COLOR_BGR2GRAY),50,130)
        distance=cv2.distanceTransform((raw==0).astype(np.uint8),cv2.DIST_L2,3)
        pix=np.rint(cam.project([[0,y,net_height(y)] for y in np.linspace(-2.85,2.85,50)])).astype(int)
        if not np.all((pix>=0)&(pix<cam.image_size)):
            raise ValueError("projected net tape partly outside the image")
        tape=float(np.median(distance[pix[:,1],pix[:,0]]))
        scale=cam.image_size[0]/800
        if temporal>3*scale or tape>5*scale:
            raise ValueError("temporal split or off-plane tape check rejected")
        stable=_stability(cap,median,cam,n)
        if sum(stable)<.25*n:
            raise ValueError("stability test rejected oblique court")
        audit.update(temporal_grid_rms_px=float(temporal),net_edge_median_px=tape,stable_frames=sum(stable),frames=n)
        return dict(camera=cam.to_dict(),stable_mask=stable,status="ok",diagnostics=audit)
    finally:
        cap.release()
