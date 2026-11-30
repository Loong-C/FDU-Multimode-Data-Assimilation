"""Automatic calibration of a fixed end-on broadcast camera from an unlabelled MP4.

calibrate_video returns camera (Camera.to_dict() or None), status, reason, fps,
n_frames, stable_mask, source and diagnostics. The near baseline is negative x,
image left is positive y. The planar metric calibration assumes square pixels,
negligible lens distortion, zero skew and a principal point at the sensor centre.
The orthogonality AND equal length of the two metric floor axes determine focal
length. A homography alone cannot project airborne positions.
"""
from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .camera import Camera
from .court import DOUBLES_HALF_WIDTH, DOUBLES_LONG_SERVICE_X, HALF_LENGTH, SHORT_SERVICE_X, SINGLES_HALF_WIDTH


TRANSVERSE = np.array([HALF_LENGTH, DOUBLES_LONG_SERVICE_X, SHORT_SERVICE_X,
                       -SHORT_SERVICE_X, -DOUBLES_LONG_SERVICE_X, -HALF_LENGTH])
LONGITUDINAL = np.array([DOUBLES_HALF_WIDTH, SINGLES_HALF_WIDTH, -SINGLES_HALF_WIDTH, -DOUBLES_HALF_WIDTH])
OUTLINE = np.float32([[HALF_LENGTH, DOUBLES_HALF_WIDTH], [HALF_LENGTH, -DOUBLES_HALF_WIDTH],
                      [-HALF_LENGTH, -DOUBLES_HALF_WIDTH], [-HALF_LENGTH, DOUBLES_HALF_WIDTH]])
LINES = np.array([[[x,DOUBLES_HALF_WIDTH],[x,-DOUBLES_HALF_WIDTH]] for x in TRANSVERSE] +
                 [[[HALF_LENGTH,y],[-HALF_LENGTH,y]] for y in LONGITUDINAL] +
                 [[[HALF_LENGTH,0.],[SHORT_SERVICE_X,0.]], [[-SHORT_SERVICE_X,0.],[-HALF_LENGTH,0.]]])


def _map(h, points):
    return cv2.perspectiveTransform(np.asarray(points,np.float64).reshape(-1,1,2), h).reshape(*points.shape)


def _ridge_image(bgr):
    h,w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)
    hue,sat,value = cv2.split(hsv)
    core = np.s_[int(.48*h):int(.84*h),int(.32*w):int(.68*w)]
    good = (sat[core]>24)&(value[core]>45)
    if good.mean()<.15:
        raise ValueError("no dominant coloured playing surface")
    hist = np.bincount(hue[core][good],minlength=180)
    mode = np.argmax(sum(np.roll(hist,i) for i in range(-6,7)))
    diff = np.abs(hue.astype(float)-mode)
    surface = ((np.minimum(diff,180-diff)<19)&(sat>14)&(value>35)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))
    surface = cv2.morphologyEx(surface,cv2.MORPH_CLOSE,k)
    contours,_ = cv2.findContours(surface,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("playing surface has no connected support")
    hull = cv2.convexHull(max(contours,key=cv2.contourArea))
    if cv2.contourArea(hull)<.13*w*h:
        raise ValueError("playing surface is too small")
    region = np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(region,hull,1)
    gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    ridge = cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,k)
    white = (ridge>15)&(value>80)&(region>0)
    return gray, ridge, white.astype(np.uint8)


@dataclass
class _Line:
    slope: float
    offset: float
    span: float


def _families(mask):
    h,w=mask.shape
    segments = cv2.HoughLinesP(mask,1,np.pi/720,threshold=28,minLineLength=round(.075*w),maxLineGap=9)
    if segments is None:
        raise ValueError("no candidate paint stripes")
    def group(horizontal):
        candidates = []
        for x1,y1,x2,y2 in segments.reshape(-1,4).astype(float):
            a,b = (np.array([x1,x2]), np.array([y1,y2])) if horizontal else (np.array([y1,y2]), np.array([x1,x2]))
            span = abs(a[1]-a[0])
            if span<30:
                continue
            slope = (b[1]-b[0])/(a[1]-a[0])
            if abs(slope)>(.15 if horizontal else .95):
                continue
            intercept = b[0]-slope*a[0]
            candidates.append((span,slope,intercept,a,b))
        groups = []
        ref = .5*w if horizontal else .70*h
        for span,m,b,x,y in sorted(candidates,key=lambda row:-row[0]):
            for mm,bb,xs,ys in groups:
                if abs(m-mm)<.055 and abs((m-mm)*ref+b-bb)<4.:
                    xs.extend(x)
                    ys.extend(y)
                    break
            else:
                groups.append((m,b,list(x),list(y)))
        found = []
        for m,b,x,y in groups:
            m,b = np.polyfit(x,y,1)
            found.append(_Line(m,b,np.ptp(x)))
        return sorted(found,key=lambda l:-l.span)
    across,along = group(True),group(False)
    horizontal = [l for l in across if .14*h<l.slope*.5*w+l.offset<.99*h and l.span>.18*w][:16]
    left = [l for l in along if -.95<l.slope<-.035 and .02*w<l.slope*.70*h+l.offset<.48*w][:8]
    right = [l for l in along if .035<l.slope<.95 and .52*w<l.slope*.70*h+l.offset<.98*w][:8]
    return horizontal,left,right


def _intersection(across, along):
    x = (along.slope*across.offset + along.offset)/(1.-along.slope*across.slope)
    return [x, across.slope*x+across.offset]


def _hypothesis(mask):
    h,w=mask.shape
    across,left,right=_families(mask)
    distance=cv2.distanceTransform(1-mask,cv2.DIST_L2,3)
    tt=np.linspace(.035,.965,25)[None,:,None]
    template=(1-tt)*LINES[:,:1,:]+tt*LINES[:,1:,:]
    best, best_h = 0., None
    for far,near in product(across, repeat=2):
        height=(near.slope-far.slope)*.5*w+near.offset-far.offset
        if not .22*h<height<.85*h or abs(near.slope-far.slope)>.09:
            continue
        for l,r in product(left,right):
            quad = np.float32([_intersection(far,l), _intersection(far,r),
                               _intersection(near,r), _intersection(near,l)])
            top=quad[1,0]-quad[0,0]
            bottom=quad[2,0]-quad[3,0]
            if not (.25*w<bottom<.98*w and .35<top/bottom<.93):
                continue
            if np.any(quad < 1) or np.any(quad >= [w-1,h-1]):
                continue
            candidate=cv2.getPerspectiveTransform(OUTLINE,quad)
            points=np.rint(_map(candidate,template)).astype(int)
            u,v=points[:,:,0],points[:,:,1]
            error=distance[v,u]
            coverage=np.exp(-.5*(error/1.8)**2).mean(axis=1)
            score=.8*coverage.mean()+.2*np.quantile(coverage,.15)
            if score>best:
                best,best_h=score,candidate
    if best_h is None or best<.68:
        raise ValueError(f"standard court paint correspondence unsupported (score {best:.3f})")
    return best_h,best


def _refine(homography,ridge):
    """Refit the visible stripes to subpixel normal profiles, then intersect them."""
    h,w=ridge.shape
    def remeasure(line):
        uv=_map(homography,line)
        delta=uv[1]-uv[0]
        normal=np.array([-delta[1],delta[0]])/np.linalg.norm(delta)
        along=np.linspace(.025,.975,70)[:,None]
        middle=(1-along)*uv[0]+along*uv[1]
        offsets=np.arange(-6.,6.25,.5)
        q=middle[:,None,:]+offsets[None,:,None]*normal
        profile=cv2.remap(ridge,q[:,:,0].astype(np.float32),q[:,:,1].astype(np.float32),cv2.INTER_LINEAR)
        maxima=profile.max(axis=1)
        peak=offsets[profile.argmax(axis=1)]
        valid=(maxima>=16)&(abs(peak)<5.8)
        if valid.sum()<24:
            return None
        weight=np.maximum(profile.astype(float)-.4*maxima[:,None],0.)
        weight*=np.abs(offsets-peak[:,None])<=3.5
        centres=(weight[valid]@offsets)/weight[valid].sum(axis=1)
        measured=middle[valid]+centres[:,None]*normal
        vx,vy,x,y=cv2.fitLine(measured.astype(np.float32),cv2.DIST_HUBER,0,.01,.01).ravel()
        return np.array([-vy,vx,vy*x-vx*y])
    xyz,uv=[],[]
    for iteration in range(2):
        lines=[remeasure(line) for line in LINES[:10]]
        xyz,uv=[],[]
        for i,x in enumerate(TRANSVERSE):
            for j,y in enumerate(LONGITUDINAL):
                if lines[i] is None or lines[6+j] is None:
                    continue
                point=np.cross(lines[i],lines[6+j])
                xyz.append([x,y,0.])
                uv.append(point[:2]/point[2])
        if len(xyz)<15:
            raise ValueError("too few measured independent paint intersections")
        xyz,uv=np.asarray(xyz),np.asarray(uv)
        homography,_=cv2.findHomography(xyz[:,:2],uv)
    return homography,xyz,uv


def _metric_camera(homography,xyz,uv,size):
    """Solve for focal length from orthogonal equal-unit metric axes then refine pose."""
    principal=(np.array(size)-1.)/2
    affine=homography[:2,:2]-principal[:,None]*homography[2,:2]
    a,b=affine.T
    c,d=homography[2,:2]
    lhs=np.array([c*d,c*c-d*d])
    rhs=np.array([-a@b,b@b-a@a])
    if lhs@lhs<1e-18:
        raise ValueError("perspective too weak to identify focal length")
    f2=(lhs@rhs)/(lhs@lhs)
    w=size[0]
    if not (.55*w)**2<f2<(7*w)**2:
        raise ValueError("centred square-pixel model does not yield a supported focal length")
    f=np.sqrt(f2)
    K=np.diag([f,f,1.])
    K[:2,2]=principal
    ok,rv,tv=cv2.solvePnP(np.ascontiguousarray(xyz),np.ascontiguousarray(uv),K,None,
                          flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("planar metric pose initialization failed")
    def camera(v):
        return Camera(size,np.exp(v[6]),Rotation.from_rotvec(v[:3]).as_matrix(),v[3:6])
    def residual(v):
        return (camera(v).project(xyz)-uv).ravel()
    p=np.r_[rv.ravel(),tv.ravel(),np.log(f)]
    opt=least_squares(residual,p,loss="soft_l1",f_scale=1.,x_scale="jac",
                      bounds=(np.r_[np.full(6,-np.inf),np.log(.55*w)],np.r_[np.full(6,np.inf),np.log(7*w)]))
    cam=camera(opt.x)
    rmse=float(np.sqrt(np.sum(residual(opt.x)**2)/len(xyz)))
    if not opt.success or not (cam.center[0]<-6.7 and cam.center[2]>1.) or rmse>3*w/800:
        raise ValueError("floor-pose reprojection or camera orientation failed")
    return cam,rmse


def calibrate_frame(bgr):
    """Fit a 3D camera from one image or a temporal median in native resolution."""
    h,w=bgr.shape[:2]
    rw=800
    rh=round(h*rw/w)
    image=cv2.resize(bgr,(rw,rh),interpolation=cv2.INTER_AREA)
    gray,ridge,mask=_ridge_image(image)
    H,score=_hypothesis(mask)
    H,xyz,uv=_refine(H,ridge)
    # Map pixel centres from the resized image into the native sensor frame.
    uv=(uv+.5)*[w/rw,h/rh]-.5
    H,_=cv2.findHomography(xyz[:,:2],uv)
    cam,rmse=_metric_camera(H,xyz,uv,(w,h))
    return cam,dict(floor_points=len(uv),floor_fit_rmse_px=rmse,paint_support=float(score),
                    intrinsics="centred principal point, square pixels, zero skew and k1",
                    world_landmarks_m=xyz.tolist(),detected_landmarks_px=uv.tolist())


def _stability(cap,reference,cam,count):
    from scripts.inspect_stage3_view import camera_change
    gray=cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)
    grid=np.array([[x,y,0.] for x in TRANSVERSE for y in LONGITUDINAL])
    anchors=np.rint(cam.project(grid)).astype(int)
    w,h=cam.image_size
    safe=np.all((anchors>28)&(anchors<np.array([w-28,h-28])),axis=1)
    anchors=anchors[safe]
    cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    stable=[]
    for i in range(count):
        ok,frame=cap.read()
        if not ok:
            raise ValueError(f"cannot decode frame {i}")
        movement=camera_change(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),gray,anchors)
        stable.append(bool(movement.get("matched",0)>=min(7,len(anchors)) and "scale" in movement
                           and movement["median_displacement_px"]<=.004*w
                           and movement["centre_translation_px"]<=.006*w and abs(movement["scale"]-1)<=.012))
    return stable


def calibrate_video(path):
    """Only the video and standard court geometry are read; every frame receives a stability flag."""
    cap=cv2.VideoCapture(str(path))
    count=max(0,int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps=cap.get(cv2.CAP_PROP_FPS)
    out=dict(status="rejected",reason=None,camera=None,stable_mask=[False]*count,n_frames=count,
             fps=fps,source="automatic paint-line metric calibration from MP4",diagnostics={})
    try:
        if not cap.isOpened() or not count or not np.isfinite(fps) or fps<=0:
            raise ValueError("video has no decodable frame clock")
        samples = np.unique(np.linspace(0,count-1,min(11,count)).astype(int))
        images=[]
        for i in samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
            ok,image=cap.read()
            if not ok:
                raise ValueError(f"cannot decode calibration sample {i}")
            images.append(image)
        median=np.median(np.stack(images),axis=0).astype(np.uint8)
        cam,diag=calibrate_frame(median)
        stable=_stability(cap,median,cam,count)
        diag.update(sampled_frames=samples.tolist(),stable_frames=sum(stable))
        out["diagnostics"]=diag
        if sum(stable)<max(1,.25*count):
            raise ValueError("fewer than a quarter of frames match the calibrated view")
        out.update(status="ok",camera=cam.to_dict(),stable_mask=stable)
    except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
        out["reason"]=str(exc)
    finally:
        cap.release()
    return out
