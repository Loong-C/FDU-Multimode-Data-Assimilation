"""Achromatic fixed broadcast camera, with independent temporal fit consistency."""
import cv2
import numpy as np

from .court import net_height
from .video_court import _hypothesis, _metric_camera, _refine, _stability


def gray_camera(image):
    h,w=image.shape[:2]
    size=(800,round(h*800/w))
    gray=cv2.cvtColor(cv2.resize(image,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))
    ridge=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,kernel)
    mask=((ridge>18)&(gray>90)).astype(np.uint8)
    H,score=_hypothesis(mask)
    # Metric predictions can disambiguate close parallel stripes after the free homography fit.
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
        raise ValueError("insufficient multi-stripe metric fit")
    return cam,dict(paint_template_score=float(score),floor_rmse_px=float(rmse))


def neutral_court(video):
    cap=cv2.VideoCapture(str(video))
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ids=np.unique(np.linspace(0,n-1,min(n,11)).astype(int))
    try:
        frames=[]
        for i in ids:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
            ok,img=cap.read()
            if not ok:
                raise ValueError("could not decode calibration sample")
            frames.append(img)
        models=[]
        for sample in (frames[::2],frames[1::2],frames):
            median=np.median(np.stack(sample),axis=0).astype(np.uint8)
            cam,diag=gray_camera(median)
            models.append(cam)
        lattice=np.array([[x,y,z] for x in (-5,0,5) for y in (-2,0,2) for z in (0,1.55,3)])
        temporal_rms=float(np.sqrt(np.mean(np.sum((models[0].project(lattice)-models[1].project(lattice))**2,axis=1))))
        if temporal_rms>cam.image_size[0]/800*3:
            raise ValueError("independent temporal camera fits disagree")
        # Off-plane check only: the tape pixels were not used in the metric line correspondences.
        gray=cv2.cvtColor(median,cv2.COLOR_BGR2GRAY)
        raw=cv2.Canny(gray,50,130)
        distance=cv2.distanceTransform((raw==0).astype("uint8"),cv2.DIST_L2,3)
        y=np.linspace(-2.85,2.85,50)
        uv=cam.project(np.array([[0,yy,net_height(yy)] for yy in y]))
        xy=np.rint(uv).astype(int)
        if np.any(xy<0) or np.any(xy>=np.array(cam.image_size)):
            raise ValueError("net is outside the image")
        tape=float(np.median(distance[xy[:,1],xy[:,0]]))
        if tape>cam.image_size[0]/800*5:
            raise ValueError("weak off-plane net-edge support")
        stable=_stability(cap,median,cam,n)
        if sum(stable)<max(1,n*.25):
            raise ValueError("unstable camera view")
        return dict(camera=cam.to_dict(),stable_mask=stable,status="ok",
                    diagnostics=dict(**diag,temporal_grid_rms_px=temporal_rms,tape_edge_median_px=tape,
                                     source_frames=ids.tolist(),stable_frames=sum(stable)))
    finally:
        cap.release()
