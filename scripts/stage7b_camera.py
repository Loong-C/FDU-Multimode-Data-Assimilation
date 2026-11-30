"""Freeze an image-only court calibrator on development and synthetic view/cut controls.

python -m scripts.stage7b_camera              # designated development clip only
python -m scripts.stage7b_camera --video path --output out.json  # image-only inference
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from badminton.camera import Camera, fit_camera, look_at_camera
from badminton.court import floor_lines
from badminton.reconstruct import ROOT, write_json
from badminton.video_court import calibrate_frame, calibrate_video


OUT = ROOT/"results/stage7b/camera"
DEV = ROOT/"data/raw/tracknetv3/Professional/match4/video/2_14_17.mp4"


def errors(camera, landmarks):
    metrics = {}
    for name, group in (("all", landmarks), ("floor", [p for p in landmarks if p["world_m"][2] == 0]),
                        ("off_plane", [p for p in landmarks if p["world_m"][2] != 0])):
        if group:
            predicted = camera.project([p["world_m"] for p in group])
            squared = np.sum((predicted-[p["pixel"] for p in group])**2,axis=1)
            metrics[name] = dict(points=len(group),rmse_px=float(np.sqrt(squared.mean())),
                                 maximum_px=float(np.sqrt(squared.max())))
    return metrics


def artificial(camera):
    w,h=camera.image_size
    frame=np.full((h,w,3),[24,30,38],np.uint8)
    turf=np.array([[8.5,4.4,0.],[8.5,-4.4,0.],[-8.5,-4.4,0.],[-8.5,4.4,0.]])
    cv2.fillConvexPoly(frame,np.rint(camera.project(turf)).astype(int),(95,146,80))
    for line in floor_lines().values():
        a,b=np.rint(camera.project(line)).astype(int)
        cv2.line(frame,a,b,(226,232,227),2,cv2.LINE_AA)
    return frame


def development():
    # Inference finishes before the independent reference file is opened.
    data=calibrate_video(DEV)
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/"development.json",data)
    assert data["status"]=="ok",data["reason"]
    expected=json.loads((ROOT/"results/stage65/broadcast_supplement/camera-checks.json").read_text(encoding="utf-8"))
    group=expected["2_14_17"]["audit"]["landmarks"]
    measured=errors(Camera.from_dict(data["camera"]),group)
    assert measured["floor"]["rmse_px"]<5 and measured["off_plane"]["rmse_px"]<8
    synthetic=[]
    for centre, target, focal in [((-24.,.65,8.7),(0,0,1.),1400.),((-30.,-.8,9.6),(0,0,1.1),1780.)]:
        truth=look_at_camera(centre,target,focal,(800,450))
        frame=artificial(truth)
        model,info=calibrate_frame(frame)
        elevated=np.array([[x,y,z] for x in [-5.,0.,5.] for y in [-2.,2.] for z in [1.5,3.]])
        delta=model.project(elevated)-truth.project(elevated)
        rmse=float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
        synthetic.append(dict(reference_focal=focal,focal_px=model.focal_px,airborne_rmse_px=rmse,
                              camera_centre_error_m=float(np.linalg.norm(model.center-truth.center))))
        assert rmse < 5., synthetic[-1]
    with TemporaryDirectory() as temp:
        path=Path(temp)/"cut.mp4"
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),25.,truth.image_size)
        assert writer.isOpened()
        for i in range(25):
            writer.write(frame if i<16 or i>=22 else np.full_like(frame,65))
        writer.release()
        cut=calibrate_video(path)
        assert cut["stable_mask"] == [True]*16+[False]*6+[True]*3,cut
        try:
            calibrate_frame(np.full_like(frame,65))
        except ValueError:
            pass
        else:
            raise AssertionError("unsupported blank view accepted")
    report=dict(development="2_14_17",development_landmark_scores=measured,
                stable_frames=sum(data["stable_mask"]),n_frames=data["n_frames"],
                synthetic_poses=synthetic,synthetic_cut_mask=cut["stable_mask"],blank_view_rejected=True)
    write_json(OUT/"development-check.json",report)
    print(json.dumps(report))


def _median(path):
    cap=cv2.VideoCapture(str(path))
    images=[]
    try:
        for i in np.linspace(0,int(cap.get(cv2.CAP_PROP_FRAME_COUNT))-1,9).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
            ok,image=cap.read()
            if not ok:
                raise ValueError(f"Missing registration frame {i}")
            images.append(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    return np.median(np.stack(images),axis=0).astype(np.uint8)


def _bangkok_reference(original, target):
    # Independent manual floor and net measurements on the same fixed tournament
    # camera; register each by image patches before reusing them on another clip.
    controls=json.loads((ROOT/"configs/stage7/real_bangkok_camera.json").read_text(encoding="utf-8"))
    registered=[]
    for split in ("train","holdout"):
        for point,pixel in controls[split]:
            x,y=np.rint(pixel).astype(int)
            img=original[y-12:y+13,x-12:x+13]
            search=target[y-30:y+31,x-30:x+31]
            response=cv2.matchTemplate(search,img,cv2.TM_CCOEFF_NORMED)
            _,q,_,(u,v)=cv2.minMaxLoc(response)
            if q>=.8 and 0<u<36 and 0<v<36:
                registered.append(dict(world_m=point,pixel=[x+u-18,y+v-18],split=split,correlation=q))
    train=[p for p in registered if p["split"]=="train"]
    cam=fit_camera([p["world_m"] for p in train],[p["pixel"] for p in train],original.shape[::-1])
    return cam,registered


def test_phase(phase):
    paths=json.loads((ROOT/"configs/stage7/video.json").read_text(encoding="utf-8"))["test"]
    if phase=="predict-test":
        OUT.mkdir(parents=True,exist_ok=True)
        for key,movie in paths.items():
            write_json(OUT/(key+".json"),calibrate_video(ROOT/movie))
        return
    # Load fixed image-only predictions before opening reference-control files.
    automatic={key:json.loads((OUT/(key+".json")).read_text(encoding="utf-8")) for key in paths}
    ref_frame=_median(ROOT/paths["bangkok_1_02_00"])
    rows={}
    for key,path in paths.items():
        pred=automatic[key]
        row=dict(status=pred["status"],n_frames=pred["n_frames"],stable=sum(pred["stable_mask"]),reason=pred["reason"])
        rows[key]=row
        if pred["status"]!="ok":
            continue
        auto=Camera.from_dict(pred["camera"])
        if key.startswith("fuzhou"):
            data=json.loads((ROOT/f"results/stage7a/real/{key}.json").read_text(encoding="utf-8"))
            other=Camera.from_dict(data["camera"])
            marks=data["camera_audit"]["landmarks"]
        else:
            other,marks=_bangkok_reference(ref_frame,_median(ROOT/path))
        row["manual_control_errors"]=errors(auto,marks)
        row["height_grid_comparison_px"]={}
        for z in (0.,1.55):
            xyz=np.array([[x,y,z] for x in (-5.,-2.,0.,2.,5.) for y in (-2.,0.,2.)])
            delta=auto.project(xyz)-other.project(xyz)
            row["height_grid_comparison_px"][str(z)]=float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
    write_json(OUT/"test-scores.json",rows)
    print(json.dumps(rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--phase",choices=["development","predict-test","score-test"],default="development")
    args=parser.parse_args()
    if args.video:
        if args.output is None:
            parser.error("--video needs --output")
        result=calibrate_video(args.video)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        write_json(args.output,result)
    elif args.phase=="development":
        development()
    else:
        test_phase(args.phase)
