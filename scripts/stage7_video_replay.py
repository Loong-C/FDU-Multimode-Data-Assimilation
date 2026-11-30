"""Render the original video alongside the automatic 3D estimate, retaining original audio."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import imageio_ffmpeg
import numpy as np

from badminton.court import court_wireframe


def panel_xy(points):
    xyz = np.atleast_2d(points)
    return np.rint(np.column_stack((224 + 21*xyz[:,0] - 21*xyz[:,1],
                                    278 + 7*xyz[:,0] + 9*xyz[:,1] - 25*xyz[:,2]))).astype(np.int32)


def caption(panel, words, at, size=.5, color=(229,236,236)):
    cv2.putText(panel, words, at, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def replay(movie, fit_file, out, tag):
    fit = json.loads(Path(fit_file).read_text(encoding="utf8"))
    fitted = np.asarray(fit["position_m"],float)
    valid = np.isfinite(fitted).all(axis=1)
    statuses = fit["frame_status"]
    times = np.asarray(fit["times_s"])
    assert len(times)==len(statuses)==len(fitted)
    layer = np.full((432,448,3),(33,37,37),np.uint8)
    for name,line in court_wireframe().items():
        ink = (155,170,170) if name.startswith(("net","post")) else (100,125,110)
        cv2.polylines(layer,[panel_xy(line)],False,ink,1,cv2.LINE_AA)
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(movie))
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot decode {movie}")
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert n==len(times) and np.allclose(times,np.arange(n)/fps,atol=.001)
        left_width=2*round(width/height*432/2)
        with TemporaryDirectory(dir=out.parent) as work:
            target=Path(work)/"sync.mp4"
            command=[imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error",
                     "-f","rawvideo","-pix_fmt","bgr24","-s",f"{left_width+448}x432","-r",str(fps),"-i","-",
                     "-i",str(movie),"-map","0:v:0","-map","1:a:0?","-c:a","copy","-c:v","libx264",
                     "-pix_fmt","yuv420p","-crf","22","-preset","veryfast","-threads","2","-movflags","+faststart",str(target)]
            prev=None
            with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
                try:
                    for i,status in enumerate(statuses):
                        ok,frame=cap.read()
                        if not ok:
                            raise ValueError(f"Missing source frame {i}")
                        tip=None
                        if valid[i]:
                            tip=tuple(panel_xy(fitted[i])[0])
                            if prev is not None:
                                cv2.line(layer,prev,tip,(139,210,88),2,cv2.LINE_AA)
                        prev=tip
                        right=layer.copy()
                        if tip is not None:
                            cv2.circle(right,tip,5,(110,240,255),-1,cv2.LINE_AA)
                        caption(right,tag.replace("_"," "), (14,26),.65)
                        caption(right,"Automatic 3D estimate", (14,54))
                        caption(right,f"Frame {i} of {n-1}     {times[i]:.3f} s",(14,376))
                        caption(right,(status if valid[i] else f"No estimate   {status}")[:52],(14,407),
                                .48,(155,216,193) if valid[i] else (145,179,240))
                        source=cv2.resize(frame,(left_width,432),interpolation=cv2.INTER_AREA)
                        encoder.stdin.write(np.concatenate((source,right),axis=1).tobytes())
                    if cap.read()[0]:
                        raise ValueError("Source has frames beyond the saved fit")
                finally:
                    encoder.stdin.close()
                if encoder.wait()!=0:
                    raise RuntimeError("Replay encoder failed")
            target.replace(out)
    finally:
        cap.release()
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("fit",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--label",default="Automatic rally")
    args=parser.parse_args()
    print(replay(args.video,args.fit,args.output,args.label))
