"""Raw MP4 to TrackNetV3 sigmoid heatmaps and one scored coordinate per source frame."""

import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
from filelock import FileLock
import numpy as np
from PIL import Image
import torch

from scripts.stage7_fetch_tracknet import DEFAULT_DIR, FILES, REV, digest, valid
from .reconstruct import write_json, write_rows


SIZE = (512,288)
LENGTH = 8
OUTPUTS = ("shuttle.csv","shuttle-heatmaps.npz")
SETTINGS = dict(version=1, sequence_length=LENGTH, background="clip median of up to 31 equally spaced source frames",
                network_size=list(SIZE), input="RGB median followed by eight RGB frames, float32 / 255",
                inference="nonoverlapping sequences, final context padded with last image",
                threshold=.5, detection="largest bounding rectangle of external thresholded contour",
                confidence="peak sigmoid in selected rectangle; global peak on a missing frame",
                heatmaps="unmodified sigmoid float32 (chunked N x 288 x 512 .npy members, keys mark first source frame)",
                upstream_model_commit=REV, weight_sha256=FILES["TrackNet_best.pt"])


def published_model(directory, device):
    directory=Path(directory)
    for name,checksum in FILES.items():
        if not valid(directory/name,checksum):
            raise ValueError(f"Missing or unverified {name}. Run python scripts/stage7_fetch_tracknet.py")
    spec=importlib.util.spec_from_file_location("official_tracknet_architecture",directory/"model.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    checkpoint=torch.load(directory/"TrackNet_best.pt",map_location="cpu",weights_only=True)
    args=checkpoint["param_dict"]
    if (args["model_name"],args["seq_len"],args["bg_mode"])!=("TrackNet",LENGTH,"concat"):
        raise ValueError("Unsupported checkpoint preprocessing convention")
    model=mod.TrackNet(3*(LENGTH+1),LENGTH)
    model.load_state_dict(checkpoint["model"],strict=True)
    return model.eval().to(device)


def rgb_input(bgr):
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    return np.asarray(Image.fromarray(rgb).resize(SIZE,Image.Resampling.BICUBIC)).transpose(2,0,1)


def median_background(video, n):
    sample_ids=np.unique(np.rint(np.linspace(0,n-1,min(31,n))).astype(int))
    cap=cv2.VideoCapture(str(video))
    try:
        images=[]
        for i in sample_ids:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
            ok,image=cap.read()
            if not ok:
                raise ValueError(f"Cannot decode background sample at frame {i}")
            images.append(image)
    finally:
        cap.release()
    # Compute in strips to bound temporary memory at full broadcast resolution.
    median=np.empty_like(images[0])
    for y in range(0,median.shape[0],32):
        strips=np.stack([image[y:y+32] for image in images])
        median[y:y+32]=np.median(strips,axis=0,overwrite_input=True).astype(np.uint8)
    return rgb_input(median),sample_ids.tolist()


def location(heat,width,height):
    contours,_=cv2.findContours((heat>.5).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return dict(u_px=None,v_px=None,confidence=float(heat.max()),visible=0)
    x,y,w,h=max((cv2.boundingRect(c) for c in contours),key=lambda rect:rect[2]*rect[3])
    # Match the upstream decoder: integer heatmap centre, then original image scale.
    u=int(int(x+w/2)*width/SIZE[0])
    v=int(int(y+h/2)*height/SIZE[1])
    return dict(u_px=u,v_px=v,confidence=float(heat[y:y+h,x:x+w].max()),visible=1)


def infer(video,directory,model,device,batch_size):
    cap=cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video {video}")
        fps=cap.get(cv2.CAP_PROP_FPS)
        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not np.isfinite(fps) or fps<=0 or n<1 or min(width,height)<2:
            raise ValueError("Video has no usable frames or frame clock")
        background,sample_ids=median_background(video,n)
        rows=[]
        pts=[]
        with torch.inference_mode(),ZipFile(directory/OUTPUTS[1],"w",compression=ZIP_DEFLATED,compresslevel=1) as archive:
            while len(rows)<n:
                batch=[]
                counts=[]
                for _ in range(batch_size):
                    sequence=[]
                    while len(sequence)<LENGTH:
                        ok,image=cap.read()
                        if not ok:
                            break
                        if image.shape[:2]!=(height,width):
                            raise ValueError("Frame dimensions changed within the clip")
                        pts.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
                        sequence.append(rgb_input(image))
                    if not sequence:
                        break
                    counts.append(len(sequence))
                    sequence.extend([sequence[-1]]*(LENGTH-len(sequence)))
                    batch.append(np.concatenate([background]+sequence))
                if not batch:
                    break
                tensor=torch.from_numpy(np.stack(batch)).to(device,dtype=torch.float32).div_(255.)
                heat=model(tensor).detach().cpu().numpy()
                if not np.isfinite(heat).all():
                    raise ValueError("TrackNet returned nonfinite probabilities")
                for predicted, count in zip(heat,counts):
                    predicted=predicted[:count]
                    first=len(rows)
                    with archive.open(f"heat_{first:08d}.npy","w") as dest:
                        np.lib.format.write_array(dest,predicted,allow_pickle=False)
                    for i,hmap in enumerate(predicted):
                        rows.append(dict(frame=first+i,t_s=0.,**location(hmap,width,height)))
        if len(rows)!=n or cap.read()[0]:
            raise ValueError(f"Video advertised {n} frames, decoded {len(rows)} or trailing frames")
    finally:
        cap.release()
    pts=np.asarray(pts)
    source_pts=np.isfinite(pts).all() and np.all(np.diff(pts)>0)
    timestamps=pts-pts[0] if source_pts else np.arange(n)/fps
    for row,t in zip(rows,timestamps):
        row["t_s"]=float(t)
    write_rows(directory/OUTPUTS[0],rows)
    return dict(frames=n,detected=sum(r["visible"] for r in rows),fps=float(fps),width=width,height=height,
                time_source="decoded PTS relative to first frame" if source_pts else "frame / container FPS",
                median_sample_frames=sample_ids)


def detect_shuttle(video,output_dir,*,device=None,checkpoint_dir=DEFAULT_DIR,batch_size=2):
    """Return a provenance mapping. CSV contains one row per frame, with blank xy for misses.

    Reads only the supplied movie and verified public network files. Cached inference
    is accepted only after checking the input, model/configuration and both output hashes.
    """
    video,output_dir=Path(video),Path(output_dir)
    if batch_size<1:
        raise ValueError("batch_size must be positive")
    output_dir.mkdir(exist_ok=True,parents=True)
    video_hash=digest(video)
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device in (None,"auto") else device)
    key=dict(video_sha256=video_hash,settings=SETTINGS)
    with FileLock(str(output_dir/".shuttle.lock"),timeout=600):
        metadata=output_dir/"shuttle.json"
        if metadata.is_file():
            try:
                old=json.loads(metadata.read_text(encoding="utf-8"))
            except (ValueError,OSError):
                old={}
            if (isinstance(old,dict) and old.get("cache_key")==key and
                    all(valid(output_dir/name,old.get("output_sha256",{}).get(name)) for name in OUTPUTS)):
                return old
        tic=perf_counter()
        model=published_model(checkpoint_dir,device)
        with tempfile.TemporaryDirectory(dir=output_dir) as temporary:
            temporary=Path(temporary)
            summary=infer(video,temporary,model,device,batch_size)
            summary.update(cache_key=key,source="automatic_raw_TrackNetV3",
                           official_readme=f"https://github.com/qaz812345/TrackNetV3/tree/{REV}",license="MIT",
                           video_name=video.name,device=str(device),torch_version=str(torch.__version__),
                           batch_size=batch_size,elapsed_seconds=perf_counter()-tic,
                           output_sha256={name:digest(temporary/name) for name in OUTPUTS})
            write_json(temporary/metadata.name,summary)
            for file in (*OUTPUTS,metadata.name):
                (temporary/file).replace(output_dir/file)
        return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("output_dir",type=Path)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--batch-size",type=int,default=2)
    parser.add_argument("--checkpoint-dir",type=Path,default=DEFAULT_DIR)
    args=parser.parse_args()
    report=detect_shuttle(args.video,args.output_dir,device=args.device,batch_size=args.batch_size,checkpoint_dir=args.checkpoint_dir)
    print(f"{report['detected']}/{report['frames']} visible predictions, {report['device']}, {report['elapsed_seconds']:.1f} s")


if __name__=="__main__":
    main()
