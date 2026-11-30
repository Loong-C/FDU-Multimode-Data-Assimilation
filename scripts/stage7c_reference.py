"""Evaluation-only alignment of BFMD demo MP4s to official full-match annotations.

Run python scripts/fetch_bfmd.py --stage7-references, then
python -m scripts.stage7c_reference. load_reference(tag) constructs local frame
and time arrays from the verified alignment. No automatic rally outputs or
audio are used. BFMD TrackNet model centres provide a noisy pixel reference.
"""
from collections import defaultdict
from hashlib import sha256
import json

import cv2
import numpy as np

from badminton.reconstruct import ROOT, write_json


RAW = ROOT/"data/raw/bfmd"
OUT = ROOT/"results/stage7c/reference/alignment.json"
TAGS = {"petronas":"malaysia","kapal":"kapal","victor":"victor","yonex":"yonex"}


def _read(tag, filename):
    file=RAW/TAGS[tag]/(filename+".json")
    obj=json.loads(file.read_text(encoding="utf-8-sig"))
    if isinstance(obj,list):
        if len(obj)!=1:
            raise ValueError(f"Ambiguous match in {file}")
        return obj[0]
    return obj


def _boxes(tag,w,h):
    tracks=_read(tag,"shuttle")["predictions"]
    [prediction]=tracks
    [track]=prediction["result"]
    seq=track["value"]["sequence"]
    uv=np.full((max(row["frame"] for row in seq)+1,2),np.nan)
    ids=np.asarray([row["frame"] for row in seq])
    if len(ids)!=len(np.unique(ids)) or ids.min()<0:
        raise ValueError(f"{tag} contains duplicate or negative shuttle frame IDs")
    for row in seq:
        if row["enabled"]:
            centre=np.array([(row["x"]+row["width"]/2)*w/100,(row["y"]+row["height"]/2)*h/100])
            if (centre>=0.).all() and (centre<[w,h]).all():
                uv[row["frame"]]=centre
    return uv


def _labels(tag):
    out=defaultdict(set)
    for ann in _read(tag,"shot_type")["annotations"]:
        for row in ann["result"]:
            if row.get("origin")!="manual":
                continue
            for interval in row["value"]["ranges"]:
                if interval["start"]==interval["end"]:
                    out[interval["start"]].update(row["value"]["timelinelabels"])
    return out


def _measure_alignment(tag):
    path=RAW/("demo_"+tag+".mp4")
    cap=cv2.VideoCapture(str(path))
    try:
        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        w,h=[int(cap.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
        if n<30 or not np.isclose(fps,30):
            raise ValueError(f"{tag}: unsupported video clock")
        uv=_boxes(tag,w,h)
        candidates=[]
        for game,data in _read(tag,"metadata")["games"].items():
            for idx,rally in enumerate(data["rallies"]):
                if rally["end"]-rally["start"] >= .4*n:
                    for shift in range(-2,3):
                        candidates.append((game,idx,rally["start"],rally["end"],shift))
        starts=np.asarray([c[2]+c[4] for c in candidates])
        stops=np.asarray([c[3] for c in candidates])
        background=[]
        for i in np.linspace(0,n-1,25).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
            ok,image=cap.read()
            if not ok:
                raise ValueError("Invalid median-background sample")
            background.append(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
        bg=np.median(np.stack(background),axis=0).astype(np.int16)
        del background
        # Retain both source-frame parities; subsampling a 30 Hz rendered demo
        # can alias repeated exposures and make a one-frame lag look preferable.
        frames=np.arange(8,n-8)
        evidence=np.full((len(candidates),len(frames)),np.nan)
        grid=np.arange(-4,5)
        dx,dy=np.meshgrid(grid,grid)
        cap.set(cv2.CAP_PROP_POS_FRAMES,0)
        slot=0
        for i in range(n):
            ok,image=cap.read()
            if not ok:
                raise ValueError(f"Failed to decode {tag} at {i}")
            if slot>=len(frames) or i!=frames[slot]:
                continue
            ids=starts+i
            active=(ids>=0)&(ids<len(uv))&(ids<stops)
            coords=uv[np.clip(ids,0,len(uv)-1)]
            active &= np.isfinite(coords).all(axis=1)
            sel=np.flatnonzero(active)
            centre=np.rint(coords[sel]).astype(int)
            xx=np.clip(centre[:,0,None]+dx.ravel(),0,w-1)
            yy=np.clip(centre[:,1,None]+dy.ravel(),0,h-1)
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            patch=gray[yy,xx].astype(np.int16)-bg[yy,xx]
            evidence[sel,slot]=np.partition(patch,-5,axis=1)[:,-5:].mean(axis=1)
            slot+=1
        if cap.read()[0]:
            raise ValueError("Declared video count differs from decoded frames")
    finally:
        cap.release()
    usable=np.isfinite(evidence).sum(axis=1)
    score=np.array([np.nanmedian(x) if m>=max(15,.4*len(frames)) else -np.inf
                    for x,m in zip(evidence,usable)])
    best=int(np.argmax(score))
    game,idx,start,stop,shift=candidates[best]
    same=[i for i,c in enumerate(candidates) if c[:2]==(game,idx)]
    alternative=[i for i,c in enumerate(candidates) if c[:2]!=(game,idx) and np.isfinite(score[i])]
    other=max(alternative,key=lambda i:score[i]) if alternative else None
    def detail(i):
        g,r,s,e,d=candidates[i]
        return dict(game=g,rally_index=r,metadata_interval=[s,e],offset_from_rally_start_frames=d,
                    samples=int(usable[i]),brightness_score=float(score[i]) if np.isfinite(score[i]) else None)
    # A unique plausible-length interval must win on movement/brightness as
    # well as having the right duration. Check both temporal halves for drift.
    halves=[]
    for section in np.array_split(np.arange(len(frames)),2):
        values=[]
        for i in same:
            part=evidence[i,section]
            values.append(float(np.nanmedian(part)) if np.isfinite(part).sum()>=6 else None)
        valid=[j for j,v in enumerate(values) if v is not None]
        winner=max(valid,key=lambda j:values[j]) if valid else None
        halves.append(dict(winning_shift=None if winner is None else candidates[same[winner]][4],scores=values))
    neighbouring=[score[i] for i in same if i!=best]
    agreed=(abs(stop-start-n)<=2 and abs(shift)<=1 and score[best]>12 and
            score[best]>1.15*max(neighbouring) and
            (other is None or score[best]>1.4*score[other]) and all(a["winning_shift"]==shift for a in halves))
    return dict(status="ok" if agreed else "unresolved",n_frames=n,fps=fps,width=w,height=h,
                source_start_frame=int(start+shift) if agreed else None,winning=detail(best),
                same_rally_offsets=[detail(i) for i in same],other_rally=detail(other) if other is not None else None,
                tested_rallies=len(candidates)//5,first_last_half=halves,sha256=sha256(path.read_bytes()).hexdigest())


def _reference(tag,record):
    if record["status"]!="ok":
        return dict(status="unresolved",n_frames=record["n_frames"],fps=record["fps"])
    start,n,fps=record["source_start_frame"],record["n_frames"],record["fps"]
    frames=np.arange(n)
    labels=_labels(tag)
    hits=sorted(f-start for f,tags in labels.items() if "hit" in tags and start<=f<start+n)
    if not hits:
        raise ValueError(f"Accepted alignment with no manual contacts in {tag}")
    endings=sorted((f-start,l) for f,tags in labels.items() if start+hits[-1]<=f<start+n
                   for l in tags if l in {"bounce","net_hit"})
    end,kind=(None,"unknown") if not endings else (endings[0][0],"net" if endings[0][1]=="net_hit" else "ground")
    uv_full=_boxes(tag,record["width"],record["height"])
    uv=np.full((n,2),np.nan)
    take=start+frames<len(uv_full)
    uv[take]=uv_full[start+frames[take]]
    derived=sorted(row["frame"]-start for row in _read(tag,"hit_inferred")["hits"] if start<=row["frame"]<start+n)
    return dict(status="ok",n_frames=n,fps=fps,source_start_frame=start,times_s=frames/fps,uv=uv,
                hit_frames=np.array(hits),hit_times_s=np.array(hits)/fps,terminal_kind=kind,terminal_frame=end,
                terminal_time_s=None if end is None else end/fps,terminal_source="manual BFMD shot_type.json",
                active_mask=(frames>=hits[0])&(frames<=(end if end is not None else n-1)),
                active_end_confirmed=end is not None,inferred_hit_file_matches=derived==hits,
                uv_source="official BFMD TrackNet enabled box centre")


def load_reference(tag):
    """Load evaluation-only arrays after a verified image-based alignment."""
    if tag not in TAGS:
        raise ValueError(f"Unknown BFMD demo {tag}")
    records=json.loads(OUT.read_text(encoding="utf-8"))["clips"]
    return _reference(tag,records[tag])


def main():
    pinned=json.loads((ROOT/"configs/stage7/bfmd-files.json").read_text(encoding="utf-8"))
    for filename,_,digest in pinned:
        if sha256((RAW/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Unexpected published reference bytes for {filename}")
    clips={tag:_measure_alignment(tag) for tag in TAGS}
    for tag,record in clips.items():
        ref=_reference(tag,record)
        if ref["status"]=="ok":
            record.update(manual_hits=len(ref["hit_frames"]),enabled_centres=int(np.isfinite(ref["uv"][:,0]).sum()),
                          first_hit_frame=int(ref["hit_frames"][0]),last_hit_frame=int(ref["hit_frames"][-1]),
                          terminal_kind=ref["terminal_kind"],terminal_frame=ref["terminal_frame"],
                          derived_hit_file_agrees=ref["inferred_hit_file_matches"])
    if clips["petronas"]["source_start_frame"]!=10317:
        raise ValueError("Malaysia positive control disagrees with Stage 1 alignment")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    write_json(OUT,dict(clip_clock="0-based decoded local frames; source frame = local frame + verified offset",
        method="25-frame median background; sample all decoded frames excluding eight frames at edges. At each official model centre, average the five largest increments above background in a 9x9 patch; aggregate with the median. Compare all metadata rallies lasting at least 40% of the demo, each shifted by -2..+2 frames. Require match length within two frames, shift up to one, score >12, >1.15x neighbouring offsets, >1.4x best different rally, and agreement in both halves. Audio and automatic system predictions are never opened.",
        clips=clips))
    print(json.dumps({tag:[r["status"],r["source_start_frame"],r.get("manual_hits"),r.get("terminal_kind")]
                      for tag,r in clips.items()}))


if __name__=="__main__":
    main()
