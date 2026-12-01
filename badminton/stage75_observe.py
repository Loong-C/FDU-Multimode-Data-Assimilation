"""Stage 7.5 event proposals from one raw MP4 or its detector-only feature cache."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from filelock import FileLock

from scripts.stage7_fetch_tracknet import digest
from .av_rally import propose_acoustic_events
from .camera import Camera
from .rally_end import infer_end
from .reconstruct import write_json
from .reconstruct_rally import finite_values
from .video_hits import detect_hits, _proximity
from .video_rally import main_interval, read_shuttle


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def observe_cached(cache_dir, *, holdout, audio=None):
    """Read raw detection/court/player features, never a previous fit or annotation.

    Historical Stage 7 folders are supported. Pixel visibility is masked here again
    for each research/deployment run, before any event or spatial evidence is formed.
    """
    cache=Path(cache_dir)
    meta=_json(cache/"shuttle"/"shuttle.json")
    ball_csv=cache/"shuttle"/"shuttle.csv"
    if digest(ball_csv)!=meta["output_sha256"]["shuttle.csv"]:
        raise ValueError("Shuttle CSV checksum differs from raw detector record")
    t,uv,confidence=read_shuttle(ball_csv)
    court=_json(cache/"court.json")
    cam=Camera.from_dict(court["camera"]) if court["status"]=="ok" else None
    if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or len(t)!=court["n_frames"]:
        raise ValueError("Detector and camera source clocks differ")
    view=main_interval(court["stable_mask"]) if cam else np.ones(len(t),bool)
    with np.load(cache/"players.npz") as players:
        feet,quality=players["feet_px"],players["confidence"]
    fit=view.copy()
    if holdout:
        fit[np.arange(len(t))%4==2]=False
    visible=uv.copy()
    visible[~fit]=np.nan
    strength=np.where(fit,confidence,0.)
    size=(meta["width"],meta["height"])
    base,pool=detect_hits(t,visible,feet,quality,cam,ball_confidence=strength,main_view=view,
                          image_size=size,return_pool=True)
    end=infer_end(cam,t,visible,base[-1].window.time_s,training=fit) if cam and base else None
    delay=None
    clip_hash=meta["cache_key"]["video_sha256"]
    if audio is not None:
        if audio.get("video_sha256",clip_hash)!=clip_hash:
            raise ValueError("Audio transients and visual features are from different source clips")
        pool,delay=propose_acoustic_events(pool,audio["candidates"],t,view_mask=view)
        # For standalone transients, a contemporaneous measured shuttle can identify a nearby
        # player. Audio in a long occlusion retains unknown side instead of inheriting a foot.
        seen=np.flatnonzero(np.isfinite(visible).all(axis=1))
        for event in pool:
            if event["sources"]!=["audio"] or not len(seen):
                continue
            i=seen[np.argmin(np.abs(t[seen]-event["time_s"]))]
            if abs(t[i]-event["time_s"])>.075:
                continue
            a=np.searchsorted(t,t[i]-.10); b=np.searchsorted(t,t[i]+.10,side="right")
            prox,side,floor=_proximity(visible[i],i,feet,quality,cam,size,(a,b))
            event["evidence"]["reach_score"]=float(prox)
            if prox>=.25 and side is not None:
                event.update(side=int(side),feet_xy_m=finite_values(floor))
    return dict(source="automatic raw video, unfilled detector centres",video_sha256=clip_hash,
                camera=court["camera"],times_s=t.tolist(),uv=finite_values(visible),
                confidence=strength.tolist(),fit_mask=fit.tolist(),view_mask=view.tolist(),
                holdout="native frame mod 4 == 2" if holdout else None,
                contacts=[asdict(h.window) for h in base],feet_xy_m=[finite_values(h.feet_xy_m) for h in base],
                event_details=[dict(frame=h.frame,side=h.side,confidence=h.confidence) for h in base],
                terminal=asdict(end) if end else None,candidates=pool,audio_delay=delay,
                audio_status=audio.get("status","ok") if audio is not None else "disabled")


def _features(video,cache,device):
    from .video_court import calibrate_video
    from .video_players import track_players
    from .video_shuttle import detect_shuttle

    meta=detect_shuttle(video,cache/"shuttle",device=device)
    clip_hash=meta["cache_key"]["video_sha256"]
    manifest_path=cache/"stage75-feature-hashes.json"
    components=["court.json","players.npz"]
    if manifest_path.is_file():
        manifest=_json(manifest_path)
        if manifest["video_sha256"]==clip_hash and all(
            (cache/name).is_file() and digest(cache/name)==manifest[name] for name in components
        ):
            return clip_hash
    court=calibrate_video(video)
    cam=Camera.from_dict(court["camera"]) if court["status"]=="ok" else None
    view=main_interval(court["stable_mask"]) if cam else np.ones(court["n_frames"],bool)
    feet,quality=track_players(video,cam,main_view=view)
    write_json(cache/"court.json",court)
    np.savez_compressed(cache/"players.npz",feet_px=feet,confidence=quality)
    write_json(manifest_path,dict(video_sha256=clip_hash,**{name:digest(cache/name) for name in components}))
    return clip_hash


def observe_video(video,cache_dir,*,holdout=False,use_audio=True,device=None):
    from .audio_hits import detect_audio

    video,cache=Path(video),Path(cache_dir)
    cache.mkdir(parents=True,exist_ok=True)
    with FileLock(str(cache/".stage75.lock"),timeout=900):
        clip_hash=_features(video,cache,device)
        audio=None
        if use_audio:
            path=cache/"audio.json"
            audio=_json(path) if path.is_file() else None
            if audio is None or audio.get("video_sha256")!=clip_hash:
                audio=detect_audio(video)
                write_json(path,audio)
        return observe_cached(cache,holdout=holdout,audio=audio)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--holdout",action="store_true")
    parser.add_argument("--no-audio",action="store_true")
    parser.add_argument("--device")
    args=parser.parse_args()
    bundle=observe_video(args.video,args.cache,holdout=args.holdout,use_audio=not args.no_audio,device=args.device)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,bundle)
