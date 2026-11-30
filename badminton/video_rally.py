"""Reconstruct a stable-view rally from a single MP4 and generic pretrained weights."""
import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .camera import Camera
from .rally_end import infer_end
from .reconstruct import write_json
from .reconstruct_rally import finite_values, reconstruct


def main_interval(stable):
    """Use one contiguous camera view. Keep every original timestamp in the output."""
    mask = np.asarray(stable, bool)
    runs = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    result = np.zeros(len(mask),bool)
    if len(runs):
        start,stop = runs[np.argmax(runs[:,1]-runs[:,0])]
        result[start:stop] = True
    return result


def read_shuttle(path):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        rows = list(csv.DictReader(handle))
    if [int(r["frame"]) for r in rows] != list(range(len(rows))):
        raise ValueError("Detector frame numbers must cover the original clip in order")
    uv = np.array([[float(r[k]) if r[k] else np.nan for k in ("u_px","v_px")] for r in rows])
    confidence = np.array([float(r["confidence"]) for r in rows])
    return np.array([float(r["t_s"]) for r in rows]),uv,confidence


def unavailable(bundle,reason):
    n=len(bundle["times_s"])
    return dict(source=bundle["source"],camera=bundle["camera"],times_s=bundle["times_s"],
                success=False,optimizer_message=reason,segment_status=[],contact_times_s=[],
                terminal_kind="unknown",position_m=[[None,None,None] for _ in range(n)],
                frame_status=[reason]*n,fit_mask=bundle["fit_mask"])


def solve_video_bundle(bundle):
    if bundle["camera"] is None:
        return unavailable(bundle,"camera_rejected")
    if not bundle["contacts"]:
        return unavailable(bundle,"no_visual_contact_candidate")
    try:
        with threadpool_limits(limits=1):
            result = reconstruct(bundle)
    except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        return unavailable(bundle,f"fit_failed: {exc}")
    for i,usable in enumerate(bundle.get("view_mask",[True]*len(bundle["times_s"]))):
        if not usable:
            result["position_m"][i] = [None]*3
            result["frame_status"][i] = "outside_stable_view"
    return result


def run_video(video,output,*,device=None,holdout=False):
    from .video_court import calibrate_video
    from .video_shuttle import detect_shuttle
    from .video_players import track_players
    from .video_hits import detect_hits

    video,output=Path(video),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    clock=perf_counter()
    detector=detect_shuttle(video,output/"shuttle",device=device)
    times,uv,confidence=read_shuttle(output/"shuttle"/"shuttle.csv")
    court=calibrate_video(video)
    write_json(output/"court.json",court)
    if (len(times)!=court["n_frames"] or not len(times) or not np.isfinite(times).all()
            or abs(times[0])>.001 or np.any(np.diff(times)<=0)):
        raise ValueError("Inconsistent source clocks from detector and court calibration")
    cam=Camera.from_dict(court["camera"]) if court["status"]=="ok" else None
    view=main_interval(court["stable_mask"]) if cam else np.ones(len(times),bool)
    fit_mask=view.copy()
    if holdout:
        fit_mask[np.arange(len(times))%4==2]=False
    feet,person_conf=track_players(video,cam,main_view=view)
    np.savez_compressed(output/"players.npz",feet_px=feet,confidence=person_conf)
    allowed_uv=uv.copy()
    allowed_uv[~fit_mask]=np.nan
    ball_conf=confidence.copy()
    ball_conf[~fit_mask]=0
    hits=detect_hits(times,allowed_uv,feet,person_conf,cam,ball_confidence=ball_conf,main_view=view,
                     image_size=(detector["width"],detector["height"]))
    windows=[asdict(h.window) for h in hits]
    feet_xy=[finite_values(h.feet_xy_m) for h in hits]
    terminal=None
    if cam and hits:
        end=infer_end(cam,times,allowed_uv,hits[-1].window.time_s,training=fit_mask)
        terminal=asdict(end)
    bundle=dict(source="automatic raw video, unfilled detector centres",camera=court["camera"],times_s=times.tolist(),
                uv=finite_values(uv),contacts=windows,feet_xy_m=feet_xy,terminal=terminal,
                confidence=confidence.tolist(),fit_mask=fit_mask.tolist(),view_mask=view.tolist(),
                event_details=[dict(frame=int(h.frame),side=int(h.side) if h.side is not None else None,
                                    confidence=float(h.confidence)) for h in hits],
                holdout="native frame mod 4 == 2" if holdout else None)
    write_json(output/"observations.json",bundle)
    fit=solve_video_bundle(bundle)
    fit["elapsed_s"]=perf_counter()-clock
    write_json(output/"fit.json",fit)
    return bundle,fit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device")
    parser.add_argument("--holdout",action="store_true",help="Reserve source frame mod 4 == 2 for research scoring")
    parser.add_argument("--audio",action="store_true",help="Use available full-track audio timing evidence")
    args=parser.parse_args()
    bundle,fit=run_video(args.video,args.output,device=args.device,holdout=args.holdout)
    if args.audio:
        from .av_rally import fuse_bundle
        from .audio_hits import detect_audio
        audio=detect_audio(args.video)
        fused,timing,joint=fuse_bundle(bundle,audio["candidates"])
        write_json(args.output/"audio.json",audio)
        write_json(args.output/"fusion-timing.json",dict(audio=fused["audio"],time_s=timing))
        write_json(args.output/"fusion-joint.json",joint)
    print(f"{len(bundle['times_s'])} frames, {len(bundle['contacts'])} contact candidates, {fit['optimizer_message']}")


if __name__=="__main__":
    main()
