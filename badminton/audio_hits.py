"""Full-track acoustic hit candidates on decoded presentation timestamps.

The extractor accepts a media file alone. One shared offset is subtracted from
every acoustic onset; it was estimated on the Malaysia development clip.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, stft


PARAMETERS = dict(window_s=.024, hop_s=.005, difference_hops=2, band_hz=[900,9000],
                  median_background_s=.235, quantile=.40, amplitude_floor=.0001,
                  flux_floor=.035, min_score=1.75, min_prominence=1., refractory_s=.085,
                  strong_score=6.5, delay_s=.158, sigma_s=2/30,
                  weak_confidence=.09, strong_confidence=.70)


def read_clocked_pcm(video):
    """Decode mono float PCM and retain the actual PTS of each decoded audio block and frame."""
    ffmpeg=shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    source=[ffmpeg,"-nostdin","-y","-nostats","-hide_banner","-copyts","-i",str(video)]
    command=source+["-map","0:a:0","-af","aformat=sample_fmts=flt:channel_layouts=mono,ashowinfo",
                    "-c:a","pcm_f32le","-f","f32le","pipe:1"]
    process=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    log=process.stderr.decode("utf-8",errors="replace")
    if process.returncode:
        if "0:a:0" in log and "matches no streams" in log:
            return None
        raise ValueError(f"Unable to decode media: {log[-1400:]}")
    audio=re.findall(r"Parsed_ashowinfo[^\n]+?\bn:\s*(\d+) pts:\s*(-?\d+) pts_time:[^ ]+.*? rate:(\d+) nb_samples:(\d+)",log)
    # FFmpeg can interleave partial lines from two filtergraphs in a shared stderr.
    # Inspect video PTS in its own process so every block retains its native timestamp.
    proc_video=subprocess.run(source+["-map","0:v:0","-vf","showinfo","-an","-fps_mode","passthrough","-f","null",os.devnull],
                              capture_output=True,check=True)
    vlog=proc_video.stderr.decode("utf-8",errors="replace")
    video_frames=re.findall(r"Parsed_showinfo[^\n]+?\bn:\s*(\d+) pts:\s*(-?\d+) pts_time:([^ ]+)\s+duration:\s*(-?\d+)",vlog)
    timebase=re.search(r"Parsed_showinfo[^\n]+?config in time_base:\s*(\d+)/(\d+)",vlog)
    if not len(audio) or not len(video_frames) or timebase is None:
        raise ValueError("Decoded source presentation clocks missing")
    blocks=np.array(audio,dtype=int)
    if np.any(blocks[:,2]!=blocks[0,2]) or not np.array_equal(blocks[:,0],np.arange(len(blocks))):
        raise ValueError("Nonuniform sample rate or unordered audio frames")
    rate=int(blocks[0,2])
    pcm=np.frombuffer(process.stdout,dtype="<f4")
    if int(np.sum(blocks[:,3]))!=len(pcm):
        raise ValueError("Decoded PCM and timestamped block lengths differ")
    vids=np.array([[int(v[0]),int(v[1]),int(v[3])] for v in video_frames],dtype=int)
    unit=int(timebase[1])/int(timebase[2])
    vtime=vids[:,1]*unit
    if not np.array_equal(vids[:,0],np.arange(len(vids))) or np.any(np.diff(vtime)<=0):
        raise ValueError("Nonmonotonic decoded video clock")
    jumps=blocks[1:,1]-blocks[:-1,1]-blocks[:-1,3]
    if np.any(jumps<0):
        raise ValueError("Overlapping audio timestamps")
    offsets=np.r_[0,np.cumsum(blocks[:,3])]
    edges=np.r_[0,np.flatnonzero(jumps!=0)+1,len(blocks)]
    runs=[(int(offsets[a]),int(offsets[b]),float(blocks[a,1]/rate-vtime[0])) for a,b in zip(edges,edges[1:])]
    vdur=float(vids[-1,2]*unit) if vids[-1,2]>0 else float(np.median(np.diff(vtime)))
    audio_start=blocks[0,1]/rate
    audio_end=(blocks[-1,1]+blocks[-1,3])/rate
    clock=dict(video_first_pts_s=float(vtime[0]),video_last_pts_s=float(vtime[-1]),
               video_end_pts_s=float(vtime[-1]+vdur),video_frames=len(vtime),
               audio_first_pts_s=float(audio_start),audio_end_pts_s=float(audio_end),
               audio_minus_video_start_s=float(audio_start-vtime[0]),
               audio_minus_video_end_s=float(audio_end-vtime[-1]-vdur),
               sample_rate_hz=rate,decoded_samples=len(pcm),audio_blocks=len(blocks),
               audio_gap_count=int(np.count_nonzero(jumps)),total_audio_gaps_s=float(jumps.sum()/rate),
               packet_chain_minus_pcm_duration_s=float(audio_end-audio_start-(len(pcm)+jumps.sum())/rate),
               typical_video_frame_s=float(np.median(np.diff(vtime))) if len(vtime)>1 else vdur,
               fps_clock_method="FFmpeg -copyts ashowinfo native-rate PCM block PTS and showinfo video integer PTS/time base; first decoded video frame = 0")
    return pcm,rate,runs,clock


def transients(samples,rate):
    """Return all locally prominent broad-band attacks. Speech, shoes and claps can all qualify."""
    p=PARAMETERS
    w=round(rate*p["window_s"])
    h=round(rate*p["hop_s"])
    if len(samples)<w+4*h or rate<2000:
        return []
    f,t,z=stft(samples,fs=rate,window="hann",nperseg=w,noverlap=w-h,boundary=None,padded=False)
    band=(f>=p["band_hz"][0]) & (f<=p["band_hz"][1])
    if not band.any():
        return []
    mag=np.abs(z[band])
    per_frequency_floor=np.maximum(np.quantile(mag,p["quantile"],axis=1,keepdims=True),p["amplitude_floor"])
    whitened=np.log1p(mag/per_frequency_floor)
    shift=p["difference_hops"]
    flux=np.r_[np.zeros(shift),np.maximum(whitened[:,shift:]-whitened[:,:-shift],0).mean(axis=0)]
    width=round(p["median_background_s"]*rate/h)//2*2+1
    bg=median_filter(flux,size=width,mode="nearest")
    mad=median_filter(np.abs(flux-bg),size=width,mode="nearest")
    strength=(flux-bg)/(p["flux_floor"]+1.4826*mad)
    peaks=find_peaks(strength,height=p["min_score"],prominence=p["min_prominence"],
                     distance=max(1,round(p["refractory_s"]*rate/h)))[0]
    return [(float(t[i]),float(strength[i]),float(flux[i])) for i in peaks]


def detect_audio(video):
    """Return all candidates on the native clip clock, without consulting visual events or labels."""
    decoded=read_clocked_pcm(video)
    info=dict(source="full original audio, spectral flux",version=1,parameters=PARAMETERS,
              video_sha256=hashlib.sha256(Path(video).read_bytes()).hexdigest(),
              calibration=dict(development="BFMD Malaysia, five manually marked hits",
                  delay_s=PARAMETERS["delay_s"],sigma_s=PARAMETERS["sigma_s"],
                  drift_correction_s_per_s=0.,delay_scope="development broadcast chain; target latency unmeasured",
                  timing_model="raw_time_s - delay_s; container offsets applied before empirical correction. "
                  "Codec edit/priming accounted for by decoded timestamps; microphone distance, production and human label errors are confounded."))
    if decoded is None:
        return dict(**info,status="no_audio_stream",stream_clock=None,candidates=[])
    samples,rate,runs,clock=decoded
    candidates=[]
    for a,b,pts in runs:
        for local,z,flux in transients(samples[a:b],rate):
            raw=local+pts
            confidence=PARAMETERS["strong_confidence"] if z>=PARAMETERS["strong_score"] else PARAMETERS["weak_confidence"]
            candidates.append(dict(time_s=raw-PARAMETERS["delay_s"],raw_time_s=raw,sigma_s=PARAMETERS["sigma_s"],
                                   confidence=confidence,flux_z=z,flux=flux))
    return dict(**info,status="ok" if candidates else "no_transient",
                stream_clock=clock,candidates=candidates)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=detect_audio(args.video)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
