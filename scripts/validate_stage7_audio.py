"""Calibrate on one development clip, audit native-clock transport, then export blind candidates."""
import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io.wavfile import write as write_wav
from scipy.optimize import linear_sum_assignment

from badminton.audio_hits import PARAMETERS, detect_audio
from badminton.reconstruct import ROOT, write_json


RAW=ROOT/"data/raw/bfmd"
CACHE=ROOT/"data/work/stage7/bfmd"
RESULTS=ROOT/"results/stage7c/audio"


def development_matches(truth, obs, delta, tolerance):
    """Hungarian matching prioritises cardinality and then absolute time difference."""
    distance=np.abs(np.subtract.outer(truth,obs-delta))
    i,j=linear_sum_assignment(np.where(distance<=tolerance,distance,100.))
    ok=distance[i,j]<=tolerance
    return i[ok],j[ok]


def transport_test():
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    with TemporaryDirectory() as directory:
        tmp=Path(directory)
        sr=24000
        samples=np.zeros(2*sr,dtype=float)
        # Three broadband impulses, one unrelated clap, and one deliberately silent strike.
        impulses=[.36,.76,1.12,1.53]
        rng=np.random.default_rng(102)
        length=round(.023*sr)
        for t in impulses:
            start=round(t*sr)
            samples[start:start+length]=.42*rng.normal(size=length)*np.exp(-np.arange(length)/(.0035*sr))
        write_wav(tmp/"pulse.wav",sr,np.rint(np.clip(samples,-1,1)*30000).astype(np.int16))
        graph=[ffmpeg,"-loglevel","error","-y","-f","lavfi","-i","color=s=64x48:r=30:d=2.5"]
        film=tmp/"sync.mov"
        subprocess.run(graph+["-itsoffset","0.20","-i",str(tmp/"pulse.wav"),
                       "-c:v","mpeg4","-c:a","pcm_s16le",str(film)],capture_output=True,check=True)
        detected=detect_audio(film)
        raw=np.array([c["raw_time_s"] for c in detected["candidates"]])
        expected=.2+np.array(impulses)
        mask=[float(np.min(abs(raw-x))) for x in expected]
        assert max(mask)<.012 and abs(detected["stream_clock"]["audio_minus_video_start_s"]-.2)<.001
        silent_time=1.05
        assert (abs(raw-silent_time)>.055).all()
        blank=tmp/"no_audio.mp4"
        subprocess.run(graph+["-c:v","mpeg4",str(blank)],capture_output=True,check=True)
        assert detect_audio(blank)["status"]=="no_audio_stream"
        return dict(audio_first_offset_s=.20,measured_clock=detected["stream_clock"],
                    known_impulses_video_pts_s=expected.tolist(),detected_raw_s=raw.tolist(),
                    max_raw_timing_error_s=max(mask),false_clap_video_pts_s=float(expected[2]),
                    missed_silent_hit_video_pts_s=silent_time,missing_stream_verified=True)


def calibrate():
    data=detect_audio(RAW/"demo_petronas.mp4")
    references=np.array([7,30,73,109,133])/30
    peaks=np.array([c["raw_time_s"] for c in data["candidates"]])
    strong=np.array([c["flux_z"]>=PARAMETERS["strong_score"] for c in data["candidates"]])
    high=peaks[strong]
    # Fit one constant lag by consensus of strong attacks anywhere on the full track.
    candidates=(high[:,None]-references).ravel()
    solutions=[]
    for shift in candidates[abs(candidates)<=.25]:
        i,j=development_matches(references,high,shift,1/30)
        if not len(i):
            continue
        delays=high[j]-references[i]
        solutions.append((len(i),-float(abs(delays-np.median(delays)).sum()),tuple(i),tuple(j)))
    _,_,i,j=max(solutions)
    i,j=np.array(i),np.array(j)
    shifts=high[j]-references[i]
    median=float(np.median(shifts))
    assert abs(median-PARAMETERS["delay_s"])<.001
    slopes=[float((shifts[b]-shifts[a])/(references[i[b]]-references[i[a]]))
            for a in range(len(i)) for b in range(a+1,len(i))]
    ri,pi=development_matches(references,peaks,PARAMETERS["delay_s"],.1)
    bins={}
    for name,mask in (("strong",strong),("weak",~strong)):
        count=int(mask.sum())
        hits=int(mask[pi].sum())
        bins[name]=dict(candidates=count,matches=hits,smoothed_hit_fraction=(hits+.5)/(count+1))
    data.update(development=dict(reference_contact_frames=[7,30,73,109,133],fps=30,
                n_matched_at_100ms=len(ri),matched_contact_frames=(30*references[ri]).round().astype(int).tolist(),
                detected_minus_truth_s=(peaks[pi]-PARAMETERS["delay_s"]-references[ri]).tolist(),
                consensus_strong_hit_frames=(30*references[i]).round().astype(int).tolist(),
                consensus_raw_delays_s=shifts.tolist(),median_raw_delay_s=median,
                strong_pairwise_drift_s_per_s=slopes,
                drift_interpretation="Three strong matches over 2 s cannot establish transport drift; fit a constant time correction only.",
                confidence_bins=bins,
                sigma_basis="Two 30-fps development frames; conservative floor covers visual marking, "
                "microphone and production latency. Transfer calibration is unknown; no target offset fitting.",
                synthetic=transport_test()))
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind",action="store_true",help="export three unseen full audio tracks with frozen parameters")
    args=parser.parse_args()
    tags=("kapal","yonex","victor") if args.blind else ("development",)
    for key in tags:
        result=calibrate() if key=="development" else detect_audio(RAW/f"demo_{key}.mp4")
        for path in (CACHE/key/"audio.json",RESULTS/(key+".json")):
            path.parent.mkdir(parents=True,exist_ok=True)
            write_json(path,result)
