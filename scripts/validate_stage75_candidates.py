"""Check raw proposal isolation, occluded reversals, clip-local audio clocks and development recall."""
import csv
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from badminton.av_rally import estimate_clip_delay, propose_acoustic_events
from badminton.event_scores import event_metrics
from badminton.reconstruct import ROOT, write_json
from badminton.stage75_observe import observe_cached, observe_video
from badminton.video_hits import detect_hits
from scripts.stage7_fetch_tracknet import digest


def synthetic_checks():
    t=np.arange(61)/30
    xy=np.c_[360+300*np.minimum(t,2-t),200+18*t]
    xy[(t>=.8)&(t<=1.2)]=np.nan
    base,pool=detect_hits(t,xy,np.full((len(t),2,2),np.nan),np.zeros((len(t),2)),return_pool=True)
    gap=[c for c in pool if "gap" in c["sources"]]
    assert not any(abs(h.window.time_s-1)<.1 for h in base)
    assert any(abs(c["time_s"]-1)<=1/30+.001 for c in gap)

    anchors=[dict(time_s=t,baseline=True,visual_confidence=.6) for t in [0,1.14,2.85,3.55]]
    peaks=[dict(raw_time_s=c["time_s"]+.205,confidence=.70) for c in anchors]
    clock=estimate_clip_delay(anchors,peaks)
    assert clock["status"]=="estimated" and abs(clock["delay_s"]-.205)<.006
    periodic=[dict(time_s=float(v),baseline=True,visual_confidence=.8) for v in np.arange(8)*.20]
    ambiguous=estimate_clip_delay(periodic,[dict(raw_time_s=c["time_s"]+.09,confidence=.7) for c in periodic])
    assert ambiguous["status"]=="unresolved" and ambiguous["weight"]<clock["weight"]

    raw=[dict(raw_time_s=.65,time_s=-9.,confidence=.7)]
    audio,weak=propose_acoustic_events([],raw,t)
    assert len(audio)==1 and audio[0]["sources"]==["audio"] and audio[0]["time_s"]==.65
    assert weak["status"]=="unresolved" and 0<audio[0]["audio_confidence"]<raw[0]["confidence"]
    return dict(occlusion=dict(true_contact_s=1.,baseline_hits=[h.window.time_s for h in base],proposed=gap),
                true_delay_s=.205,recovered=clock,ambiguous_periodic=ambiguous,
                standalone_without_visual_or_calibration=audio)


def holdout_invariance(cache,audio,expected):
    with TemporaryDirectory() as name:
        copy=Path(name)
        (copy/"shuttle").mkdir()
        for rel in ["court.json","players.npz"]:
            copyfile(cache/rel,copy/rel)
        ball=Path("shuttle/shuttle.csv")
        with (cache/ball).open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            rows=list(reader)
            fields=reader.fieldnames
        for row in rows[2::4]:
            row.update(u_px="13",v_px="701",confidence="1",visible="1")
        with (copy/ball).open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        meta=json.loads((cache/"shuttle/shuttle.json").read_text())
        meta["output_sha256"]["shuttle.csv"]=digest(copy/ball)
        write_json(copy/"shuttle/shuttle.json",meta)
        repeated=observe_cached(copy,holdout=True,audio=audio)
        assert expected==repeated
        return dict(replaced_source_frames=len(rows[2::4]),equal_entire_inference_bundle=True)


def main():
    checks=synthetic_checks()
    cache=ROOT/"data/work/stage7/bfmd/petronas"
    development=ROOT/"results/stage7c/audio/development.json"
    audio=json.loads(development.read_text())
    # Pass only raw measurements and their content hash to the prediction interface.
    peaks={k:audio[k] for k in ["video_sha256","status","candidates"]}
    if not (cache/"court.json").exists() or not (cache/"players.npz").exists():
        observe_video(ROOT/"data/raw/bfmd/demo_petronas.mp4",cache,use_audio=False)
    bundles={mode:observe_cached(cache,holdout=mode=="holdout",audio=peaks) for mode in ["deployment","holdout"]}
    checks["holdout_poisoning"]=holdout_invariance(cache,peaks,bundles["holdout"])
    old=cache/"observations.json"
    if old.is_file():
        historical=json.loads(old.read_text())
        assert historical["contacts"]==bundles["holdout"]["contacts"]
        checks["frozen_stage7_contacts_equal"]=True
    review=audio["development"]
    hits=[f/review["fps"] for f in review["reference_contact_frames"]]
    checks["development"]={}
    for mode,b in bundles.items():
        pool=b["candidates"]
        scores={}
        for method,events in [("baseline",b["contacts"]),("visual_pool",[p for p in pool if p["sources"]!=["audio"]]),
                              ("audiovisual_pool",pool)]:
            scores[method]=event_metrics(hits,[c["time_s"] for c in events])
        checks["development"][mode]=dict(events=scores,audio_delay=b["audio_delay"],
                                        manual_delay_s=review["median_raw_delay_s"])
    path=ROOT/"results/stage75/candidates-validation.json"
    path.parent.mkdir(exist_ok=True,parents=True)
    write_json(path,checks)
    print(path)


if __name__=="__main__":
    main()
