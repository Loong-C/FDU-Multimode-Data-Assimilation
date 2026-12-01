"""Raw Stage 7.5 real-video predictions. Evaluation-only references live in a separate module."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from badminton.reconstruct import ROOT, write_json
from badminton.real_shots import read_json


PROTOCOL = ROOT / "configs/stage75/real.json"
OUT = ROOT / "results/stage75/real"
RAW = ROOT / "data/work/stage75"
ARM_NAMES = ("stage7", "visual_candidates", "search", "geometry_terminal", "audio")


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def text_digest(file):
    return sha256(file.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def output_file(tag, mode, arm=None):
    group = "predictions" if arm else "observations"
    suffix = "-" + arm if arm else ""
    return OUT / group / f"{tag}-{mode}{suffix}.json"


def save(file, obj):
    file.parent.mkdir(parents=True, exist_ok=True)
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, separators=(",",":"), allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(file)


def fetch_new(archive):
    from scripts.fetch_tracknetv3 import fetch_members
    items = {
        "video/1_01_00.mp4":"81d967be45e1d8471bffe4e1cb2eec435f785fdc88756ae9c7b75e964d51a1a4",
        "video/1_02_00.mp4":"0a9b0c01c0b6b37db28d11eed3099b8f29c1a291f464f3dda0665be85a857da2",
        "csv/1_01_00_ball.csv":"94d1337d16520a693fa43e5953be38deabb74e784d0e84938e597061aeddc910",
        "csv/1_02_00_ball.csv":"95dc2a11c412058afa394025476e0d5248bfb2012ee5d9f458cd51b6db04353e",
    }
    folder = ROOT / "data/raw/tracknetv3/Professional/match1"
    fetch_members({"TrackNetV2/Professional/match1/"+name:(folder/name, checksum)
                   for name,checksum in items.items()}, archive)


def capture(tag, item):
    from badminton.stage75_observe import observe_video
    from badminton.audio_hits import detect_audio
    movie, cache = ROOT/item["movie"], ROOT/item["cache"]
    if not all((cache/f).is_file() for f in ("shuttle/shuttle.csv","shuttle/shuttle.json","players.npz","court.json")):
        observe_video(movie, cache, holdout=True, use_audio=False)
    # A cache in another directory, even for the same-named rally, must match the MP4.
    expected = read_json(cache/"shuttle/shuttle.json")
    if expected["cache_key"]["video_sha256"] != digest(movie) or expected["output_sha256"]["shuttle.csv"] != digest(cache/"shuttle/shuttle.csv"):
        raise ValueError(f"Raw detector cache differs from source for {tag}")
    archived = cache/"audio.json"
    if archived.exists() and read_json(archived).get("video_sha256")==digest(movie):
        audio = read_json(archived)
    else:
        audio = detect_audio(movie)
    save(RAW/tag/"audio-stage75.json", audio)


def observations(tag, mode):
    from badminton.stage75_observe import observe_cached
    item = read_json(PROTOCOL)["rallies"][tag]
    cache = ROOT/item["cache"]
    tic = perf_counter()
    kwargs = dict(holdout=mode=="holdout")
    vision = observe_cached(cache, **kwargs)
    vision_seconds = perf_counter()-tic
    audio = read_json(RAW/tag/"audio-stage75.json")
    tic = perf_counter()
    av = observe_cached(cache, audio=audio, **kwargs)
    av_seconds = perf_counter()-tic
    export = dict(vision, candidates_av=av["candidates"], audio_delay=av["audio_delay"],
                  audio_status=audio.get("status"), movie=item["movie"], input_sha256=digest(ROOT/item["movie"]),
                  feature_sha256={f:digest(cache/f) for f in ("shuttle/shuttle.csv","players.npz","court.json")},
                  candidate_seconds={"vision":vision_seconds,"av":av_seconds},
                  detector_seconds=read_json(cache/"shuttle/shuttle.json")["elapsed_seconds"])
    save(output_file(tag,mode), export)
    return export


def predict(job):
    from badminton.video_rally import solve_video_bundle
    tag, mode, arms = job
    item = read_json(PROTOCOL)["rallies"][tag]
    obs = read_json(output_file(tag,mode))
    with threadpool_limits(limits=1):
        for arm in arms:
            start = perf_counter()
            if arm=="stage7":
                fit_file = ROOT/item["cache"]/"fit.json"
                obs_file = fit_file.with_name("observations.json")
                if mode=="holdout" and fit_file.is_file() and obs_file.is_file():
                    historical = read_json(obs_file)
                    if any(historical[k]!=obs[k] for k in ("times_s","contacts","fit_mask","camera")):
                        raise ValueError(f"Frozen baseline preprocessing changed for {tag}")
                    fit = read_json(fit_file)
                    fit["archived_pipeline_seconds"] = fit.pop("elapsed_s",None)
                    fit["compute_scope"] = "archived Stage 7 pipeline (see archived_pipeline_seconds)"
                else:
                    # Restore the exact Stage 7 bundle convention, including the full detector
                    # array with its original fit mask. Stage 7.5 owns its stricter input mask.
                    from badminton.video_rally import read_shuttle
                    from badminton.reconstruct_rally import finite_values
                    _, xy, confidence = read_shuttle(ROOT/item["cache"]/"shuttle/shuttle.csv")
                    legacy = dict(obs, uv=finite_values(xy),confidence=confidence.tolist())
                    fit = solve_video_bundle(legacy)
                    fit["compute_scope"] = "Stage 7 solve only"
                times = fit.get("contact_times_s", [])
                # Stage 7 holds the selected identities fixed, including when the 3D solver rejects them.
                if len(times)!=len(obs["contacts"]):
                    times = [e["time_s"] for e in obs["contacts"]]
                fit["selected_event_times_s"] = times
            elif arm=="visual_candidates":
                fit = dict(selected_event_times_s=[c["time_s"] for c in obs["candidates"]],
                           trajectory_applicable=False, description="proposal-only measurement before sequence selection")
            else:
                from badminton.joint_events import infer_events
                candidates = obs["candidates_av" if arm=="audio" else "candidates"]
                fit = infer_events(obs, candidates, geometry=arm!="search", terminal=arm!="search")
                fit["selected_event_times_s"] = fit["contact_times_s"]
                fit.setdefault("camera", obs["camera"])
            fit["stage75_elapsed_s"] = perf_counter()-start
            fit["rally"],fit["mode"],fit["arm"] = tag,mode,arm
            fit["observations_sha256"] = text_digest(output_file(tag,mode))
            save(output_file(tag,mode,arm),fit)
            print(tag, mode, arm, round(fit["stage75_elapsed_s"],2), flush=True)


def seal():
    from badminton.joint_events import classify_rally
    protocol = read_json(PROTOCOL)
    for tag in protocol["rallies"]:
        for mode in protocol["modes"]:
            obs = read_json(output_file(tag,mode))
            for arm in protocol["arms"]:
                path = output_file(tag,mode,arm)
                fit = read_json(path)
                if arm in ("search","geometry_terminal","audio"):
                    classify_rally(obs,fit)
                fit["observations_sha256"] = text_digest(output_file(tag,mode))
                save(path,fit)
    files = [output_file(tag, mode, arm) for tag in protocol["rallies"] for mode in protocol["modes"]
             for arm in [None]+protocol["arms"]]
    methods = [ROOT/path for path in ("badminton/joint_events.py","badminton/event_structure.py","badminton/rally.py",
               "badminton/video_hits.py","badminton/av_rally.py","badminton/stage75_observe.py","scripts/stage75_real.py")]
    checksums = {p.relative_to(ROOT).as_posix():text_digest(p) for p in [PROTOCOL]+methods+files}
    write_json(OUT/"seal.json",dict(sha256=checksums,hash_convention="SHA-256 of text with LF line endings. Raw input hashes inside observations use original bytes.",
                                    protocol="All predeclared conditions sealed before scoring."))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step",choices=["fetch-new","capture","observe","predict","seal"])
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--rally",action="append")
    cli.add_argument("--mode",choices=("holdout","deployment"),action="append")
    cli.add_argument("--arm",choices=ARM_NAMES,action="append")
    cli.add_argument("--workers",type=int,default=1)
    args = cli.parse_args()
    protocol = read_json(PROTOCOL)
    tags = args.rally or list(protocol["rallies"])
    jobs = [(tag,mode,args.arm or protocol["arms"]) for tag in tags for mode in args.mode or protocol["modes"]]
    if args.step=="fetch-new":
        fetch_new(args.archive)
    elif args.step=="capture":
        for tag in tags:
            capture(tag,protocol["rallies"][tag])
    elif args.step=="observe":
        for tag,mode,_ in jobs:
            observations(tag,mode)
    elif args.step=="seal":
        seal()
    elif args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(predict, jobs))
    else:
        for job in jobs:
            predict(job)


if __name__=="__main__":
    main()
