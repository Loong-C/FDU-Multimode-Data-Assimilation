"""Independent detector-dropout study; frozen Depth9 ground/replay archives stay untouched."""
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import Camera
from badminton.depth9_ground import foreground_candidates
from badminton.depth9_ground_dropout import associate, fit_associations, hide_tail
from badminton.reconstruct import write_json
from scripts.depth2_broadcast_features import source
from scripts.depth2_evaluate import read, source_digest
from scripts.depth9_ground import frame_at


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/"configs/depth9/ground-dropout.json"
OUT = ROOT/"results/depth9/ground-dropout"


def candidate_cache(tag, times, view_mask, video, features, pixel_config):
    """No shuttle UV enters this extraction function or its disk cache."""
    path = OUT/(tag+"-RGB-candidates.json")
    input_digest = source_digest(ROOT/"results/stage7b/rallies"/(tag+".json"))
    extraction_key = dict(archive_sha256=input_digest, video_sha256=features["video_sha256"],
        terminal=features["terminal"], last_contact=features["contacts"][-1], pixel_config=pixel_config)
    if path.is_file():
        cached = read(path)
        if cached["extraction_key"] == extraction_key:
            return cached
    times = np.asarray(times)
    acquisition = np.asarray(view_mask, bool) & (np.arange(len(times))%4 != 2)
    terminal = features["terminal"]
    eligible = np.flatnonzero(acquisition & (times < terminal["time_s"]-pixel_config["background_end_margin_s"]))
    background_frames = eligible[np.unique(np.linspace(0, len(eligible)-1, min(pixel_config["background_samples"], len(eligible))).astype(int))]
    frames = np.flatnonzero(acquisition & (times > features["contacts"][-1]["time_s"])
        & (times <= terminal["time_s"]+.32+1e-9))
    cap = cv2.VideoCapture(str(video))
    rows = []
    try:
        background = np.median(np.stack([frame_at(cap, f) for f in background_frames]), axis=0).astype(np.uint8)
        gate = np.ones(background.shape[:2], bool)
        cv2.imwrite(str(OUT/(tag+"-background.jpg")), background)
        for f in frames:
            image = frame_at(cap, f)
            points, _ = foreground_candidates(image, background, gate, pixel_config)
            rows.append(dict(frame=int(f), time_s=float(times[f]), points=points))
    finally:
        cap.release()
    result = dict(extraction_key=extraction_key, background_frames=background_frames.tolist(), rows=rows,
        note="Full image gate independent of shuttle UV. Photometric offset uses the full frame; all candidates retain their original pixel location.")
    write_json(path, result)
    return result


def main():
    config = read(CONFIG)
    pixel = read(ROOT/config["pixel_extraction_parent"])
    impact = {**pixel, **read(ROOT/config["impact_parent"])}
    tag = config["tag"]
    automatic, archive, _, video = source(tag)
    features = read(ROOT/"results/depth2/broadcast/features"/(tag+".json"))
    times = np.asarray(automatic["times_s"])
    original = np.asarray(automatic["uv"], float)
    training = np.asarray(automatic["fit_mask"], bool) & np.asarray(automatic["view_mask"], bool)
    camera = Camera.from_dict(automatic["camera"])
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        cache = candidate_cache(tag, times, automatic["view_mask"], video, features, pixel)
        assert all(r["frame"]%4 != 2 for r in cache["rows"])
        assert all(f%4 != 2 for f in cache["background_frames"])
        rows = []
        for duration in config["dropout_durations_s"]:
            uv, mask, hidden = hide_tail(times, original, training, features["terminal"], duration)
            for shift in [[0, 0], *config["negative_seed_shifts_px"]]:
                association = associate(cache["rows"], times, uv, mask, features["contacts"][-1], features["terminal"], config, shift)
                result = fit_associations(association, times, features["terminal"], camera, impact, config)
                assert not any(hidden[f] for f in association["seed_frames"])
                row = dict(duration_s=duration, seed_shift_px=shift, hidden_frames=np.flatnonzero(hidden).tolist(),
                    remaining_training_frames=np.flatnonzero(mask).tolist(), result=result)
                write_json(OUT/(f"{tag}-dropout-{duration:.2f}-shift-{shift[0]}.json"), row)
                rows.append(row)
                print(duration, shift, result["status"], result["reason"],
                    result.get("anchor", {}).get("uv") if result.get("anchor") else None, flush=True)
    prior = read(ROOT/"results/depth9/ground/kink"/(tag+".json"))["variants"][0]["anchor"]
    summary = []
    for row in rows:
        result = row["result"]
        anchor = result["anchor"]
        summary.append(dict(duration_s=row["duration_s"], seed_shift_px=row["seed_shift_px"],
            status=result["status"], reason=result["reason"], seed_frames=result["association"]["seed_frames"],
            anchor=anchor, rgb_track_count=len(result.get("selected", [])),
            difference_from_previous_automatic_anchor_px=float(np.linalg.norm(np.asarray(anchor["uv"])-prior["uv"])) if anchor else None,
            difference_from_previous_automatic_anchor_m=float(np.linalg.norm(np.asarray(anchor["xy_m"])-prior["xy_m"])) if anchor else None))
    files = ["configs/depth9/ground-dropout.json", "badminton/depth9_ground_dropout.py", "scripts/depth9_ground_dropout.py",
        "badminton/depth9_ground.py", "configs/depth9/ground.json", "configs/depth9/ground-kink.json"]
    write_json(OUT/"extraction-summary.json", dict(tag=tag, config=config, rows=summary,
        video_sha256=features["video_sha256"], archive_sha256=source_digest(archive),
        source_hashes={p:source_digest(ROOT/p) for p in files},
        policy="Original UV at and after each dropout cutoff is unavailable. Subsequent causal association reads only RGB points. The old automatic anchor is loaded only after extraction for descriptive comparison, never for association or selection."))


if __name__ == "__main__":
    main()
