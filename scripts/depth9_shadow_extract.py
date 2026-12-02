"""Extract uncertain floor-shadow candidates from the two Fuzhou development videos."""
from hashlib import sha256
import argparse
import json

import cv2
import numpy as np

from badminton.camera import Camera
from badminton.depth9_shadow import candidates, conditional_height_interval, floor_points, shadow_mask
from badminton.reconstruct import ROOT, write_json
from badminton.video_court import calibrate_frame
from scripts.depth2_broadcast_features import source
from scripts.depth2_evaluate import source_digest


CFG_PATH = ROOT/"configs/depth9/shadow.json"
OUT = ROOT/"results/depth9/shadow"


def background_and_frames(video, frames, count):
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sampling = np.unique(np.linspace(0, n-1, min(n, count)).astype(int))
    pictures, requested = [], {}
    try:
        for index in sorted(set(sampling.tolist()) | set(frames)):
            if not 0 <= index < n:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f"Missing native frame {index} from {video}")
            if index in sampling:
                pictures.append(image)
            if index in frames:
                requested[index] = image
    finally:
        cap.release()
    return np.median(np.stack(pictures), axis=0).astype(np.uint8), requested, sampling.tolist()


def body_scale(cam, foot):
    if not np.isfinite(foot).all():
        return 0.
    xy = floor_points(cam, foot)
    if not np.isfinite(xy).all():
        return 0.
    return float(np.linalg.norm(cam.project([*xy, 1.75])-foot))


def overlay(image, mask, result, label, pose=None):
    out = image.copy()
    out[mask] = np.rint(.55*out[mask]+.45*np.array([0, 190, 255])).astype(np.uint8)
    if "search_rect_xyxy" in result:
        x0, y0, x1, y1 = result["search_rect_xyxy"]
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 180, 0), 1)
    if "search_foot_pixel" in result:
        foot = tuple(np.rint(result["search_foot_pixel"]).astype(int))
        cv2.drawMarker(out, foot, (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
    for i, row in enumerate(result["candidates"]):
        x, y, w, h = row["bbox_xywh"]
        cv2.rectangle(out, (x, y), (x+w, y+h), (0, 255, 255) if i == 0 else (100, 130, 150), 1)
        uv = tuple(np.rint(row["centroid_uv"]).astype(int))
        cv2.circle(out, uv, 3, (0, 255, 255), -1)
        if i == 0:
            cv2.putText(out, f"shadow centroid x={row['shadow_ground_centroid_xy_m'][0]:.2f}m", (x, max(20, y-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1, cv2.LINE_AA)
    if pose:
        for pixel in pose.get("joints", [])[10:]:
            if pixel is not None:
                cv2.circle(out, tuple(np.rint(pixel).astype(int)), 3, (255, 160, 80), 1)
    cv2.putText(out, label, (20, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def develop(tag, cfg, cached_pose):
    obs, archive, cache, video = source(tag)
    features_path = ROOT/f"results/depth2/broadcast/features/{tag}.json"
    features = json.loads(features_path.read_text(encoding="utf8"))
    assert sha256(video.read_bytes()).hexdigest() == features["video_sha256"]
    camera = Camera.from_dict(obs["camera"])
    with np.load(cache/"players.npz") as data:
        feet = data["feet_px"]
    contacts = [r for r in features["rows"] if not (features["left_censored"] and r["frame"] == 0)]
    desired = sorted({r["frame"]+o for r in contacts for o in cfg["temporal_offsets_frames"]
                      if 0 <= r["frame"]+o < len(feet)})
    background, frames, sampling = background_and_frames(video, desired, cfg["background_samples"])
    cv2.imwrite(str(OUT/f"{tag}-background.jpg"), background)
    results, tiles = [], []
    for contact in contacts:
        f, side = contact["frame"], contact["side"]
        window = []
        for offset in cfg["temporal_offsets_frames"]:
            frame = f+offset
            if frame not in frames:
                continue
            pose = cached_pose["frame_rows_far_near"][side][frame]
            hint = feet[frame, side]
            scale = body_scale(camera, hint)
            mask, drop = shadow_mask(frames[frame], background, camera, cfg)
            result = candidates(frames[frame], background, camera, hint, scale, cfg, mask_and_drop=(mask, drop))
            for row in result["candidates"]:
                row["conditional_bbox_height"] = conditional_height_interval(camera, hint, row)
                row["conditional_shoe_heights"] = [conditional_height_interval(camera, uv, row)
                    if uv is not None else None for uv in pose.get("joints", [None]*16)[10:]]
            result.update(frame=frame, offset=offset, side=side)
            if offset == 0:
                no_motion = candidates(background, background, camera, hint, scale, cfg)
                assert not no_motion["candidates"]
                result["background_identity_control_candidates"] = len(no_motion["candidates"])
                controls = []
                for sign in (-1, 1):
                    shifted = hint+[sign*cfg["counterfactual_horizontal_offset_body_heights"]*scale, 0.]
                    control = candidates(frames[frame], background, camera, shifted, scale, cfg, mask_and_drop=(mask, drop))
                    controls.append(dict(sign=sign, count=len(control["candidates"]),
                                         status="Unverified counterfactual search area, not annotated empty ground",
                                         search_rect=control.get("search_rect_xyxy")))
                result["shifted_search_controls"] = controls
                full = overlay(frames[frame], mask, result, f"{tag} f={frame} side={side}; candidate, not foot truth", pose)
                cv2.imwrite(str(OUT/f"{tag}-{frame:04d}-overlay.jpg"), full)
                if "search_rect_xyxy" in result:
                    x0, y0, x1, y1 = result["search_rect_xyxy"]
                    x0, x1 = max(0, x0-20), min(full.shape[1], x1+20)
                    y0, y1 = max(0, int(hint[1]-scale)-20), min(full.shape[0], y1+20)
                    crop = full[y0:y1, x0:x1]
                    tile = cv2.resize(crop, (320, 240), interpolation=cv2.INTER_AREA)
                    cv2.putText(tile, f"f={frame}, candidates={len(result['candidates'])}", (8, 18),
                                cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
                    tiles.append(tile)
            window.append(result)
        central = next(x for x in window if x["offset"] == 0)
        # Diagnostic correspondence only, never approve an uncalibrated contact factor.
        temporal = []
        if central["candidates"]:
            centre = np.array(central["candidates"][0]["shadow_ground_centroid_xy_m"])
            for row in window:
                if row["candidates"]:
                    match = min(row["candidates"], key=lambda x:np.linalg.norm(np.array(x["shadow_ground_centroid_xy_m"])-centre))
                    temporal.append(dict(frame=row["frame"], distance_to_central_ground_centroid_m=float(np.linalg.norm(
                        np.array(match["shadow_ground_centroid_xy_m"])-centre))))
        results.append(dict(frame=f, side=side, windows=window, nearest_temporal_candidates=temporal,
                            automatic_contact_constraint_approved=False))
    while len(tiles)%4:
        tiles.append(np.zeros((240, 320, 3), np.uint8))
    if tiles:
        cv2.imwrite(str(OUT/f"{tag}-contacts.jpg"), np.vstack([np.hstack(tiles[j:j+4]) for j in range(0, len(tiles), 4)]))
    return dict(tag=tag, video=str(video.relative_to(ROOT).as_posix()), video_sha256=features["video_sha256"],
        background_frames=sampling, camera=camera.to_dict(), contacts=results,
        source_files={str(p.relative_to(ROOT).as_posix()):source_digest(p) for p in [archive, features_path]},
        player_cache_sha256=sha256((cache/"players.npz").read_bytes()).hexdigest())


def probe(cfg):
    import torch
    from badminton.video_players import _detector, _candidate
    torch.set_num_threads(1)
    video = ROOT/cfg["handoff_probe"]["video"]
    fs = cfg["handoff_probe"]["frames"]
    background, frames, sampling = background_and_frames(video, fs, cfg["background_samples"])
    cam, calibration = calibrate_frame(background)
    net, device = _detector()
    rows = []
    for f, side in zip(fs, cfg["handoff_probe"]["sides"]):
        image = frames[f]
        height, width = image.shape[:2]
        crops = [(0, 0, width, height, "whole_frame"),
                 (int(.13*width), int(.1*height), int(.87*width), int(.99*height), "pipeline_main"),
                 (int(.23*width), int(.15*height), int(.77*width), int(.69*height), "pipeline_far")]
        for x0, y0, x1, y1, name in crops:
            rgb = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(device, dtype=torch.float32)/255.
            with torch.inference_mode():
                detection = net([tensor])[0]
            detections = []
            for box, score, label in zip(detection["boxes"].cpu().numpy(), detection["scores"].cpu().numpy(), detection["labels"].cpu().numpy()):
                if label != 1 or score < .24:
                    continue
                box = box+[x0, y0, x0, y0]
                left, top, right, bottom = box
                midpoint = np.array([(left+right)/2, (top+bottom)/2])
                if not .2*width < midpoint[0] < .8*width or (int(midpoint[1] > .53*height) != side):
                    continue
                foot = np.array([(left+right)/2, bottom])
                gate_side = _candidate(cam, foot, (right-left, bottom-top), width, height)
                detections.append(dict(score=float(score), box=box.tolist(), foot=foot,
                                       current_pipeline_geometric_gate_side=gate_side))
            if not detections:
                rows.append(dict(frame=f, side=side, crop=name, status="no_person_search_hint"))
                continue
            detection = max(detections, key=lambda x:x["score"])
            foot = detection.pop("foot")
            scale = body_scale(cam, foot)
            mask, drop = shadow_mask(image, background, cam, cfg)
            result = candidates(image, background, cam, foot, scale, cfg, mask_and_drop=(mask, drop))
            for c in result["candidates"]:
                c["conditional_bbox_height"] = conditional_height_interval(cam, foot, c)
            row = dict(frame=f, side=side, crop=name, status=result["status"], detection=detection,
                       detector_ground_xy_m=floor_points(cam, foot).tolist(), shadow=result)
            rows.append(row)
            full = overlay(image, mask, result, f"HANDOFF PROBE f={f}, {name}; no ground truth")
            cv2.putText(full, f"box ground x={row['detector_ground_xy_m'][0]:.2f}m; existing gate side={detection['current_pipeline_geometric_gate_side']}",
                        (20, 48), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
            box = np.rint(detection["box"]).astype(int)
            cv2.rectangle(full, tuple(box[:2]), tuple(box[2:]), (255, 0, 255), 1)
            cv2.imwrite(str(OUT/f"handoff-{f}-{name}.jpg"), full)
    return dict(video=str(video.relative_to(ROOT).as_posix()), video_sha256=sha256(video.read_bytes()).hexdigest(),
                camera=cam.to_dict(), calibration=calibration, background_frames=sampling, rows=rows,
                claim_under_check="The handoff's 3.94 m correction and 0.069 m near-foot difference have no archived prototype or reference foot measurement in the tracked repository.")


def main():
    global CFG_PATH, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/depth9/shadow.json")
    parser.add_argument("--output", default="results/depth9/shadow")
    args = parser.parse_args()
    CFG_PATH, OUT = ROOT/args.config, ROOT/args.output
    cv2.setNumThreads(1)
    cfg = json.loads(CFG_PATH.read_text(encoding="utf8"))
    OUT.mkdir(parents=True, exist_ok=True)
    pose_path = ROOT/"results/depth7/player-cache/inventory.json"
    poses = json.loads(pose_path.read_text(encoding="utf8"))
    clips = [develop(tag, cfg, next(x for x in poses["clips"] if x["tag"] == tag)) for tag in cfg["development_tags"]]
    write_json(OUT/"development.json", dict(config=cfg, clips=clips,
        source_hashes={str(p.relative_to(ROOT).as_posix()):source_digest(p) for p in [CFG_PATH,
            ROOT/"badminton/depth9_shadow.py", ROOT/"scripts/depth9_shadow_extract.py", pose_path]}))
    write_json(OUT/"handoff-probe.json", probe(cfg))
    print("Completed development and handoff probe shadow extraction", flush=True)


if __name__ == "__main__":
    main()
