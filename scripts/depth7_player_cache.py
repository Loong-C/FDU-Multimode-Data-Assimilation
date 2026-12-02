"""What two Fuzhou development videos can provide at fixed known hits, using the installed pose network."""

from hashlib import sha256
import json
import cv2
import numpy as np
from scipy.special import expit

from badminton.camera import Camera
from badminton.video_players import _floor
from badminton.reconstruct import ROOT, write_json
from scripts.depth2_broadcast_features import source, CFG
from scripts.depth_broadcast_features import WEIGHT


TAGS = ("fuzhou_3_02_00", "fuzhou_3_07_05")
JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
SCHEMA = [
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]


def extract(frame, foot, cam, net, names):
    if not np.isfinite(foot).all():
        return {"status": "missing_foot"}
    floor = _floor(cam, foot)
    if floor is None:
        return {"status": "unusable_ground_ray"}
    head = cam.project([*floor, CFG["features"]["nominal_body_height_m"]])
    crop = np.linalg.norm(head - foot) * CFG["features"]["square_crop_multiplier"]
    if crop < 8:
        return {"status": "small_crop"}
    top = (head + foot) / 2 - crop / 2
    transform = np.array([[crop / 256, 0, top[0]], [0, crop / 256, top[1]]])
    patch = cv2.warpAffine(frame, transform, (256, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    net.setInput(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)[None].astype(np.float32) / 255.0)
    pred = dict(zip(names, net.forward(names)))
    if pred["Identity_1"].item() < CFG["features"]["pose_score"]:
        return {"status": "low_pose_score"}
    all_j = pred["Identity"].reshape(39, 5)
    uv = all_j[:, :2] * crop / 256 + top
    if np.linalg.norm(uv[[27, 28]].mean(axis=0) - foot) > 0.35 * crop:
        return {"status": "ankle_box_mismatch"}
    confidence = expit(all_j[JOINTS, 3:5]).min(axis=1)
    retained = [
        np.round(p, 2).tolist() if c >= CFG["features"]["landmark_score"] else None
        for p, c in zip(uv[JOINTS], confidence)
    ]
    # Component of the network silhouette with greatest pixel area; no metric label.
    _, _, stats, _ = cv2.connectedComponentsWithStats(
        (pred["Identity_2"].squeeze() > 0).astype(np.uint8)
    )
    outline = None
    if len(stats) > 1:
        x, y, w, h, area = stats[1:][np.argmax(stats[1:, cv2.CC_STAT_AREA])]
        outline = np.round(
            [top[0] + crop * x / 256, top[1] + crop * y / 256, crop * w / 256, crop * h / 256], 2
        ).tolist()
    return dict(
        status="pose",
        joints=retained,
        confidence=np.round(confidence, 3).tolist(),
        mask_xywh=outline,
        crop_width_px=round(float(crop), 2),
        crop_top_left_px=np.round(top, 2).tolist(),
        detector_foot_px=np.round(foot, 2).tolist(),
    )


def report(tag, net, names):
    obs, archive, cache, video = source(tag)
    cam = Camera.from_dict(obs["camera"])
    features_path = ROOT / f"results/depth2/broadcast/features/{tag}.json"
    features = json.loads(features_path.read_text(encoding="utf8"))
    assert features["video_sha256"] == sha256(video.read_bytes()).hexdigest()
    feet_file = cache / "players.npz"
    with np.load(feet_file) as data:
        feet = data["feet_px"]
        feet_fields = {k: list(data[k].shape) for k in data}
    cap = cv2.VideoCapture(str(video))
    sides = [[], []]
    try:
        for i in range(len(feet)):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Missing {tag} frame {i}")
            for side in (0, 1):
                sides[side].append(extract(frame, feet[i, side], cam, net, names))
    finally:
        cap.release()
    side_stats = []
    stamps = []
    for side, data in enumerate(sides):
        eligible = []
        for r in data:
            js = r.get("joints", [None] * 12)
            body = all(js[j] is not None for j in (0, 1, 6, 7))
            eligible.append(bool(body and any(p is not None for p in js[10:12])))
        still = np.zeros(len(data), bool)
        for i in range(1, len(data) - 1):
            if all(eligible[i - 1 : i + 2]):
                for j in (10, 11):
                    points = [data[t]["joints"][j] for t in (i - 1, i, i + 1)]
                    if (
                        None not in points
                        and np.linalg.norm(np.diff(np.array(points), axis=0), axis=1).max()
                        <= 0.025 * data[i]["crop_width_px"]
                    ):
                        still[i] = True
        stamps.append(still)
        side_stats.append(
            dict(
                side=side,
                frames=len(data),
                status_counts={
                    k: sum(r["status"] == k for r in data)
                    for k in sorted(set(r["status"] for r in data))
                },
                visible_torso_and_at_least_one_ankle=sum(eligible),
                stationary_ankle_proxy=int(still.sum()),
                stationary_ankle_frames=np.flatnonzero(still).tolist(),
                both_ankles=sum(
                    r["status"] == "pose" and all(q is not None for q in r["joints"][10:12])
                    for r in data
                ),
                bilateral_wrists=sum(
                    r["status"] == "pose" and all(q is not None for q in r["joints"][4:6]) for r in data
                ),
            )
        )
    hits = []
    for row in features["rows"]:
        idx, side = row["frame"], row["side"]
        left = max(0, idx - 8)
        right = min(len(feet), idx + 9)
        hit = sides[side][idx]
        js = hit.get("joints", [None] * 12)
        hits.append(
            dict(
                frame=idx,
                side=side,
                left_censored_placeholder=bool(idx == 0 and features["left_censored"]),
                cached_wrist_rows=len(row["wrists"]),
                cached_wrist_frames=sorted({w["frame"] for w in row["wrists"]}),
                cached_shaft_rows=sum(w["shaft"] is not None for w in row["wrists"]),
                native_status=hit["status"],
                visible_shoulders_hips=all(js[j] is not None for j in (0, 1, 6, 7)),
                ankles_above_visibility_threshold=sum(p is not None for p in js[10:12]),
                pre_still_frames=(
                    left + np.flatnonzero(stamps[side][left : max(left, idx - 2)])
                ).tolist(),
                post_still_frames=(idx + 3 + np.flatnonzero(stamps[side][idx + 3 : right])).tolist(),
            )
        )
    return dict(
        tag=tag,
        source_video=str(video.relative_to(ROOT).as_posix()),
        video_sha256=features["video_sha256"],
        features=str(features_path.relative_to(ROOT).as_posix()),
        cached_foot_file=str(feet_file.relative_to(ROOT).as_posix()),
        native_foot_arrays=feet_fields,
        cache_row_fields=list(features["rows"][0]),
        cached_wrist_fields=list(next(w for row in features["rows"] for w in row["wrists"])),
        reference_condition="Two left-censored openers excluded from true-hit-window counts across the two clips",
        native_fps=25,
        side_statistics=side_stats,
        hits=hits,
        frame_rows_far_near=sides,
    )


def main():
    cv2.setNumThreads(2)
    net = cv2.dnn.readNetFromONNX(str(WEIGHT))
    names = net.getUnconnectedOutLayersNames()
    data = [report(tag, net, names) for tag in TAGS]
    hits = [h for d in data for h in d["hits"] if not h["left_censored_placeholder"]]
    out = ROOT / "results/depth7/player-cache/inventory.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        out,
        dict(
            opaque_input="Only two Fuzhou development originals, automatic calibrated camera, detector-foot pixel cache and frozen checkpoint. No ball centers or body truth used in pose extraction.",
            previous_measurement_scope="Stage7 COCO detector boxes at a stride and bottom centers with gap interpolation. Depth2 keeps independently lifted arm snapshots within +/-2 frames. No inferred ground contact flag, athlete-specific metric scale trajectory, or calibrated jump-height observations were saved.",
            checkpoint_path=str(WEIGHT.relative_to(ROOT).as_posix()),
            checkpoint_sha256=sha256(WEIGHT.read_bytes()).hexdigest(),
            fields="frame_rows_far_near[side][frame].joints are native source pixel pairs or null below sigmoid presence/visibility gate .5. Source pose gate .5, ankle mean agrees within .35 of fixed 1.75m body crop. mask_xywh is a same-network foreground component. Pose channels and mask have shared network errors.",
            joint_order=SCHEMA,
            side_order=["far", "near"],
            still_proxy="Both shoulders and both hips plus >=1 ankle visible for 3 consecutive frames. At least one same ankle moves <=2.5% of crop width at both transitions (1/25 s apart). Qualifying neighbor frames are 3-8 frames from designated contact. This is image stationarity only; no labeled ground contact or standing height.",
            total_hit_windows=len(hits),
            cached_any_wrist=sum(bool(h["cached_wrist_frames"]) for h in hits),
            cached_any_moving_line=sum(bool(h["cached_shaft_rows"]) for h in hits),
            central_visible_shoulders_hips=sum(h["visible_shoulders_hips"] for h in hits),
            central_any_ankle=sum(h["ankles_above_visibility_threshold"] > 0 for h in hits),
            pre_and_post_stationary=sum(
                bool(h["pre_still_frames"] and h["post_still_frames"]) for h in hits
            ),
            clips=data,
        ),
    )


if __name__ == "__main__":
    main()
