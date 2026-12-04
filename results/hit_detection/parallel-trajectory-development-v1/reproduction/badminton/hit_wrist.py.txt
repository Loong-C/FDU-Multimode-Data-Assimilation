"""Add racket contacts supported by native-frame arm motion and a visible shuttle flight.

The fixed rescue policy was selected on development footage. Its support score is
geometric and is not calibrated as a contact probability.
"""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import cv2
import numpy as np
from filelock import FileLock
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks
from scipy.special import expit

from scripts.stage7_fetch_tracknet import digest


DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "data/raw/depth-pose/pose.onnx"
MODEL_SHA256 = "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f"
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/pose_estimation_mediapipe/pose_estimation_mediapipe_2023mar.onnx"
)
JOINTS = (11, 12, 13, 14, 15, 16)  # left/right shoulders, elbows, wrists
CACHE_VERSION = 1


def prepare_weights(path=DEFAULT_MODEL):
    """Verify the pinned public MediaPipe model, downloading it when absent."""
    from urllib.request import urlretrieve

    path = Path(path)
    if path.is_file():
        if digest(path) != MODEL_SHA256:
            raise ValueError(f"Unexpected wrist pose model at {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=600):
        if not path.is_file():
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
            try:
                urlretrieve(MODEL_URL, temporary)
                if digest(temporary) != MODEL_SHA256:
                    raise ValueError("Downloaded pose model checksum mismatch")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        if digest(path) != MODEL_SHA256:
            raise ValueError(f"Unexpected wrist pose model at {path}")
    return path


def _infer_pose(video, boxes, view, model_path):
    net = cv2.dnn.readNetFromONNX(str(model_path))
    names = net.getUnconnectedOutLayersNames()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    xy = np.full((len(view), 2, len(JOINTS), 2), np.nan, dtype=np.float32)
    quality = np.zeros(xy.shape[:-1], dtype=np.float32)
    height = np.full((len(view), 2), np.nan, dtype=np.float32)
    times = np.zeros(len(view), dtype=float)
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(view):
            raise ValueError(f"Video and person tracks have different frame counts for {video}")
        for frame, main_view in enumerate(view):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Missing source frame {frame} in {video}")
            times[frame] = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not main_view:
                continue
            for side, box in enumerate(boxes[frame]):
                if not np.isfinite(box).all():
                    continue
                box_width, box_height = box[2:] - box[:2]
                width = 1.6 * max(box_height, box_width)
                if min(box_width, box_height) <= 0 or width < 16:
                    continue
                centre = (box[:2] + box[2:]) * 0.5
                offset = centre - width / 2
                transform = np.array([[width / 256, 0, offset[0]], [0, width / 256, offset[1]]])
                crop = cv2.warpAffine(
                    bgr, transform, (256, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
                )
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
                net.setInput(rgb[None, ...])
                outputs = dict(zip(names, net.forward(names)))
                if outputs["Identity_1"].item() < 0.5:
                    continue
                landmarks = outputs["Identity"].reshape(39, 5)
                coordinates = landmarks[:, :2] * width / 256 + offset
                # The square crop sometimes contains both players. The inferred feet
                # must agree with the source detector before attributing the arms.
                feet = np.array([centre[0], box[3]])
                if np.linalg.norm(coordinates[[27, 28]].mean(axis=0) - feet) > 0.35 * width:
                    continue
                xy[frame, side] = coordinates[list(JOINTS)]
                quality[frame, side] = expit(landmarks[list(JOINTS), 3:5]).min(axis=1)
                height[frame, side] = box_height
    finally:
        cap.release()
    # Use the same native clock as video_shuttle.infer, including its fallback
    # for video backends which do not expose strictly increasing presentation times.
    if len(times):
        if np.isfinite(times).all() and np.all(np.diff(times) > 0):
            times -= times[0]
        elif np.isfinite(fps) and fps > 0:
            times = np.arange(len(times)) / fps
        else:
            raise ValueError(f"Video has no recoverable source clock: {video}")
    return dict(times=times, xy=xy, quality=quality, height=height)


def extract_wrist_pose(
    video,
    cues,
    *,
    cache_dir=None,
    model_path=DEFAULT_MODEL,
    player_cues_sha256=None,
    expected_video_sha256=None,
):
    """Estimate arms for both tracked players on all main-view frames of a source movie."""
    video = Path(video)
    model_path = prepare_weights(model_path)
    boxes = np.asarray(cues["boxes_px"], dtype=np.float32)
    view = np.asarray(cues["main_view"], dtype=bool)
    if view.ndim != 1 or boxes.shape != (len(view), 2, 4):
        raise ValueError("Expected per-frame main-view flags and two player boxes")
    cue_hash = sha256(np.ascontiguousarray(boxes).tobytes())
    cue_hash.update(np.ascontiguousarray(view).tobytes())
    video_hash = digest(video)
    if expected_video_sha256 is not None and expected_video_sha256 != video_hash:
        raise ValueError("Wrist source video differs from the shuttle source")
    metadata = dict(
        version=CACHE_VERSION,
        video_sha256=video_hash,
        pose_sha256=MODEL_SHA256,
        frames=len(view),
        player_cues_sha256=player_cues_sha256,
        input_boxes_and_view_sha256=cue_hash.hexdigest(),
        joint_order=list(JOINTS),
    )
    if cache_dir is None:
        data = _infer_pose(video, boxes, view, model_path)
        if digest(video) != video_hash:
            raise ValueError("Source video changed while estimating wrist pose")
        return dict(data, metadata=metadata)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "wrist_pose.npz"
    with FileLock(str(cache_dir / ".wrist-pose.lock"), timeout=600):
        if dest.is_file():
            try:
                with dest.open("rb") as stream, np.load(stream, allow_pickle=False) as archive:
                    if json.loads(str(archive["metadata"])) == metadata:
                        data = {k: archive[k] for k in ("times", "xy", "quality", "height")}
                        shapes = {
                            "times": (len(view),),
                            "xy": (len(view), 2, 6, 2),
                            "quality": (len(view), 2, 6),
                            "height": (len(view), 2),
                        }
                        if all(data[key].shape == shape for key, shape in shapes.items()):
                            return dict(metadata=metadata, **data)
            except (ValueError, OSError, KeyError, EOFError, BadZipFile):
                pass
        data = _infer_pose(video, boxes, view, model_path)
        if digest(video) != video_hash:
            raise ValueError("Source video changed while estimating wrist pose")
        with NamedTemporaryFile(dir=cache_dir, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, metadata=json.dumps(metadata), **data)
            temporary.replace(dest)
        finally:
            temporary.unlink(missing_ok=True)
    return dict(metadata=metadata, **data)


def wrist_motion(times, pose):
    """Return native shoulder-relative speed, acceleration, forearm angular speed and elevation."""
    times = np.asarray(times, dtype=float)
    points = np.asarray(pose["xy"])
    quality = np.asarray(pose["quality"])
    height = np.asarray(pose["height"])
    n = len(times)
    if (
        times.ndim != 1
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or points.shape != (n, 2, 6, 2)
        or quality.shape != (n, 2, 6)
        or height.shape != (n, 2)
    ):
        raise ValueError("Expected aligned, increasing source timestamps and two native-frame arm tracks")
    signals = np.full((n, 2, 2, 4), np.nan)
    for side in (0, 1):
        for hand in (0, 1):
            indices = [hand, hand + 2, hand + 4]
            confidence = quality[:, side, indices].min(axis=1)
            valid = np.flatnonzero((confidence >= 0.5) & np.isfinite(height[:, side]))
            for run in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
                if len(run) < 5:
                    continue
                pos = gaussian_filter1d(points[run, side][:, indices], 0.8, axis=0, mode="nearest")
                shoulder, elbow, wrist = pos[:, 0], pos[:, 1], pos[:, 2]
                scale = np.maximum(16, median_filter(height[run, side], size=5, mode="nearest"))
                velocity = np.gradient(wrist - shoulder, times[run], axis=0)
                accel = np.gradient(velocity, times[run], axis=0)
                forearm = wrist - elbow
                unit = forearm / np.maximum(
                    np.linalg.norm(forearm, axis=1, keepdims=True), 0.06 * scale[:, None]
                )
                omega = np.linalg.norm(np.gradient(unit, times[run], axis=0), axis=1)
                elevation = (shoulder[:, 1] - wrist[:, 1]) / scale
                signals[run, side, hand] = np.column_stack(
                    (
                        np.linalg.norm(velocity, axis=1) / scale,
                        np.linalg.norm(accel, axis=1) / scale,
                        omega,
                        elevation,
                    )
                )
                signals[run[[0, -1]], side, hand] = np.nan
    speed, accel, omega, _ = np.moveaxis(signals, -1, 0)
    impulse = speed + 0.035 * accel + 0.08 * omega
    per_side = np.max(np.nan_to_num(impulse, nan=0), axis=2)
    scores = per_side.max(axis=1)
    interval = float(np.median(np.diff(times))) if n > 1 else 1.0
    peaks = find_peaks(scores, prominence=0.75, distance=max(1, round(0.18 / interval)))[0]
    return signals, per_side, scores, peaks


def _flanking_distance(times, xy, visible, view, frame, wrist, elbow, height, direction):
    before = direction < 0
    pos = (
        np.searchsorted(visible, frame, side="left") - 1
        if before
        else np.searchsorted(visible, frame, side="right")
    )
    if not 0 <= pos < len(visible):
        return np.nan
    anchor = visible[pos]
    if abs(times[anchor] - times[frame]) > 0.35:
        return np.nan
    lo, hi = np.searchsorted(times, [times[anchor] - 0.180001, times[anchor] + 0.180001])
    a, b = np.searchsorted(visible, [lo, hi])
    frames = visible[a : pos + 1] if before else visible[pos:b]
    frames = frames[abs(times[frames] - times[anchor]) <= 0.18]
    if len(frames) < 3 or np.max(np.diff(times[frames])) > 0.121:
        return np.nan
    if not np.all(view[min(frame, frames[0]) : max(frame, frames[-1]) + 1]):
        return np.nan
    dt = times[frames] - times[frame]
    fit = np.column_stack((np.ones(len(dt)), dt))
    projected, velocity = np.linalg.lstsq(fit, xy[frames], rcond=None)[0]
    residual = np.linalg.norm(xy[frames] - projected - dt[:, None] * velocity, axis=1)
    if np.linalg.norm(velocity) < height or np.median(residual) > 0.12 * height:
        return np.nan
    extension = 1.5 * (wrist - elbow)
    fraction = np.clip((projected - wrist) @ extension / max(extension @ extension, 1.0), 0.0, 1.0)
    return float(np.linalg.norm(projected - wrist - fraction * extension) / height)


def flight_evidence(times, raw_xy, main_view, pose, signals, sides, peaks):
    """Measure source gap duration and flight-to-forearm distance at wrist impulses."""
    t = np.asarray(times, dtype=float)
    xy = np.asarray(raw_xy, dtype=float)
    view = np.asarray(main_view, dtype=bool)
    if xy.shape != (len(t), 2) or view.shape != (len(t),):
        raise ValueError("Expected aligned unfilled shuttle observations and a source view mask")
    visible = np.flatnonzero(np.isfinite(xy).all(axis=1) & view)
    gaps = np.zeros(len(t))
    for left, right in zip(visible[:-1], visible[1:]):
        if right - left > 1 and view[left : right + 1].all():
            gaps[left + 1 : right] = t[right] - t[left]
    distances = np.full((len(t), 2), np.nan)
    for frame in peaks:
        side = np.argmax(sides[frame])
        detail = signals[frame, side]
        motion = detail[:, 0] + 0.035 * detail[:, 1] + 0.08 * detail[:, 2]
        hand = np.argmax(np.nan_to_num(motion, nan=-1))
        elbow, wrist = pose["xy"][frame, side, [2 + hand, 4 + hand]]
        height = pose["height"][frame, side]
        if np.isfinite(height):
            distances[frame] = [
                _flanking_distance(t, xy, visible, view, frame, wrist, elbow, height, d) for d in (-1, 1)
            ]
    return gaps, distances


def supported_peaks(peaks, gaps, sides, distances, *, min_gap_s=0.25, min_impulse=3.0, max_distance=0.5):
    """Require motion in an observed tracking gap and support from at least one flight leg."""
    distance = np.nan_to_num(distances[peaks], nan=np.inf).min(axis=1)
    return peaks[
        (gaps[peaks] >= min_gap_s) & (sides[peaks].max(axis=1) >= min_impulse) & (distance <= max_distance)
    ]


def separated_additions(times, baseline_frames, candidate_frames, priority):
    """Keep automatic source events fixed, then add the strongest separated candidates."""
    retained = list(baseline_frames)
    additions = []
    for index in np.argsort(-np.asarray(priority), kind="stable"):
        frame = int(candidate_frames[index])
        if all(abs(times[frame] - times[other]) >= 0.20 for other in retained):
            retained.append(frame)
            additions.append(frame)
    return sorted(additions)


def rescue_events(times_s, raw_xy, main_view, pose, events, *, network_hit_scores=None):
    """Add contacts on native frames; score is 1/(1 + distance in body heights).

    Existing model scores are preserved. For a wrist proposal the network's own
    contact probability is recorded separately when given the per-frame hit head.
    """
    times = np.asarray(times_s, dtype=float)
    pose_clock = np.asarray(pose["times"], dtype=float)
    if pose_clock.shape != times.shape or not np.allclose(pose_clock, times, atol=0.001, rtol=0):
        raise ValueError("Pose frames and shuttle detections are on different source clocks")
    events = list(events)
    if any(not isinstance(e["frame"], (int, np.integer)) for e in events):
        raise ValueError("Expected integer source frame indices")
    base_frames = np.asarray([e["frame"] for e in events], dtype=int)
    base_times = np.asarray([e["time_s"] for e in events], dtype=float)
    if (
        np.any(np.diff(base_frames) <= 0)
        or np.any(base_frames < 0)
        or np.any(base_frames >= len(times))
        or not np.allclose(base_times, times[base_frames], atol=0.001, rtol=0)
    ):
        raise ValueError("Expected ordered, distinct baseline events on native source frames")
    if network_hit_scores is not None:
        network_hit_scores = np.asarray(network_hit_scores, dtype=float)
        if (
            network_hit_scores.shape != times.shape
            or not np.isfinite(network_hit_scores).all()
            or np.any((network_hit_scores < 0) | (network_hit_scores > 1))
        ):
            raise ValueError("Expected a per-frame network contact probability in [0,1]")
    signals, sides, _, peaks = wrist_motion(times, pose)
    gaps, distances = flight_evidence(times, raw_xy, main_view, pose, signals, sides, peaks)
    selected = supported_peaks(peaks, gaps, sides, distances)
    additions = separated_additions(
        times, [e["frame"] for e in events], selected, sides[selected].max(axis=1)
    )
    supplemented = list(events)
    for frame in additions:
        distance = float(np.nanmin(distances[frame]))
        side = int(np.argmax(sides[frame]))
        event = dict(
            frame=frame,
            time_s=float(times[frame]),
            peak_frame=frame,
            peak_time_s=float(times[frame]),
            source="wrist_flight",
            score=1 / (1 + distance),
            score_kind="inverse_normalized_flight_distance",
            player_side=("far", "near")[side],
            wrist_impulse=float(sides[frame, side]),
            tracking_gap_s=float(gaps[frame]),
            flight_distance_body_heights=distance,
        )
        if network_hit_scores is not None:
            event["network_hit_probability"] = float(network_hit_scores[frame])
        supplemented.append(event)
    return sorted(supplemented, key=lambda e: e["frame"])
