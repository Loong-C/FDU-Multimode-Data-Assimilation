"""Native-video pilot of white-line background fits and full ROI recentering probes."""
from collections import Counter, deque
from hashlib import sha256

import cv2
from matplotlib.figure import Figure
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import Camera
from badminton.depth2_cases import ROOT
from badminton.depth9_rgb import line_distance, streak_center
from badminton.reconstruct import write_json
from badminton.video_rally import read_shuttle
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_broadcast_features import OUT as OLD, source
from scripts.depth2_broadcast_rgb import centre
from scripts.depth2_evaluate import read, source_digest


CONFIG = ROOT/"configs/depth9/rgb.json"
OUT = ROOT/"results/depth9/rgb"


def extract(tag, cfg):
    auto, archive, cache, movie = source(tag)
    feature = read(OLD/"features"/f"{tag}.json")
    times, original, _ = read_shuttle(cache/"shuttle/shuttle.csv")
    np.testing.assert_allclose(times, auto["times_s"], atol=1e-7)
    camera = Camera.from_dict(auto["camera"])
    native = np.array(auto["view_mask"], bool)
    use = np.flatnonzero(native)
    sample = np.unique(np.rint(np.linspace(0, len(use)-1, cfg["background_frames"])).astype(int))
    cap = cv2.VideoCapture(str(movie))
    context = []
    try:
        for i in use[sample]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Missing background source frame")
            context.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    background = np.median(np.stack(context), axis=0).astype(np.uint8)
    distance = line_distance(camera, background.shape)
    offsets = [[0., 0.]]+[[float(sign*amp if axis == 0 else 0), float(sign*amp if axis == 1 else 0)]
        for amp in cfg["offsets_px"] for sign in (-1, 1) for axis in (0, 1)]
    names = ["raw", "old_rgb_half"]+[f"streak_{weight:g}" for weight in cfg["weights"]]
    output = np.broadcast_to(original, (len(names), len(offsets), *original.shape)).copy()
    for j, shift in enumerate(offsets):
        output[:, j] += shift
    statuses, examples = [], []
    train = np.array(auto["fit_mask"], bool)&native&np.isfinite(original).all(axis=1)
    cap = cv2.VideoCapture(str(movie))
    window = deque(maxlen=7)
    with threadpool_limits(limits=1):
        try:
            for j in range(len(times)):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Incomplete registered video")
                window.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                i = j-3
                if len(window) != 7 or not native[i] or not np.isfinite(original[i]).all():
                    continue
                before = np.flatnonzero(train & (np.arange(len(times)) < i))[-1:]
                after = np.flatnonzero(train & (np.arange(len(times)) > i))[:1]
                direction = original[after[0]]-original[before[0]] if len(before) and len(after) else np.array([1., 0.])
                for k, shift in enumerate(offsets):
                    raw = original[i]+shift
                    moving = centre(window, raw)
                    half = raw if moving is None else .5*(raw+moving)
                    output[1:, k, i] = half
                    ix, iy = np.rint(raw).astype(int)
                    nearby = 0 <= iy < len(distance) and 0 <= ix < distance.shape[1] and distance[iy, ix] <= cfg["near_line_px"]
                    if not nearby:
                        continue
                    point, info = streak_center(window[3], background, raw, raw if moving is None else moving, direction, cfg)
                    if k == 0:
                        statuses.append(dict(frame=i, line_distance_px=float(distance[iy, ix]), **info))
                    if point is not None:
                        for m, weight in enumerate(cfg["weights"], start=2):
                            output[m, k, i] = (1-weight)*half+weight*point
                    if k == 0 and len(examples) < 12:
                        radius = 18
                        x, y = np.rint(raw).astype(int)
                        if radius <= x < background.shape[1]-radius and radius <= y < background.shape[0]-radius:
                            examples.append(dict(frame=i, crop=window[3][y-radius:y+radius+1, x-radius:x+radius+1].copy(),
                                offset=np.array([x-radius, y-radius]), raw=raw, old=half,
                                candidate=point, reason=info["reason"]))
        finally:
            cap.release()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT/f"{tag}.npz", prediction_uv=output, method=np.array(names), offsets_px=offsets,
                        times_s=times, training_mask=train, background=background)
    # Manual image centers are first accessed here, only for scoring/illustration.
    reference, _ = inputs_for_score(tag, feature)
    active = native&(times >= feature["contacts"][0]["time_s"]-1e-7)&(times <= feature["terminal"]["time_s"]+1e-7)
    panel = active&(np.arange(len(times))%4 == 2)&np.isfinite(reference).all(axis=1)
    common = panel&np.isfinite(original).all(axis=1)
    xy = np.rint(np.nan_to_num(original)).astype(int)
    xy[:, 0] = np.clip(xy[:, 0], 0, distance.shape[1]-1)
    xy[:, 1] = np.clip(xy[:, 1], 0, distance.shape[0]-1)
    near = distance[xy[:, 1], xy[:, 0]] <= cfg["near_line_px"]
    scores, shifts = [], []
    for m, name in enumerate(names):
        for subset, mask in (("all_common", common), ("near_line_common", common&near)):
            error = np.linalg.norm(output[m, 0, mask]-reference[mask], axis=1)
            scores.append(dict(tag=tag, method=name, subset=subset, available=int(mask.sum()), planned=int(panel.sum()),
                sse=float(np.sum(error**2)), p90_px=float(np.quantile(error, .9)) if len(error) else None,
                maximum_error_px=float(error.max()) if len(error) else None))
        for k, shift in enumerate(offsets[1:], start=1):
            good = train&active&np.isfinite(output[m, k]).all(axis=1)&np.isfinite(output[m, 0]).all(axis=1)
            delta = np.linalg.norm(output[m, k, good]-output[m, 0, good], axis=1)
            shifts.append(dict(tag=tag, method=name, input_offset_px=shift, paired=int(good.sum()),
                output_rms_px=float(np.sqrt(np.mean(delta**2))), output_p90_px=float(np.quantile(delta, .9)),
                maximum_output_change_px=float(delta.max())))
    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(3, 4).ravel()
    for ax, item in zip(axes, examples):
        ax.imshow(item["crop"], cmap="gray", vmin=0, vmax=255)
        for key, color, marker in (("raw", "red", "x"), ("old", "cyan", "+"), ("candidate", "lime", "o")):
            if item[key] is not None:
                u, v = item[key]-item["offset"]
                ax.scatter([u], [v], c=color, marker=marker, s=45, facecolors="none" if marker == "o" else color)
        ax.set_title(f"Frame {item['frame']}: {item['reason']}", fontsize=8)
        ax.axis("off")
    for ax in axes[len(examples):]:
        ax.axis("off")
    fig.suptitle("First 12 eligible image crops: raw red, prior RGB cyan, accepted streak green")
    fig.savefig(OUT/f"{tag}-crops.png", dpi=150)
    return dict(tag=tag, scores=scores, perturbations=shifts, statuses=statuses,
        status_counts=dict(Counter(x["reason"] for x in statuses)), video_sha256=sha256(movie.read_bytes()).hexdigest(),
        background_frames=use[sample].tolist(), original_panel=int(panel.sum()), common_centers=int(common.sum()),
        source_archive_sha256=source_digest(archive))


def main():
    cfg = read(CONFIG)
    rows = []
    for tag in cfg["development"]:
        row = extract(tag, cfg)
        rows.append(row)
        print(tag, row["status_counts"], flush=True)
    files = ["configs/depth9/rgb.json", "scripts/depth9_rgb.py", "badminton/depth9_rgb.py", "scripts/depth2_broadcast_rgb.py"]
    write_json(OUT/"pilot.json", dict(config=cfg, rows=rows,
        source_hashes={s:source_digest(ROOT/s) for s in files},
        scope="Image-remeasurement development study only; no metric truth or 1.2 px guarantee, no trajectory-stability claim."))


if __name__ == "__main__":
    main()
