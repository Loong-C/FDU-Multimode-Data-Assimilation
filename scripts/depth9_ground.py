"""Extract terminal RGB evidence on the two permitted Fuzhou development clips."""
import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import Camera
from badminton.depth2_cases import ROOT
from badminton.depth9_ground import foreground_candidates, ground_anchor, impact_fit, incoming_gate, persistent_clusters
from badminton.reconstruct import write_json
from scripts.depth2_broadcast_features import events, source
from scripts.depth2_evaluate import read, source_digest


OUT = ROOT/"results/depth9/ground"
CONFIG = ROOT/"configs/depth9/ground.json"


def frame_at(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    success, image = cap.read()
    if not success:
        raise RuntimeError(f"Cannot decode source frame {index}")
    return image


def one_clip(tag, config, *, guide_offset_px=(0., 0.), run_controls=True, save_images=True):
    auto, archive, cache, video = source(tag)
    times = np.array(auto["times_s"])
    uv = np.array(auto["uv"], float)+np.array(guide_offset_px)
    _, terminal, _ = events(tag, times)
    camera = Camera.from_dict(auto["camera"])
    training = np.array(auto["fit_mask"], bool)&np.array(auto["view_mask"], bool)
    acquisition = np.array(auto["view_mask"], bool)&(np.arange(len(times))%4 != 2)
    assert not np.any(training & (np.arange(len(times))%4 == 2))
    upper = terminal["time_s"]-config["background_end_margin_s"]
    eligible = np.flatnonzero(acquisition & (times < upper))
    background_frames = eligible[np.unique(np.linspace(0, len(eligible)-1, min(config["background_samples"], len(eligible))).astype(int))]
    cap = cv2.VideoCapture(str(video))
    try:
        background = np.median(np.stack([frame_at(cap, f) for f in background_frames]), axis=0).astype(np.uint8)
        if save_images:
            cv2.imwrite(str(OUT/(tag+"-background.jpg")), background)
        active = acquisition & (times >= terminal["time_s"]-config["preterminal_s"]) & (times <= terminal["time_s"]+config["postterminal_s"])
        decoded = {int(i):frame_at(cap, i) for i in np.flatnonzero(active)}
    finally:
        cap.release()
    variants = []
    gate_debug = None
    actual_rows = None
    for shift in [[0, 0], *(config["negative_control_roi_shifts_px"] if run_controls else [])]:
        observations = uv+np.array(shift)
        gate = incoming_gate(times, observations, training, terminal, config, background.shape[:2])
        if gate is None:
            variants.append(dict(shift_px=shift, status="rejected", reason="missing_incoming_guide"))
            continue
        rows = []
        for index, image in decoded.items():
            candidates, _ = foreground_candidates(image, background, gate["mask"], config)
            rows.append(dict(frame=index, time_s=float(times[index]), points=candidates))
        clusters = persistent_clusters(rows, terminal, config)
        impact = impact_fit(rows, times, observations, training, terminal, config)
        anchor = ground_anchor(camera, impact, terminal, config)
        if shift != [0, 0]:
            # Controls exercise the full extraction, but must never enter fitting.
            anchor = None
        variants.append(dict(shift_px=shift, status="processed", guide={k:v for k, v in gate.items() if k != "mask"},
            rows=rows, persistent_clusters=clusters, impact=impact, anchor=anchor,
            actual_terminal_kind=terminal["kind"], delivery_reason="not_ground_termination" if terminal["kind"] != "ground" else impact["status"]))
        if shift == [0, 0]:
            actual_rows = rows
            gate_debug = gate
    record = dict(tag=tag, terminal=terminal, source_video=str(video.relative_to(ROOT)).replace("\\", "/"),
        video_sha256=sha256(video.read_bytes()).hexdigest(), archive_sha256=source_digest(archive),
        camera=auto["camera"], background_frames=background_frames.tolist(),
        eligible_RGB_frames=np.flatnonzero(active).tolist(), variants=variants,
        background_note="Calibration cache stores camera and diagnostics but no median image. Reconstructed a preterminal temporal median from 25 eligible native frames; no new calibration was fitted.",
        input_note=config["input_policy"], guide_offset_px=list(guide_offset_px))
    if actual_rows and save_images:
        main = variants[0]
        selected_frames = np.linspace(0, len(decoded)-1, 6).astype(int)
        ids = list(decoded)
        panels = []
        for position in selected_frames:
            index = ids[position]
            image = decoded[index].copy()
            contour, _ = cv2.findContours(gate_debug["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contour, -1, (255, 170, 0), 1)
            for point in next(r for r in actual_rows if r["frame"] == index)["points"]:
                cv2.circle(image, tuple(np.rint(point["uv"]).astype(int)), 4, (0, 255, 255), 1)
            if "uv" in main["impact"]:
                cv2.drawMarker(image, tuple(np.rint(main["impact"]["uv"]).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 15, 2)
            for cluster in main["persistent_clusters"]:
                if cluster["accepted_as_persistent_foreground"]:
                    cv2.circle(image, tuple(np.rint(cluster["uv"]).astype(int)), 8, (0, 255, 0), 1)
            cv2.putText(image, f"frame {index}: {terminal['kind']}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2)
            panels.append(cv2.resize(image, (640, 360)))
        overview = np.concatenate([np.concatenate(panels[:3], axis=1), np.concatenate(panels[3:], axis=1)], axis=0)
        cv2.imwrite(str(OUT/(tag+"-overlay.jpg")), overview)
        center = np.array(main["guide"]["predicted_impact_uv"])
        x0, y0 = np.maximum(0, np.rint(center-[80, 80]).astype(int))
        x1, y1 = np.minimum(background.shape[1::-1], np.rint(center+[120, 120]).astype(int))
        patches = []
        for index in ids:
            patch = decoded[index][y0:y1, x0:x1].copy()
            if patch.size:
                cv2.putText(patch, str(index), (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
                patches.append(cv2.resize(patch, (240, 240)))
        while len(patches)%6:
            patches.append(np.zeros_like(patches[0]))
        contact_sheet = np.concatenate([np.concatenate(patches[i:i+6], axis=1) for i in range(0, len(patches), 6)], axis=0)
        cv2.imwrite(str(OUT/(tag+"-native-crops.jpg")), contact_sheet)
    return record


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output.resolve()
    assert OUT.is_relative_to(ROOT/"results/depth9/ground")
    config = read(args.config)
    parent = config.get("parent")
    if parent:
        config = {**read(ROOT/parent), **config}
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    with threadpool_limits(limits=1):
        for tag in config["development"]:
            result = one_clip(tag, config)
            write_json(OUT/(tag+".json"), result)
            results.append(dict(tag=tag, terminal=result["terminal"],
                variants=[dict(shift_px=v["shift_px"], persistent_count=sum(r["accepted_as_persistent_foreground"] for r in v.get("persistent_clusters", [])),
                    impact=v.get("impact"), anchor=v.get("anchor")) for v in result["variants"]]))
            print(tag, [(v["shift_px"], v["persistent_count"], v["impact"]["status"], bool(v["anchor"]))
                        for v in results[-1]["variants"]], flush=True)
    files = [str(args.config.resolve().relative_to(ROOT)).replace("\\", "/"), "badminton/depth9_ground.py", "scripts/depth9_ground.py",
             "scripts/depth2_broadcast_features.py", "badminton/video_court.py"]
    if parent:
        files.append(parent)
    write_json(OUT/"summary.json", dict(config=config, clips=results, source_hashes={s:source_digest(ROOT/s) for s in files}))


if __name__ == "__main__":
    main()
