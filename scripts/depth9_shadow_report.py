"""Separate shadow candidate availability from unverified metric foot accuracy."""
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json

import cv2
from matplotlib.figure import Figure
import numpy as np

from badminton.camera import Camera
from badminton.depth9_shadow import candidates, conditional_height_interval, floor_points
from badminton.reconstruct import ROOT, write_json
from scripts.depth2_evaluate import source_digest


OUT = ROOT/"results/depth9/shadow"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def net_distance(camera, candidate):
    y = np.linspace(-3.05, 3.05, 100)
    xyz = np.column_stack((np.zeros_like(y), y, 1.524+.026*(y/3.05)**2))
    uv = camera.project(xyz)
    x, y, w, h = candidate["bbox_xywh"]
    distance = np.maximum(np.array([x, y])-uv, 0)+np.maximum(uv-np.array([x+w, y+h]), 0)
    return float(np.linalg.norm(distance, axis=1).min())


def main():
    variants = {name:read(OUT/path/"development.json") for name, path in (("initial", ""), ("white_guard", "refined"))}
    probes = {name:read(OUT/path/"handoff-probe.json") for name, path in (("initial", ""), ("white_guard", "refined"))}
    summaries, exports = [], []
    for name, data in variants.items():
        for source, digest in data["source_hashes"].items():
            assert source_digest(ROOT/source) == digest
        hits, frames = [], []
        for clip in data["clips"]:
            camera = Camera.from_dict(clip["camera"])
            for hit in clip["contacts"]:
                centre = next(x for x in hit["windows"] if x["offset"] == 0)
                hits.append(centre)
                frames.extend(hit["windows"])
                expanded = []
                for candidate in centre["candidates"]:
                    record = deepcopy(candidate)
                    record["distance_to_projected_net_tape_px"] = net_distance(camera, candidate)
                    record["near_net_tape_ambiguous"] = bool(record["distance_to_projected_net_tape_px"] < 8)
                    record["allowance_sensitivity"] = []
                    base = np.array(candidate["candidate_foot_ground_envelope_xy_m"])
                    old = data["config"]["ground_centroid_to_foot_radius_m"]
                    for allowance in (.3, .6, .8):
                        box = base+np.array([[old-allowance]*2, [allowance-old]*2])
                        shifted = dict(candidate, candidate_foot_ground_envelope_xy_m=box.tolist())
                        record["allowance_sensitivity"].append(dict(centroid_to_foot_allowance_m=allowance,
                            candidate_foot_ground_envelope_xy_m=box.tolist(),
                            conditional_bbox_height=conditional_height_interval(camera, centre["search_foot_pixel"], shifted)))
                    expanded.append(record)
                exports.append(dict(variant=name, tag=clip["tag"], frame=hit["frame"], side=hit["side"],
                    status="candidate_only" if expanded else centre["status"], candidates=expanded,
                    search_foot_pixel=centre.get("search_foot_pixel"),
                    automatically_approved_contact_constraint=False))
        first = [r["candidates"][0] for r in hits if r["candidates"]]
        active = [r for r in exports if r["variant"] == name and r["candidates"]]
        control = [c for r in hits for c in r.get("shifted_search_controls", [])]
        summaries.append(dict(variant=name, designated_hit_windows=len(hits), centre_frames_with_candidate=len(first),
            centre_frames_with_multiple_candidates=sum(len(r["candidates"]) > 1 for r in hits),
            evaluated_frames=len(frames), frames_with_candidate=sum(bool(r["candidates"]) for r in frames),
            missing_search_hints=sum(r["status"] == "missing_search_hint" for r in frames),
            no_motion_control_nonempty=sum(r.get("background_identity_control_candidates", 0) > 0 for r in hits),
            shifted_search_regions=len(control), shifted_search_regions_nonempty=sum(r["count"] > 0 for r in control),
            median_proxy_to_candidate_shift_m=float(np.median([r["foot_proxy_to_shadow_centroid_distance_m"] for r in first])),
            first_candidates_near_projected_net=sum(r["candidates"][0]["near_net_tape_ambiguous"] for r in active),
            approved_contact_constraints=0,
            median_ground_envelope_width_xy_m=np.median([np.diff(r["candidate_foot_ground_envelope_xy_m"], axis=0)[0] for r in first], axis=0).tolist()))
    # Basic implementation checks: known-plane round trip and chromatic rejection.
    camera = Camera.from_dict(variants["initial"]["clips"][0]["camera"])
    xyz = np.array([[-4, -.5, 0], [0, 0, 0], [6, 1, 0]], float)
    geometry_error = float(abs(floor_points(camera, camera.project(xyz))-xyz[:, :2]).max())
    assert geometry_error < 1e-10
    width, height = camera.image_size
    hsv = np.zeros((height, width, 3), np.uint8)+[80, 140, 180]
    hsv = hsv.astype(np.uint8)
    background = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    pixel = camera.project(xyz[:1])[0]
    x, y = np.rint(pixel).astype(int)
    changed = hsv.copy()
    changed[y-4:y+5, x-12:x+13, 2] = 140
    frame = cv2.cvtColor(changed, cv2.COLOR_HSV2BGR)
    cfg = variants["initial"]["config"]
    yes = candidates(frame, background, camera, pixel, 100., cfg)
    changed[y-4:y+5, x-12:x+13, 0] = 120
    no = candidates(cv2.cvtColor(changed, cv2.COLOR_HSV2BGR), background, camera, pixel, 100., cfg)
    assert len(yes["candidates"]) == 1 and not no["candidates"]
    fig = Figure(figsize=(10, 5), layout="constrained")
    axes = fig.subplots(1, 2)
    video = ROOT/probes["initial"]["video"]
    assert sha256(video.read_bytes()).hexdigest() == probes["initial"]["video_sha256"]
    cap = cv2.VideoCapture(str(video))
    probe_comparisons = []
    for axis, frame in zip(axes, (413, 427)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        assert ok
        row = next(r for r in probes["initial"]["rows"] if r["frame"] == frame and r["crop"] == "pipeline_main")
        box = np.array(row["detection"]["box"])
        foot = np.array(row["shadow"]["search_foot_pixel"])
        points = [foot]
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axis.plot(box[[0, 2, 2, 0, 0]], box[[1, 1, 3, 3, 1]], color="magenta", label="Automatic person box")
        axis.scatter(*foot, c="magenta", marker="+", s=80)
        record = dict(frame=frame, detector_ground_xy_m=row["detector_ground_xy_m"],
            detector_box_bottom_uv=foot.tolist(), existing_geometric_gate_side=row["detection"]["current_pipeline_geometric_gate_side"],
            actual_foot_truth_available=False, candidates=[])
        for name, color in (("initial", "orange"), ("white_guard", "cyan")):
            record_i = next(r for r in probes[name]["rows"] if r["frame"] == frame and r["crop"] == "pipeline_main")
            candidate = record_i["shadow"]["candidates"][0]
            pixel = candidate["centroid_uv"]
            points.append(pixel)
            axis.scatter(*pixel, c=color, s=35, label=f"{name} centroid: x={candidate['shadow_ground_centroid_xy_m'][0]:.2f}m")
            record["candidates"].append(dict(variant=name, **candidate))
        corners = np.vstack((box[:2], box[2:], points))
        axis.set_xlim(corners[:, 0].min()-30, corners[:, 0].max()+30)
        axis.set_ylim(corners[:, 1].max()+35, corners[:, 1].min()-20)
        axis.set_title(f"Frame {frame}; box floor x={row['detector_ground_xy_m'][0]:.2f}m\nExisting gate: {'rejected' if record['existing_geometric_gate_side'] is None else 'accepted'}")
        axis.set(xlabel="Native image x (px)", ylabel="Native image y (px)")
        axis.legend(fontsize=7, loc="lower right")
        probe_comparisons.append(record)
    cap.release()
    fig.savefig(OUT/"handoff-claim-audit.png", dpi=180)
    files = [ROOT/"badminton/depth9_shadow.py", ROOT/"scripts/depth9_shadow_extract.py", ROOT/"scripts/depth9_shadow_report.py",
             ROOT/"configs/depth9/shadow.json", ROOT/"configs/depth9/shadow-refine.json",
             OUT/"development.json", OUT/"refined/development.json", OUT/"handoff-probe.json", OUT/"refined/handoff-probe.json",
             ROOT/"badminton/camera.py", ROOT/"badminton/video_players.py", ROOT/"badminton/video_court.py"]
    from badminton.video_players import WEIGHTS
    write_json(OUT/"assessment.json", dict(summary=summaries, probe_comparisons=probe_comparisons,
        candidate_exports=exports, numerical_checks=dict(ground_roundtrip_maximum_error_m=geometry_error,
            preserved_hue_dark_patch_candidates=len(yes["candidates"]), changed_hue_patch_candidates=len(no["candidates"])),
        interpretation="Candidate-only image measurements. No real foot 3D truth or validated lighting model. Neither centroid shifts nor conditional height envelopes establish reconstruction improvement. No default trajectory constraint is activated.",
        environment={name:version(name) for name in ("numpy", "torch", "torchvision", "opencv-python", "matplotlib")},
        detector_weights_sha256=sha256(WEIGHTS.read_bytes()).hexdigest(),
        source_hashes={str(p.relative_to(ROOT).as_posix()):source_digest(p) for p in files}))
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
