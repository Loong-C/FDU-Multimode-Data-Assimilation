"""Frozen five-way, rally-separated comparison on human-assisted broadcast inputs.

Run from the repository root with python -m scripts.stage65_broadcast.
Use --prepare-only for camera / source audits, without fitting a trajectory.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from badminton.camera import Camera
from badminton.flight import DEFAULT_DRAG
from badminton.observations import ContactWindow, StrokeObservations
from badminton.posterior import fit_map, flight_states
from badminton.real_shots import foot_proxy, indexed_csv, measure_camera, read_gray, read_json
from badminton.real_study import FOOT_SD, PIXEL_SD, Shot, net_check, write_table
from badminton.reconstruct import ROOT, write_json
from scripts.fetch_tracknetv3 import MATCH4
from scripts.inspect_stage3_view import ANCHORS, camera_change


LOCK = ROOT / "configs/stage65/broadcast.json"
OUT = ROOT / "results/stage65/broadcast"
RAW = ROOT / "data/raw/tracknetv3/Professional/match4"
STAGESIX = ROOT / "results/stage6"


def lock_digest(path):
    # Match a clean LF checkout regardless of platform BOM / CRLF policy.
    return sha256(path.read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest()


def protocol(supplement=False):
    config = json.loads(LOCK.read_text(encoding="utf-8-sig"))
    if supplement:
        extra = json.loads(LOCK.with_name("broadcast_supplement.json").read_text(encoding="utf-8-sig"))
        config.update(extra)
    return config


def selected_events(path, rally, offset):
    """Allowlist actual inputs; exclude hit/landing XY, height, loss reason and type."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if [int(r["roundscore_A"]), int(r["roundscore_B"])]
                == list(map(int, rally.split("_")[1:]))]
    if len({r["rally"] for r in rows}) != 1:
        raise ValueError(f"{rally}: ambiguous or missing source rally")
    events = []
    for i, row in enumerate(rows, 1):
        frame = int(float(row["frame_num"])) - offset
        if int(float(row["ball_round"])) != i or (events and events[-1]["frame"] >= frame):
            raise ValueError(f"{rally}: invalid original event order")
        events.append(dict(frame=frame, player=row["player"], player_x_px=row["player_location_x"],
                           player_y_px=row["player_location_y"]))
    return events


def calibrated_view(movie, n, fps, geometry, reference, original_camera):
    # Stage 6 estimates a single camera on one continuous view. Detect cuts from
    # the background (no ball labels), then verify the same camera after each cut.
    anchors = np.rint([next(p["pixel"] for p in geometry["landmarks"] if p["id"] == key)
                       for key in ANCHORS]).astype(int)
    cap = cv2.VideoCapture(str(movie))
    try:
        main_view = read_gray(cap, 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        flags = []
        for i in range(n):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Cannot read {movie} frame {i}")
            delta = camera_change(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), main_view, anchors)
            flags.append("scale" in delta and abs(delta["scale"]-1) <= .005 and delta["centre_translation_px"] <= 2.)
    finally:
        cap.release()
    first_cut = flags.index(False) if False in flags else n
    camera, audit = measure_camera(movie, dict(source_frames=n, end_frame_exclusive=first_cut), fps,
                                   geometry, reference, original_camera)
    later = audit.pop("outside_stable_interval")
    for i in range(first_cut, n):
        delta = later[str(i)]
        if flags[i] and ("scale" not in delta or abs(delta["scale"]-1) > .005 or delta["centre_translation_px"] > 2.):
            raise ValueError(f"Main camera not validated on return at {movie}, frame {i}")
    audit["other_view_frames"] = np.flatnonzero(~np.asarray(flags)).tolist()
    audit["main_view_frames_verified"] = sum(flags)
    return camera, audit


def source_shot(meta, camera, labels):
    """The native scheduled frame grid, including missing labels, shared by both cohorts."""
    first, last = meta["start_frame"], meta["end_frame_exclusive"]
    frame = np.arange(first, last)
    uv = np.full((len(frame), 2), np.nan)
    for j, fr in enumerate(frame):
        row = labels.get(fr)
        if row and int(row["Visibility"]) == 1:
            uv[j] = [int(row["X"]), int(row["Y"])]
    roles = np.where(np.isfinite(uv[:, 0]), np.where((frame-first)%4 == 2, "holdout", "fit"), "missing")
    return Shot(meta, camera, frame, (frame-first)/meta["fps"], uv, roles)


def historical_shots():
    """Rebuild Stage 6's released-pixel inputs from the pinned original native CSVs."""
    cam_data = read_json(STAGESIX/"cameras.json")["cameras"]
    cameras = {r:Camera.from_dict(c) for r,c in cam_data.items()}
    labels = {}
    for rally in cameras:
        source = RAW/"csv"/(rally+"_ball.csv")
        if sha256(source.read_bytes()).hexdigest() != MATCH4[rally][1]:
            raise ValueError(f"{rally}: unexpected historical ball CSV")
        labels[rally] = indexed_csv(source, "Frame")
    return [source_shot(meta, cameras[meta["rally_id"]], labels[meta["rally_id"]])
            for meta in read_json(STAGESIX/"shots.json")["shots"]]


def new_rallies(config):
    geometry = read_json(ROOT / "configs/stage3-fuzhou.json")
    original_camera = Camera.from_dict(read_json(ROOT / "results/stage3/camera.json"))
    cap = cv2.VideoCapture(str(ROOT / geometry["video"]))
    try:
        reference = read_gray(cap, geometry["calibration_frame"])
    finally:
        cap.release()
    shots, checks = [], {}
    for rally, settings in config["independent_rallies"].items():
        movie = RAW / "video" / (rally + ".mp4")
        ball = RAW / "csv" / (rally + "_ball.csv")
        if tuple(sha256(p.read_bytes()).hexdigest() for p in (movie, ball)) != MATCH4[rally]:
            raise ValueError(f"{rally}: unexpected source bytes")
        source = ROOT / f"data/raw/shuttleset/set{rally[0]}.csv"
        n, fps = settings["frames"], geometry["fps"]
        cam, audit = calibrated_view(movie, n, fps, geometry, reference, original_camera)
        checks[rally] = dict(camera=cam.to_dict(), audit=audit, shuttleset_sha256=sha256(source.read_bytes()).hexdigest())
        events = selected_events(source, rally, settings["source_frame_at_local_zero"])
        labels = indexed_csv(ball, "Frame")
        if any(int(labels.get(i, {}).get("Visibility", 0)) for i in audit["other_view_frames"]):
            raise ValueError("An observed centre requires another camera in the cutaway")
        if any(e["frame"] in audit["other_view_frames"] for e in events):
            raise ValueError("A contact proxy is in the cutaway")
        for i, event in enumerate(events):
            nxt = events[i+1] if i+1 < len(events) else None
            first, last = event["frame"], nxt["frame"] if nxt else n
            if not 0 <= first < last <= n:
                raise ValueError(f"{rally}: event falls outside the clip")
            _, player_xy = foot_proxy(event, cam)
            receiver_xy = foot_proxy(nxt, cam)[1] if nxt else None
            meta = dict(shot_id=f"{rally}_{i+1:02d}", rally_id=rally, shot_index=i+1,
                        start_frame=first, end_frame_exclusive=last, fps=fps, split="independent",
                        contact_uncertainty_frames=[settings["contact_radius_frames"]]*2,
                        player=event["player"], receiver=nxt["player"] if nxt else None,
                        player_xy_m=player_xy, receiver_xy_m=receiver_xy, open_terminal=nxt is None)
            shots.append(source_shot(meta, cam, labels))
    return shots, checks


def observations(shot):
    """Source PTS relative to this rally; cross-validation mask is supplied separately."""
    meta = shot.meta
    fps = meta["fps"]
    radii = meta["contact_uncertainty_frames"]
    source = "manual_ShuttleSet_rally_clock"
    start = ContactWindow.from_frames(meta["start_frame"]/fps, radii[0], fps, source)
    stop = None if meta.get("open_terminal") else ContactWindow.from_frames(
        meta["end_frame_exclusive"]/fps, radii[1], fps, source)
    return StrokeObservations(shot.frame/fps, shot.uv, start, stop, source="manual_TrackNet_centres")


def fit_variant(shot, name, config):
    obs = observations(shot)
    meta = shot.meta
    player, receiver = meta["player_xy_m"], meta["receiver_xy_m"]
    crossed = (receiver is not None and meta["player"] != meta["receiver"] and player[0]*receiver[0] < 0)
    return obs.fit_model(shot.camera, shot.role == "fit", player=player, receiver=receiver,
                         boundary=name in ("boundary", "combined", "combined_crossing"),
                         robust=name in ("robust", "combined", "combined_crossing"),
                         confirmed_crossing=name == "combined_crossing" and crossed,
                         fixed_k=config["k_m_inv"], sigma_px=config["pixel_sd"])


def run_shot(job):
    shot, config = job
    meta = shot.meta
    terminal = bool(meta.get("open_terminal"))
    cohort = "diagnostic" if meta["split"] == "test" else meta["split"]
    held = shot.role == "holdout"
    obs = observations(shot)
    free = obs.free_flight_mask()
    rows, predictions = [], []
    for name in config["variants"]:
        row = dict(shot_id=meta["shot_id"], rally_id=meta["rally_id"], split=cohort, variant=name,
                   open_terminal=terminal, first_frame=meta["start_frame"], stop_frame_exclusive=meta["end_frame_exclusive"],
                   n_frames=len(shot.frame), fit_available=int(np.sum(shot.role == "fit")),
                   boundary_fit_points=int(np.sum((shot.role == "fit") & ~free)),
                   holdout_points=int(held.sum()), missing_points=int(np.sum(shot.role == "missing")),
                   fit_used=0, status="failed", error="", scored_points=0, sse_px2=None,
                   holdout_rmse_px=None, physics_screen=None, net_clearance_m=None,
                   speed_m_s=None, start_z_m=None, endpoint_z_m=None, attempts=0)
        wall = perf_counter()
        try:
            model = fit_variant(shot, name, config)
            row["fit_used"] = int(model.fit_mask.sum())
            fit = fit_map(model, max_nfev=config["max_nfev"])
            theta, k = model.unpack(fit.x)
            states = flight_states(theta, shot.t, k)
            uv = shot.camera.project(states[:, :3])
            errs = (uv - shot.uv)**2
            if not np.isfinite(uv).all():
                raise ValueError("Nonfinite projected trajectory")
            sse = float(errs[held].sum())
            if terminal:
                flags = "terminal_no_next_contact"
                clearance = end_z = None
            else:
                physical = net_check(shot, theta, k)
                flags, clearance, end_z = (physical[key] for key in ("physics_screen","net_clearance_m","next_contact_z_m"))
            row.update(status="ok", attempts=len(fit.starts), scored_points=int(held.sum()),
                       sse_px2=sse, holdout_rmse_px=np.sqrt(sse/held.sum()) if held.any() else None,
                       physics_screen=flags, net_clearance_m=clearance, speed_m_s=np.linalg.norm(theta[3:]),
                       start_z_m=theta[2], endpoint_z_m=end_z)
            row.update({key: val for key, val in zip(("x0","y0","z0","vx0","vy0","vz0"), theta)})
            for j, fr in enumerate(shot.frame):
                predictions.append(dict(shot_id=meta["shot_id"], variant=name, frame=int(fr), role=shot.role[j],
                        in_likelihood=int(model.fit_mask[j]), free_flight=int(free[j]),
                        x_m=round(states[j,0],8), y_m=round(states[j,1],8), z_m=round(states[j,2],8),
                        u_hat=round(uv[j,0],7), v_hat=round(uv[j,1],7),
                        holdout_sse_px2=float(errs[j].sum()) if held[j] else None))
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            row["error"] = str(exc)
        row["elapsed_s"] = perf_counter()-wall
        rows.append(row)
    return rows, predictions


def summarize(rows):
    def aggregate(subset):
        scored = sum(r["scored_points"] for r in subset)
        expected = sum(r["holdout_points"] for r in subset)
        ok = [r for r in subset if r["status"] == "ok"]
        conditional = np.sqrt(sum(r["sse_px2"] for r in ok)/scored) if scored else None
        shots = [r["holdout_rmse_px"] for r in ok if r["holdout_rmse_px"] is not None]
        return dict(attempted_shots=len(subset), solver_failures=len(subset)-len(ok),
                    no_holdout_shots=sum(r["holdout_points"] == 0 for r in subset),
                    fit_used=sum(r["fit_used"] for r in ok), missing_points=sum(r["missing_points"] for r in subset),
                    scored_pixels=scored, target_pixels=expected, pooled_rmse_px=conditional if scored == expected else None,
                    available_prediction_rmse_px=conditional, available_shot_median_rmse_px=np.median(shots) if shots else None,
                    physics_pass=sum(r["physics_screen"] == "passes" for r in ok),
                    physics_applicable=sum(not r["open_terminal"] for r in subset),
                    total_fit_evaluate_s=sum(r["elapsed_s"] for r in subset))
    summary = {}
    for cohort in ("development", "diagnostic", "independent", "independent_between_contacts", "independent_terminal"):
        subset = [r for r in rows if r["split"] == cohort or (r["split"] == "independent" and
                  (cohort == "independent_terminal" and r["open_terminal"] or
                   cohort == "independent_between_contacts" and not r["open_terminal"]))]
        summary[cohort] = {name:aggregate([r for r in subset if r["variant"] == name])
                           for name in dict.fromkeys(r["variant"] for r in subset)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--supplement", action="store_true", help="evaluate the independently locked complete-view rally")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.out = args.out or (OUT.with_name("broadcast_supplement") if args.supplement else OUT)
    args.out.mkdir(parents=True, exist_ok=True)
    config = protocol(args.supplement)
    if (config["k_m_inv"], config["pixel_sd"], config["foot_proxy_sd_m"], config["soft_l1_scale"]) != (DEFAULT_DRAG, PIXEL_SD, FOOT_SD, 2.):
        raise ValueError("Model constants diverge from the frozen protocol")
    new, checks = new_rallies(config)
    write_json(args.out / "camera-checks.json", checks)
    shots = new if args.supplement else historical_shots() + new
    write_json(args.out / "events.json", [dict(shot_id=s.meta["shot_id"], start=vars(observations(s).start),
               stop=vars(observations(s).stop) if observations(s).stop else None,
               player_xy_m=s.meta["player_xy_m"], receiver_xy_m=s.meta["receiver_xy_m"],
               available_fit=int(sum(s.role == "fit")), available_holdout=int(sum(s.role == "holdout")),
               missing=int(sum(s.role == "missing"))) for s in shots])
    if args.prepare_only:
        return
    jobs = [(s, config) for s in shots]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outputs = list(pool.map(run_shot, jobs))
    rows = [r for block, _ in outputs for r in block]
    write_table(args.out / "shots.csv", rows)
    write_table(args.out / "predictions.csv", [r for _, block in outputs for r in block])
    write_json(args.out / "summary.json", {"protocol_sha256":lock_digest(LOCK),
               "supplement_sha256":lock_digest(LOCK.with_name("broadcast_supplement.json")) if args.supplement else None,
               "input_condition":config["source_condition"], "splits":summarize(rows)})
    from scripts.stage65_broadcast_figures import render
    render(args.out)


if __name__ == "__main__":
    main()
