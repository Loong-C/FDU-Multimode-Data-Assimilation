"""Freeze, run and evaluate known-return reconstruction on complete original rallies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import Camera
from badminton.depth2_broadcast_oblique import calibrate
from badminton.depth2_broadcast_pose import BodyContact
from badminton.depth_broadcast_passage import constrained_passages
from badminton.observations import ContactWindow
from badminton.rally import _initial_states, fit_rally, TerminalEvent
from badminton.reconstruct_rally import finite_values, from_bundle
from badminton.video_court import calibrate_video
from badminton.video_players import track_players
from badminton.video_rally import main_interval, read_shuttle
from scripts.depth2_broadcast_features import CFG, OUT, ROOT, WEIGHT, archive_hash, read_json, write_json
from scripts.depth2_broadcast_oblique import hashes as earlier_hashes, TARGET as DEV, record
from scripts.depth2_broadcast_recovery import ground_prefix, solve
from scripts.depth2_broadcast_recovery_data import record_pose
from scripts.depth2_broadcast_recovery_score import inspect_fit
from scripts.stage75_real_review import native_track
from scripts.stage7a_real_net import crossing

SPECFILE = ROOT / "configs/depth2/broadcast-passage.json"
SOURCES = ROOT / "configs/depth2/broadcast-passage-sources.json"
DEST = OUT / "passage"


def digest(path):
    path = Path(path)
    content = path.read_bytes()
    if path.suffix == ".json":
        content = content.replace(b"\r\n", b"\n")
    return sha256(content).hexdigest()


def normalized_hashes():
    names = [
        "configs/depth2/broadcast-passage.json",
        "scripts/depth2_broadcast_passage.py",
        "badminton/video_court.py",
        "badminton/video_players.py",
        "badminton/video_rally.py",
        "scripts/stage7a_real_net.py",
        "scripts/depth2_broadcast_recovery_score.py",
        "scripts/stage75_real_review.py",
        "scripts/depth_broadcast_features.py",
        "configs/depth-study/broadcast.json",
        "configs/depth2/acceptance.json",
        "badminton/observations.py",
        "badminton/inverse.py",
        "badminton/posterior.py",
        "badminton/reconstruct_rally.py",
        "badminton/flight.py",
        "badminton/court.py",
        "badminton/camera.py",
        "badminton/depth_broadcast.py",
    ]
    return dict(earlier_hashes(), **{n: archive_hash(ROOT / n) for n in names}, pose_weights=digest(WEIGHT))


def store(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8"
    )


def reviewed_source(item):
    movie = ROOT / item["video"]
    detector = ROOT / item["track_cache"]
    assert digest(movie) == item["video_sha256"]
    artifact = read_json(detector / "shuttle.json")
    assert artifact["cache_key"]["video_sha256"] == digest(movie)
    assert digest(detector / "shuttle.csv") == artifact["output_sha256"]["shuttle.csv"]
    clock, uv, _ = read_shuttle(detector / "shuttle.csv")
    assert len(clock) == item["decoded_frames"]
    court = calibrate_video(movie)
    if court.get("camera") is None:
        try:
            court = calibrate(movie)
        except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
            court = dict(camera=None, reason=str(error), stable_mask=[False] * len(clock))
    view = main_interval(court["stable_mask"])
    mask = view & (np.arange(len(clock)) % 4 != 2)
    uv[~mask] = np.nan
    contacts = []
    for c in item["contacts"]:
        a, b = c["range_inclusive"]
        contacts.append(asdict(ContactWindow(clock[c["frame"]], clock[a], clock[b], c["source"])))
    term = item["terminal"]
    a, b = term["range_inclusive"]
    end = asdict(
        TerminalEvent(
            term["kind"],
            clock[term["frame"]],
            term["source"],
            max(0.5 / item["fps"], (clock[b] - clock[a]) / 2),
        )
    )
    rows, phase = [], []
    if court["camera"] is not None:
        cam = Camera.from_dict(court["camera"])
        feet, _ = track_players(movie, cam, view)
        rows, phase = record_pose(movie, cam, view, mask, clock, uv, feet, contacts)
    return dict(
        camera=court["camera"],
        camera_failure=court.get("reason"),
        video_sha256=digest(movie),
        times_s=clock.tolist(),
        uv=finite_values(uv),
        fit_mask=mask.tolist(),
        view_mask=view.tolist(),
        terminal=end,
        variants=dict(original=dict(contacts=contacts, rows=rows, phase_costs=phase)),
    )


def warm(record):
    return SimpleNamespace(
        launches=np.array(record["launches"]),
        k=np.array(record["k_m_inv"]),
        contact_times_s=np.array(record["contact_times_s"]),
    )


def features(record, active, known, sides, margin):
    valid = np.isfinite(np.array(record["position_m"], float)).all(1) & active
    passed = []
    states = np.array(record["launches"])
    for j in known:
        net = record["net"][j]
        clear = (
            net["status"] == "above_net"
            and net["clearance_m"] >= margin - 1e-4
            and sides[j] * states[j, 0] >= -1e-4
            and sides[j] * states[j + 1, 0] <= 1e-4
        )
        passed.append(bool(clear))
    return valid, passed


def candidate(data, base, known, spec):
    if data["camera"] is None or not known:
        return dict(base, selected_start="unconstrained", passage_attempts=[])
    entry = data["variants"]["original"]
    rows, hits, clock = entry["rows"], entry["contacts"], np.array(data["times_s"])
    if len(set(known)) != len(known) or not all(0 <= j < len(hits) - 1 for j in known):
        raise ValueError("A normal return requires two distinct documented contacts")
    sides = [1 if r["side"] == 0 else -1 for r in rows]
    active = (clock >= hits[0]["time_s"] - 1e-7) & (clock <= data["terminal"]["time_s"] + 1e-7)
    margin = spec["hard_margin_m"]
    support, passed = features(base, active, known, sides, margin)
    if all(passed) and all(s == "ok" for s in base["segment_status"]):
        return dict(base, selected_start="physically_admissible_baseline", passage_attempts=[])
    bundle = dict(
        camera=data["camera"],
        times_s=clock,
        uv=data["uv"],
        fit_mask=data["fit_mask"],
        contacts=hits,
        terminal=data["terminal"],
        feet_xy_m=[r["foot_xy"] or [None, None] for r in rows],
        source="automatic pixels and body",
    )
    cam, obs, mask = from_bundle(bundle)
    if obs.terminal.kind == "ground":
        mask &= clock <= obs.terminal.time_s - 2 * obs.terminal.sigma_s + 1e-8
    body = BodyContact(cam, rows, "forearm_tip", CFG)
    constraint = constrained_passages(known, sides, margin)
    seed = warm(base)
    attempts = []
    pool = []
    for n, budget in enumerate(spec["slsqp_budgets"]):
        label = ["baseline_start", "continued_hard_fit", "independent_foot_start"][n]
        if n == 2:
            k = spec["fixed_drag_m_inv"]
            seed = SimpleNamespace(
                launches=_initial_states(cam, obs, np.zeros_like(mask), obs.terminal.time_s, k),
                contact_times_s=np.array([h["time_s"] for h in hits]),
                k=np.full(len(hits), k),
            )
        fit = fit_rally(
            cam,
            obs,
            mask,
            fixed_k=spec["fixed_drag_m_inv"],
            max_nfev=budget,
            warm_start=seed,
            constrained_solver=constraint,
            contact_evidence=body,
        )
        prefix = ground_prefix(fit, cam, obs, mask)
        seed = fit
        xyz, status = fit.predict(clock)
        net = [
            (
                crossing(fit.launches[j], fit.k[j], dt)
                if fit.segment_status[j] == "ok"
                else dict(status="unavailable")
            )
            for j, dt in enumerate(np.diff(fit.contact_times_s))
        ]
        out = dict(
            base,
            position_m=finite_values(xyz),
            frame_status=status.tolist(),
            launches=finite_values(fit.launches),
            contact_times_s=fit.contact_times_s.tolist(),
            k_m_inv=fit.k.tolist(),
            cost=float(fit.cost),
            terminal_kind=fit.terminal_kind,
            terminal_time_s=fit.terminal_time_s,
            selected_start=label,
            segment_status=fit.segment_status,
            net=net,
            training_frame_ids=np.flatnonzero(fit.fit_mask).tolist(),
            contact_ray_sd_m=finite_values(fit.contact_ray_sd_m),
        )
        valid, passed = features(out, active, known, sides, margin)
        attempts.append(
            dict(
                start=label,
                budget=budget,
                used=int(fit.nfev),
                message=fit.optimizer_message,
                passed=sum(passed),
                known=len(known),
                valid_frames=int(sum(valid)),
                lost_baseline_frames=int(sum(support & ~valid)),
                post_root_prefix=prefix,
                cost=float(fit.cost),
            )
        )
        pool.append(((sum(passed), sum(valid & support), sum(valid), -fit.cost), out))
        if all(passed) and all(s == "ok" for s in fit.segment_status) and not np.any(support & ~valid):
            break
    chosen = max(pool, key=lambda pair: pair[0])[1]
    return dict(chosen, passage_attempts=attempts)


def run_fit(job):
    path, known, dest = job
    data = read_json(path)
    with threadpool_limits(limits=1):
        base = solve(data, "original", "body")
        hard = candidate(data, base, known, read_json(SPECFILE))
    for arm, result in (("baseline", base), ("known_returns", hard)):
        entry = data["variants"]["original"]
        result.update(
            tag=path.stem,
            contacts=entry["contacts"],
            reviewed_terminal=data["terminal"],
            video_sha256=data["video_sha256"],
            normal_return_indices=known,
            feet_xy_m=[r["foot_xy"] or [None, None] for r in entry["rows"]],
        )
        store(dest / f"{path.stem}-{arm}.json", result)
    print(path.stem, hard["selected_start"], hard["segment_status"], flush=True)


def inspect(path, known, movie, fits):
    data = read_json(path)
    t = np.array(data["times_s"])
    truth = native_track(movie, len(t))
    contacts = data["variants"]["original"]["contacts"]
    active = (t >= contacts[0]["time_s"] - 1e-7) & (t <= data["terminal"]["time_s"] + 1e-7)
    panel = active & (np.arange(len(t)) % 4 == 2) & np.isfinite(truth).all(1)
    compared = {}
    for m, f in fits.items():
        assert not any(i % 4 == 2 for i in f.get("training_frame_ids", []))
        xy, audit = inspect_fit(f, t)
        available = np.isfinite(xy).all(1)
        assert not audit["below_floor"] and not audit.get("past_model_end", 0)
        compared[m] = dict(xy=xy, valid=available, audit=audit)
    b, h = compared["baseline"], compared["known_returns"]
    shared = panel & h["valid"] & b["valid"]
    scores = {}
    sides = [1 if row["side"] == 0 else -1 for row in data["variants"]["original"]["rows"]]
    for m, r in compared.items():
        e2 = np.sum((r["xy"] - truth) ** 2, axis=1)
        f = fits[m]
        certified = (
            features(f, active, known, sides, read_json(SPECFILE)["hard_margin_m"])[1]
            if data["camera"] is not None
            else [False] * len(known)
        )
        scores[m] = dict(
            active_valid=int(sum(active & r["valid"])),
            panel_valid=int(sum(panel & r["valid"])),
            common_sse=float(e2[shared].sum()),
            normal_above=sum(f["net"][j]["status"] == "above_net" for j in known),
            directed_with_margin=sum(certified),
            segments=f["segment_status"],
            numeric_audit=r["audit"],
        )
    bs, hs = scores["baseline"], scores["known_returns"]
    ratio = np.sqrt(hs["common_sse"] / bs["common_sse"]) if bs["common_sse"] > 0 else None
    checks = dict(
        coverage=hs["active_valid"] >= bs["active_valid"]
        and hs["panel_valid"] >= bs["panel_valid"]
        and hs["active_valid"] > 0
        and not np.any(active & b["valid"] & ~h["valid"]),
        pixel=bool(shared.any() and ratio is not None and ratio <= 1.1),
        passage=len(known) > 0 and hs["directed_with_margin"] == len(known),
    )
    return dict(
        tag=path.stem,
        frames=len(t),
        active=int(active.sum()),
        panel_n=int(panel.sum()),
        known=known,
        common=int(shared.sum()),
        lost_panel=int(sum(panel & b["valid"] & ~h["valid"])),
        new_panel=int(sum(panel & ~b["valid"] & h["valid"])),
        methods=scores,
        pixel_ratio=ratio,
        checks=checks,
        pass_all=all(checks.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "seal_inputs", "confirm", "score"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    spec = read_json(SPECFILE)
    lock = DEST / "selection.json"
    panel_lock = DEST / "panel.json"
    fits_dir = DEST / "fits"
    if args.phase == "development":
        jobs = []
        movies = {}
        for tag in spec["development"]:
            path = DEV / "inputs" / (tag + ".json")
            known = list(range(len(read_json(path)["variants"]["original"]["contacts"]) - 1))
            jobs.append((path, known, fits_dir))
            movies[tag] = ROOT / record(tag)[0]["video"]
    else:
        selected = read_json(lock)
        assert selected["hashes"] == normalized_hashes()
        source = read_json(SOURCES)
        jobs = []
        movies = {}
        manifest = {}
        for item in source["clips"]:
            tag = item["id"]
            path = DEST / "inputs" / (tag + ".json")
            if args.phase == "seal_inputs":
                store(path, reviewed_source(item))
            manifest[tag] = dict(
                input_sha256=digest(path),
                video_sha256=item["video_sha256"],
                normal_return_indices=item["normal_return_indices"],
                evaluation_csv_sha256=digest(ROOT / item["ball_csv"]),
            )
            jobs.append((path, item["normal_return_indices"], fits_dir))
            movies[tag] = ROOT / item["video"]
        if args.phase == "seal_inputs":
            write_json(
                panel_lock,
                dict(manifest=manifest, source_hash=archive_hash(SOURCES), selection_sha=digest(lock)),
            )
            return
        panel = read_json(panel_lock)
        assert panel == dict(
            manifest=manifest, source_hash=archive_hash(SOURCES), selection_sha=digest(lock)
        )
    if args.phase != "score":
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_fit, jobs))
    if args.phase == "confirm":
        files = {
            p.name: digest(p)
            for path, _, _ in jobs
            for p in [fits_dir / f"{path.stem}-{arm}.json" for arm in ("baseline", "known_returns")]
        }
        write_json(DEST / "predictions.json", dict(panel_sha=digest(panel_lock), files=files))
        return
    if args.phase == "score":
        pred = read_json(DEST / "predictions.json")
        assert pred["panel_sha"] == digest(panel_lock)
        assert all(digest(fits_dir / p) == h for p, h in pred["files"].items())
    scores = []
    for path, known, _ in jobs:
        fits = {m: read_json(fits_dir / f"{path.stem}-{m}.json") for m in ("baseline", "known_returns")}
        scores.append(inspect(path, known, movies[path.stem], fits))
    if args.phase == "development":
        write_json(DEST / "development.json", scores)
        write_json(
            lock,
            dict(
                hashes=normalized_hashes(),
                development=spec["development"],
                scores_sha=digest(DEST / "development.json"),
                spec=spec,
            ),
        )
    else:
        write_json(
            DEST / "confirmation.json", dict(predictions_sha=digest(DEST / "predictions.json"), rows=scores)
        )


if __name__ == "__main__":
    main()
