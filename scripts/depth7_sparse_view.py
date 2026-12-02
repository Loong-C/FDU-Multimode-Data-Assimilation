"""How many sparse second-camera observations stabilize a three-flight rally?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import look_at_camera
from badminton.depth2_cases import ROOT, create_case, reference_motion
from badminton.depth7_sparse_view import SparseView, choose_times, fit_sparse
from badminton.posterior import flight_states
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator, read, source_digest


CONFIG = ROOT / "configs/depth7/sparse-view.json"
OUT = ROOT / "results/depth7/sparse-view"


def metrics(prediction, case):
    truth = case.true_states[:, :3]
    valid = np.isfinite(prediction).all(axis=1)
    diff = prediction - truth
    ray = truth - case.true_camera.center
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    short = valid & (case.owner == 1)
    return dict(available=int(valid.sum()), planned=len(valid),
                xyz_sse=float(np.sum(diff[valid]**2)),
                los_sse=float(np.sum(np.sum(diff[valid]*ray[valid], axis=1)**2)),
                short_available=int(short.sum()), short_planned=int(np.sum(case.owner == 1)),
                short_los_sse=float(np.sum(np.sum(diff[short]*ray[short], axis=1)**2)),
                prediction_m=prediction.tolist())


def measure(case, camera, times, offset, noise):
    """Truth is accessed only here to generate additional noisy measurements."""
    actual = np.asarray(times) + offset
    owner = np.searchsorted(case.true_contact_times, actual, side="right") - 1
    xyz = np.empty((len(times), 3))
    for j in range(len(case.true_launches)):
        use = owner == j
        if use.any():
            dt = actual[use] - case.true_contact_times[j]
            xyz[use] = reference_motion(case.true_launches[j], float(dt.max())+.001,
                                        case.true_drag[j])(dt)[:3].T
    uv = camera.project(xyz) + noise
    visible = np.all((uv >= 0) & (uv < camera.image_size), axis=1)
    return uv, visible


def one_job(job):
    seed, scenario = job
    config = read(CONFIG)
    case = create_case(seed, scenario)
    c = config["second_camera"]
    cam = look_at_camera(c["center_m"], c["target_m"], c["focal_px"], c["image_size"])
    blank = SparseView(cam, np.zeros(0), np.zeros((0, 2)))
    all_designs = {}
    def design(p, likelihood, x, weights):
        for sd in config["clock_sd_s"]:
            all_designs[sd] = choose_times(p, likelihood, x, weights, case.score_time,
                                          cam, sd, max(config["packet_sizes"]))
    reference = fit_sparse(case.camera, case.observations, case.fit_mask, blank, design=design)
    xyz0 = reference.predict(case.score_time)[0]
    frozen = fit_estimator("feet_posture_white", case).predict(case.score_time)[0]
    np.testing.assert_allclose(xyz0, frozen, atol=1e-8, rtol=0., equal_nan=True)
    records = [dict(seed=seed, scenario=scenario, method="mono", packet_size=0, clock_sd_s=0.,
                    **metrics(xyz0, case))]
    details, challenges = [], []
    directions = [r for r in read(ROOT/"results/depth4/pixel-audit/directions.json")
                  if r["seed"] == seed and r["status"] == "ok"]
    challenge = seed in config["challenge_seeds"] and scenario == config["challenge_scenario"]
    if challenge:
        for direction in directions:
            for sign in (-1, 1):
                shifted = replace(case.observations, uv=case.observations.uv + sign*3*np.array(direction["direction"]))
                fit = fit_sparse(case.camera, shifted, case.fit_mask, blank)
                pred = fit.predict(case.score_time)[0]
                good = np.isfinite(pred).all(axis=1) & np.isfinite(xyz0).all(axis=1)
                delta = pred[good] - xyz0[good]
                challenges.append(dict(seed=seed, scenario=scenario, method="mono", packet_size=0,
                    clock_sd_s=0., source=direction["method"], sign=sign, paired_available=int(good.sum()),
                    path_change_m=float(np.linalg.norm(delta)/np.sqrt(good.sum())),
                    maximum_point_change_m=float(np.linalg.norm(delta, axis=1).max()), **metrics(pred, case)))
    rng = np.random.default_rng([seed, config["noise_seed_suffix"]])
    offset_z = float(rng.normal())
    # Per-exposure noise is paired when designs select the same native frame.
    noises = rng.normal(size=(len(case.score_time), 2))*config["pixel_sd"]
    for sd in config["clock_sd_s"]:
        indices = np.array(all_designs[sd]["indices"])
        times = case.score_time[indices]
        actual_offset = sd*offset_z
        pixels, visible = measure(case, cam, times, actual_offset, noises[indices])
        details.append(dict(seed=seed, scenario=scenario, **all_designs[sd],
                            actual_shared_offset_s=actual_offset, pixels=pixels.tolist(), visible=visible.tolist()))
        for count in config["packet_sizes"]:
            selected = np.arange(count)[visible[:count]]
            packet = SparseView(cam, times[selected], pixels[selected], config["pixel_sd"], sd)
            audit = {}
            fit = fit_sparse(case.camera, case.observations, case.fit_mask, packet, audit)
            pred = fit.predict(case.score_time)[0]
            seams = [np.linalg.norm(flight_states(fit.launches[j], [fit.contact_times_s[j+1]-fit.contact_times_s[j]],
                                                  fit.k[j])[0, :3]-fit.launches[j+1, :3]) for j in range(2)]
            row = dict(seed=seed, scenario=scenario, method="sparse", packet_size=count, issued_packet_size=len(selected),
                       clock_sd_s=sd, actual_camera_offset_s=actual_offset, **audit, **metrics(pred, case),
                       max_seam_m=float(max(seams)))
            records.append(row)
            if challenge:
                for direction in directions:
                    for sign in (-1, 1):
                        shift = sign*config["amplitude_px"]*np.array(direction["direction"])
                        assert np.max(np.linalg.norm(shift[case.fit_mask], axis=1)) <= 3+1e-9
                        changed = replace(case.observations, uv=case.observations.uv + shift)
                        info = {}
                        alt = fit_sparse(case.camera, changed, case.fit_mask, packet, info).predict(case.score_time)[0]
                        good = np.isfinite(pred).all(axis=1) & np.isfinite(alt).all(axis=1)
                        delta = alt[good] - pred[good]
                        score = metrics(alt, case)
                        challenges.append(dict(seed=seed, scenario=scenario, method="sparse", packet_size=count,
                            clock_sd_s=sd, source=direction["method"], sign=sign,
                            path_change_m=float(np.linalg.norm(delta)/np.sqrt(good.sum())),
                            maximum_point_change_m=float(np.linalg.norm(delta, axis=1).max()),
                            paired_available=int(good.sum()), **info, **score))
            print(seed, scenario, sd, count, round(np.sqrt(row["xyz_sse"]/row["available"]), 3), flush=True)
    return records, details, challenges


def limited_job(job):
    with threadpool_limits(limits=1):
        return one_job(job)


def main():
    config = read(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=config["development_seeds"])
    parser.add_argument("--scenarios", nargs="+", choices=config["scenarios"], default=config["scenarios"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if any(s not in config["development_seeds"] for s in args.seeds):
        raise ValueError("Only the predefined development seeds are available")
    rows, designs, challenges = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(limited_job, [(s, c) for s in args.seeds for c in args.scenarios]):
            r, d, a = result
            rows.extend(r)
            designs.extend(d)
            challenges.extend(a)
            args.out.mkdir(parents=True, exist_ok=True)
            write_json(args.out/"runs.json", rows)
            write_json(args.out/"designs.json", designs)
            write_json(args.out/"challenges.json", challenges)
    files = ["badminton/depth7_sparse_view.py", "scripts/depth7_sparse_view.py", "configs/depth7/sparse-view.json",
             "badminton/depth2_rally.py", "badminton/depth3_rally.py", "badminton/depth2_cases.py"]
    write_json(args.out/"protocol.json", dict(config=config, seeds=args.seeds, scenarios=args.scenarios,
               source_hashes={f:source_digest(ROOT/f) for f in files},
               perturbation="Both archived mono directions and signs at 3 px. Refit from cold; packet and its selected times held fixed."))


if __name__ == "__main__":
    main()
