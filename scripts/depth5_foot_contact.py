"""Development-only simulation of one independent noisy binary foot state per contact."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT, create_case
from badminton.depth2_rally import fit_depth2_rally
from badminton.depth5_foot_contact import condition_feet, fit_ground_bits
from badminton.reconstruct import write_json


def simulated_sensor_truth(case):
    """Replay the existing simulator *on the measurement/scoring side* and validate its draw."""
    player = np.random.default_rng(np.random.SeedSequence(case.seed).spawn(5)[2])
    status, feet = [], []
    for j, launch in enumerate(case.true_launches):
        angle = player.uniform(-np.pi, np.pi)
        reach = player.uniform(.25, 1.1) * np.array([np.cos(angle), np.sin(angle)])
        air = player.random() < .35
        height = player.uniform(.12, .32) if air else 0.
        foot = np.r_[launch[:2] - reach, height]
        uv = case.true_camera.project(foot) + player.normal(0., 3., 2)
        centre, ray = case.camera.rays(uv)
        ground = (centre - centre[2]/ray[2]*ray)[:2]
        np.testing.assert_allclose(ground, case.observations.feet_xy_m[j], rtol=0, atol=1e-11)
        status.append("air" if air else "ground")
        feet.append(foot[:2])
    return status, np.asarray(feet)


def generate_bits(status, seed, config, arm):
    settings = config["conditions"][arm]
    rng = np.random.default_rng([seed, config["label_rng_salt"]])
    random = rng.uniform(size=(len(status), 2))
    return ["missing" if mask < settings["missing"] else
            label if flip < settings["reliability"] else
            ("air" if label == "ground" else "ground")
            for label, (mask, flip) in zip(status, random)]


def cold_fit(case, observations, arm, bits, sensitivity):
    if arm == "selected":
        fitted = fit_depth2_rally(case.camera, observations, case.fit_mask, method="feet_posture_white")
    else:
        fitted = fit_ground_bits(case.camera, observations, case.fit_mask, bits, sensitivity)
    return fitted, fitted.predict(case.score_time)[0]


def metrics(delta, ray, mask):
    delta = delta[mask]
    radial = (delta * ray[mask]).sum(axis=1)
    norms = np.linalg.norm(delta, axis=1)
    return dict(count=len(delta), xyz_sse=float(np.sum(delta**2)), radial_sse=float(radial@radial),
                peak_m=float(norms.max()) if len(norms) else None)


def job(task):
    seed, scenario, challenge, config = task
    with threadpool_limits(limits=1):
        case = create_case(seed, scenario)
        status, true_feet = simulated_sensor_truth(case)
        models = config["conditions"]
        bits = {a: generate_bits(status, seed, config, a) for a in models}
        def predict(observations):
            return {a: cold_fit(case, observations, a, bits[a], c["reliability"]) for a,c in models.items()}
        nominal = predict(case.observations)
        # Check that the new implementation with all labels missing reproduces the old entry.
        neutral = fit_ground_bits(case.camera, case.observations, case.fit_mask, bits["selected"], .5)
        neutral_error = np.nanmax(abs(neutral.predict(case.score_time)[0] - nominal["selected"][1]))
        np.testing.assert_allclose(neutral.predict(case.score_time)[0], nominal["selected"][1],
                                   atol=1e-7, rtol=0, equal_nan=True)
        truth = case.true_states[:, :3]
        ray = truth - case.true_camera.center
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        common = np.logical_and.reduce([np.isfinite(p).all(axis=1) for _,p in nominal.values()])
        rows, strong = [], []
        for a, (f,p) in nominal.items():
            proxy, _ = condition_feet(case.camera, case.observations, bits[a], models[a]["reliability"])
            rows.append(dict(seed=seed, scenario=scenario, model=a, planned=len(truth),
                own=int(np.isfinite(p).all(axis=1).sum()), all_time=metrics(p-truth, ray, common),
                short=metrics(p-truth, ray, common & (case.owner==1)),
                contact_errors_m=np.linalg.norm(f.launches[:,:3]-case.true_launches[:,:3],axis=1).tolist(),
                foot_xy_errors_m=np.linalg.norm(proxy.feet_xy_m-true_feet,axis=1).tolist(),
                contact_proxy_xy_errors_m=np.linalg.norm(proxy.feet_xy_m-case.true_launches[:,:2],axis=1).tolist(),
                true_binary=status, supplied_binary=bits[a]))
        if challenge:
            for source in config["direction_sources"]:
                path = ROOT / config["directions_directory"] / f"jacobian-{seed}-{source}.npz"
                with np.load(path) as data:
                    d = data["direction_px"].copy()
                    np.testing.assert_array_equal(data["score_time_s"],case.score_time)
                    np.testing.assert_array_equal(data["observed_indices"],np.flatnonzero(case.fit_mask))
                np.testing.assert_allclose(np.linalg.norm(d[case.fit_mask],axis=1),1.,atol=1e-10)
                assert not d[~case.fit_mask].any()
                for sign in (-1, 1):
                    changed = predict(replace(case.observations, uv=case.observations.uv +
                                              sign * config["maximum_displacement_px"] * d))
                    keep = common & np.logical_and.reduce([np.isfinite(p).all(axis=1) for _,p in changed.values()])
                    for a,(fit,p) in changed.items():
                        f0,p0 = nominal[a]
                        strong.append(dict(seed=seed, direction_source=source, sign=sign, model=a,
                            planned=len(truth), own=int(np.isfinite(p-p0).all(axis=1).sum()),
                            change=metrics(p-p0,ray,keep), changed_truth=metrics(p-truth,ray,keep),
                            contact_change_m=np.linalg.norm(fit.launches[:,:3]-f0.launches[:,:3],axis=1).tolist()))
        return rows,strong,float(neutral_error)


def summarize(nominal, strong, config):
    output = {}
    for a in config["conditions"]:
        by_scenario = {}
        for scenario in config["scenarios"]:
            rows = [r for r in nominal if r["scenario"] == scenario and r["model"] == a]
            if not rows:
                continue
            report = {"planned":sum(r["planned"] for r in rows), "available":sum(r["own"] for r in rows)}
            for group, stat in (("all_time","xyz_sse"), ("all_time","radial_sse"), ("short","radial_sse")):
                report[f"{group}_{stat[:-4]}_rmse_m"] = float(np.sqrt(sum(r[group][stat] for r in rows) /
                                                                      sum(r[group]["count"] for r in rows)))
            for key in ("foot_xy_errors_m", "contact_proxy_xy_errors_m", "contact_errors_m"):
                report[key.replace("errors","rmse")] = float(np.sqrt(np.mean(np.array([r[key] for r in rows])**2)))
            by_scenario[scenario] = report
        subset = [r for r in strong if r["model"] == a]
        maximum = {}
        for seed in sorted({r["seed"] for r in subset}):
            worst = max((r for r in subset if r["seed"]==seed),
                        key=lambda r: r["change"]["xyz_sse"]/r["change"]["count"])
            maximum[str(seed)] = dict(rms_m=float(np.sqrt(worst["change"]["xyz_sse"]/worst["change"]["count"])),
                peak_m=worst["change"]["peak_m"], source=worst["direction_source"],sign=worst["sign"])
        output[a] = dict(nominal=by_scenario, maximum_transferred_3px_by_seed=maximum)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("pilot","full"),default="pilot")
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    config = json.loads((ROOT/"configs/depth5/foot-contact.json").read_text())
    n = config["pilot_count" if args.stage=="pilot" else "full_count"]
    seeds = list(range(config["development_start"], config["development_start"]+n))
    tasks = [(s,sc,s in config["strong_direction_seeds"] and sc=="manual_clean",config)
             for s in seeds for sc in config["scenarios"]]
    tasks += [(s,"manual_clean",True,config) for s in config["strong_direction_seeds"] if s not in seeds]
    output = ROOT/"results/depth5/foot-contact"/args.stage
    output.mkdir(parents=True,exist_ok=True)
    nominal, strong, neutral = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rows,shifts,diff in pool.map(job,tasks):
            if rows[0]["seed"] in seeds:
                nominal.extend(rows)
            strong.extend(shifts)
            neutral.append(diff)
    write_json(output/"runs.json",dict(nominal=nominal,strong=strong,maximum_neutral_m=max(neutral)))
    write_json(output/"summary.json",summarize(nominal,strong,config))
    print(f"{len(nominal)} nominal and {len(strong)} finite challenge cells. Max no-bit delta {max(neutral):.3g} m")


if __name__ == "__main__":
    main()
