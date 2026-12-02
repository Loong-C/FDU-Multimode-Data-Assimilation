"""Follow-up to the failed greedy worst-time design, on the same development cases."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import look_at_camera
from badminton.depth2_cases import ROOT, create_case
from badminton.depth7_sparse_view import SparseView, fit_sparse
from badminton.depth8_view_exchange import exchange_design
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest
from scripts.depth7_sparse_view import metrics


OUT = ROOT/"results/depth8/view-exchange"
CONFIG = ROOT/"configs/depth8/view-exchange.json"


def work(job):
    seed, scenario = job
    cfg = read(CONFIG)
    prior = read(ROOT/"configs/depth7/sparse-view.json")
    case = create_case(seed, scenario)
    camera = prior["second_camera"]
    cam = look_at_camera(camera["center_m"], camera["target_m"], camera["focal_px"], camera["image_size"])
    selection = {}
    def design(p, likelihood, mean, weights):
        selection.update(exchange_design(p, likelihood, mean, weights, case.score_time, cam, cfg))
    with threadpool_limits(limits=1):
        fit_sparse(case.camera, case.observations, case.fit_mask,
                   SparseView(cam, np.zeros(0), np.zeros((0, 2))), design=design)
        # Same full-acquisition noise and common clock draws as both earlier designs.
        from scripts.depth7_sparse_view import measure
        rng = np.random.default_rng([seed, prior["noise_seed_suffix"]])
        offset = float(rng.normal())*cfg["clock_sd_s"]
        noise = rng.normal(size=(len(case.score_time), 2))*prior["pixel_sd"]
        indices = np.array(selection["indices"])
        times = case.score_time[indices]
        pixels, visible = measure(case, cam, times, offset, noise[indices])
        assert visible.all()
        packet = SparseView(cam, times, pixels, prior["pixel_sd"], cfg["clock_sd_s"])
        audit = {}
        nominal = fit_sparse(case.camera, case.observations, case.fit_mask, packet, audit).predict(case.score_time)[0]
        row = dict(seed=seed, scenario=scenario, design="exchange", selection=selection, pixels=pixels.tolist(),
                   shared_actual_clock_offset_s=offset, **audit, **metrics(nominal, case))
        changes = []
        if scenario == "manual_clean":
            for source in read(ROOT/"results/depth4/pixel-audit/directions.json"):
                if source["seed"] != seed or source["status"] != "ok":
                    continue
                for sign in (-1, 1):
                    observed = replace(case.observations, uv=case.observations.uv+sign*3*np.array(source["direction"]))
                    shifted = fit_sparse(case.camera, observed, case.fit_mask, packet).predict(case.score_time)[0]
                    good = np.isfinite(nominal).all(axis=1)&np.isfinite(shifted).all(axis=1)
                    delta = shifted[good]-nominal[good]
                    changes.append(dict(seed=seed, scenario=scenario, design="exchange", source=source["method"], sign=sign,
                        paired_available=int(good.sum()), path_change_m=float(np.linalg.norm(delta)/np.sqrt(good.sum())),
                        maximum_point_change_m=float(np.linalg.norm(delta, axis=1).max()), **metrics(shifted, case)))
    print(seed, scenario, selection["times_s"], "RMSE", np.sqrt(row["xyz_sse"]/row["available"]), flush=True)
    return row, changes


def main():
    cfg = read(CONFIG)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, changes = [], []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row, extra in pool.map(work, [(s, c) for s in cfg["seeds"] for c in cfg["scenarios"]]):
            rows.append(row)
            changes.extend(extra)
    files = ["configs/depth8/view-exchange.json", "scripts/depth8_view_exchange.py",
             "badminton/depth8_view_exchange.py", "badminton/depth8_view_design.py",
             "badminton/depth7_sparse_view.py", "configs/depth7/sparse-view.json"]
    write_json(OUT/"runs.json", dict(nominal=rows, changes=changes,
        source_hashes={s:source_digest(ROOT/s) for s in files}))


if __name__ == "__main__":
    main()
