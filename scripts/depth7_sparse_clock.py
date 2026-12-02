"""Same second-view pixels: ignore, estimate, or know their shared clock offset."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import look_at_camera
from badminton.depth2_cases import ROOT, create_case
from badminton.depth7_sparse_view import SparseView, fit_sparse
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest
from scripts.depth7_sparse_view import metrics


OUT = ROOT/"results/depth7/sparse-view"


def one(row):
    with threadpool_limits(limits=1):
        case = create_case(row["seed"], row["scenario"])
        c = read(ROOT/"configs/depth7/sparse-view.json")["second_camera"]
        cam = look_at_camera(c["center_m"], c["target_m"], c["focal_px"], c["image_size"])
        output = []
        for size in (1, 2, 3):
            use = np.arange(size)[np.array(row["visible"][:size])]
            for mode in ("ignore_offset", "known_offset_oracle"):
                times = np.array(row["times_s"])[use]
                if mode == "known_offset_oracle":
                    times = times + row["actual_shared_offset_s"]
                packet = SparseView(cam, times, np.array(row["pixels"])[use], 1., 0.)
                audit = {}
                fit = fit_sparse(case.camera, case.observations, case.fit_mask, packet, audit)
                pred = fit.predict(case.score_time)[0]
                output.append(dict(seed=case.seed, scenario=case.scenario, packet_size=size,
                    clock_sd_s=row["clock_sd_s"], actual_clock_offset_s=row["actual_shared_offset_s"],
                    handling=mode, **audit, **metrics(pred, case)))
        return output


def main():
    jobs = [r for r in read(OUT/"designs.json") if r["clock_sd_s"] > 0]
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for part in pool.map(one, jobs):
            rows.extend(part)
    write_json(OUT/"clock-controls.json", dict(rows=rows,
        protocol="Same sparse packet, noise and frame choice as runs.json; only clock treatment changes.",
        source_hashes={s:source_digest(ROOT/s) for s in ["scripts/depth7_sparse_clock.py", "badminton/depth7_sparse_view.py",
                       "results/depth7/sparse-view/designs.json"]}))


if __name__ == "__main__":
    main()
