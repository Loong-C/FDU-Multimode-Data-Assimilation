"""Finite nonlinear challenge mixtures; no reference truth selects the directions."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from badminton.depth2_cases import ROOT
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest
from scripts.depth8_view_challenge import finite as earlier_finite
from scripts.depth8_bounded_challenge import finite as bounded_finite


CONFIG = ROOT/"configs/depth8/direction-plane.json"


def work(job):
    design, source, angle, shift, amplitude, nominal = job
    if design == "bounded":
        result = bounded_finite((source, "direction_plane", shift, amplitude, 1, nominal))
    else:
        result = earlier_finite((design, source, "direction_plane", shift, amplitude, 1, nominal))
    result.update(angle_degrees=angle, direction=shift.tolist())
    return result


def main():
    cfg = read(CONFIG)
    jobs = []
    for design in cfg["designs"]:
        path = ROOT/"results/depth8"/("bounded-challenge" if design == "bounded" else "view-challenge")/"results.json"
        data = read(path)
        nominal = np.array(next(r for r in data["nominal"] if r["design"] == design)["prediction_m"])
        for source in cfg["sources"]:
            a, b = [np.array(next(r for r in data["directions"] if r["design"] == design and r["source"] == source
                        and r["objective"] == objective)["direction"]) for objective in ("path_rms", "maximum_point")]
            for angle in cfg["angles_degrees"]:
                rad = np.deg2rad(angle)
                shift = np.cos(rad)*a+np.sin(rad)*b
                shift /= np.maximum(np.linalg.norm(shift, axis=1)[:, None], 1e-15)
                jobs.append((design, source, angle, shift, cfg["amplitude_px"], nominal))
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(work, jobs))
    files = ["configs/depth8/direction-plane.json", "scripts/depth8_direction_plane.py",
             "scripts/depth8_view_challenge.py", "scripts/depth8_bounded_challenge.py",
             "results/depth8/view-challenge/results.json", "results/depth8/bounded-challenge/results.json"]
    write_json(ROOT/"results/depth8/direction-plane.json", dict(config=cfg, records=rows,
        source_hashes={s:source_digest(ROOT/s) for s in files}))


if __name__ == "__main__":
    main()
