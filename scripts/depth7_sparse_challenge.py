"""Cold-refit bounded pixel directions for the augmented, two-camera estimator."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import look_at_camera
from badminton.depth2_cases import ROOT, create_case
from badminton.depth7_sparse_view import SparseView, fit_sparse
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest
from scripts.depth4_pixel_audit import bounded_direction
from scripts.depth7_sparse_view import metrics


OUT = ROOT/"results/depth7/sparse-view"
# Predeclared first development case, three samples, 5 ms common clock prior.
SEED, SCENARIO, CLOCK = 87001, "manual_clean", .005


@lru_cache(maxsize=1)
def inputs():
    cfg = read(ROOT/"configs/depth7/sparse-view.json")
    c = create_case(SEED, SCENARIO)
    row = next(d for d in read(OUT/"designs.json")
               if d["seed"] == SEED and d["scenario"] == SCENARIO and d["clock_sd_s"] == CLOCK)
    spec = cfg["second_camera"]
    cam = look_at_camera(spec["center_m"], spec["target_m"], spec["focal_px"], spec["image_size"])
    packet = SparseView(cam, np.array(row["times_s"]), np.array(row["pixels"]), 1., CLOCK)
    assert all(row["visible"]) and len(packet.times_s) == 3
    return c, packet


def predict(shift):
    case, packet = inputs()
    use = np.flatnonzero(case.fit_mask)
    uv = case.observations.uv.copy()
    uv[use] += shift[:len(use)]
    extra = replace(packet, pixels=packet.pixels + shift[len(use):])
    fit = fit_sparse(case.camera, replace(case.observations, uv=uv), case.fit_mask, extra)
    return fit.predict(case.score_time)[0]


def column(job):
    col, size, h = job
    with threadpool_limits(limits=1):
        shift = np.zeros((size, 2))
        shift.ravel()[col] = h
        plus, minus = predict(shift), predict(-shift)
        if not np.isfinite(plus).all() or not np.isfinite(minus).all():
            raise RuntimeError("A finite-difference refit lost a prediction")
        result = (plus-minus).ravel()/(2*h)
        check = None
        if col % 17 == 0:
            halved = (predict(shift/2)-predict(-shift/2)).ravel()/h
            check = dict(column=col, relative_halving_change=float(np.linalg.norm(result-halved)/np.linalg.norm(halved)))
        return result, check


def main():
    case, packet = inputs()
    size_left = int(case.fit_mask.sum())
    size = size_left + len(packet.times_s)
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(column, [(j, size, .1) for j in range(2*size)]))
    jac = np.column_stack([j for j, c in results])
    checks = [c for j, c in results if c]
    directions, records = [], []
    with threadpool_limits(limits=1):
        nominal = predict(np.zeros((size, 2)))
        for label, n in (("left_only", size_left), ("both_views", size)):
            vector, diagnostics = bounded_direction(jac[:, :2*n]/np.sqrt(len(nominal)), n)
            shift = np.zeros((size, 2))
            shift[:n] = vector
            directions.append(dict(source=label, direction=shift.tolist(), **diagnostics))
            for amplitude in (1, 2, 3):
                for sign in (-1, 1):
                    change = sign*amplitude*shift
                    pred = predict(change)
                    good = np.isfinite(pred).all(axis=1) & np.isfinite(nominal).all(axis=1)
                    delta = pred[good]-nominal[good]
                    records.append(dict(source=label, amplitude_px=amplitude, sign=sign,
                        paired_available=int(good.sum()),
                        maximum_input_pixel_change=float(np.linalg.norm(change, axis=1).max()),
                        path_change_m=float(np.linalg.norm(delta)/np.sqrt(good.sum())),
                        maximum_point_change_m=float(np.linalg.norm(delta, axis=1).max()),
                        **metrics(pred, case)))
        np.savez_compressed(OUT/"augmented-jacobian.npz", jacobian=jac, nominal=nominal,
                            score_time_s=case.score_time, left_indices=np.flatnonzero(case.fit_mask),
                            right_times_s=packet.times_s)
        write_json(OUT/"augmented-challenge.json", dict(seed=SEED, scenario=SCENARIO, clock_sd_s=CLOCK,
            step_px=.1, halving=checks, directions=directions, records=records,
            nominal=metrics(nominal, case),
            source_hashes={s:source_digest(ROOT/s) for s in ["badminton/depth7_sparse_view.py",
                "scripts/depth7_sparse_challenge.py", "results/depth7/sparse-view/designs.json"]},
            statement="Bounded local search followed by finite cold fits. No claim of a global nonlinear upper bound."))


if __name__ == "__main__":
    main()
