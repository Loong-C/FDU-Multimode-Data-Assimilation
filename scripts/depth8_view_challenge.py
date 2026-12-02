"""Strong directions targeting whole-path change or the worst single position."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import look_at_camera
from badminton.depth2_cases import ROOT, create_case
from badminton.depth7_sparse_view import SparseView, fit_sparse
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest
from scripts.depth4_pixel_audit import bounded_direction
from scripts.depth7_sparse_view import metrics


OUT = ROOT/"results/depth8/view-challenge"
CONFIG = ROOT/"configs/depth8/view-challenge.json"


@lru_cache(maxsize=3)
def inputs(design):
    cfg = read(CONFIG)
    case = create_case(cfg["seed"], cfg["scenario"])
    parent = "view-exchange" if design == "exchange" else "view-design"
    row = next(r for r in read(ROOT/f"results/depth8/{parent}/runs.json")["nominal"]
               if r["seed"] == cfg["seed"] and r["scenario"] == cfg["scenario"] and r["design"] == design)
    spec = read(ROOT/"configs/depth7/sparse-view.json")["second_camera"]
    cam = look_at_camera(spec["center_m"], spec["target_m"], spec["focal_px"], spec["image_size"])
    packet = SparseView(cam, np.array(row["selection"]["times_s"]), np.array(row["pixels"]), 1., .005)
    return case, packet, row


def predict(design, shift):
    case, packet, _ = inputs(design)
    use = np.flatnonzero(case.fit_mask)
    uv = case.observations.uv.copy()
    uv[use] += shift[:len(use)]
    extra = replace(packet, pixels=packet.pixels+shift[len(use):])
    fit = fit_sparse(case.camera, replace(case.observations, uv=uv), case.fit_mask, extra)
    return fit.predict(case.score_time)[0]


def column(job):
    design, col, size, step, modulus = job
    with threadpool_limits(limits=1):
        shift = np.zeros((size, 2))
        shift.ravel()[col] = step
        full = (predict(design, shift)-predict(design, -shift)).ravel()/(2*step)
        assert np.isfinite(full).all()
        check = None
        if col % modulus == 0:
            half = (predict(design, shift/2)-predict(design, -shift/2)).ravel()/step
            check = dict(column=col, relative_halving_change=float(np.linalg.norm(full-half)/np.linalg.norm(half)))
        return full, check


def finite(job):
    design, source, objective, vector, amplitude, sign, nominal = job
    case, packet, _ = inputs(design)
    with threadpool_limits(limits=1):
        change = sign*amplitude*np.array(vector)
        assert np.linalg.norm(change, axis=1).max() <= amplitude+1e-9
        nleft = int(case.fit_mask.sum())
        for uv, camera in ((case.observations.uv[case.fit_mask]+change[:nleft], case.camera),
                           (packet.pixels+change[nleft:], packet.camera)):
            assert np.all((uv >= 0)&(uv < camera.image_size))
        pred = predict(design, change)
        good = np.isfinite(pred).all(axis=1)&np.isfinite(nominal).all(axis=1)
        delta = pred[good]-nominal[good]
        distance = np.linalg.norm(delta, axis=1)
        return dict(design=design, source=source, objective=objective, amplitude_px=amplitude, sign=sign,
            paired_available=int(good.sum()), maximum_input_pixel_change=float(np.linalg.norm(change, axis=1).max()),
            path_change_m=float(np.linalg.norm(delta)/np.sqrt(good.sum())),
            maximum_point_change_m=float(distance.max()),
            maximum_point_time_s=float(case.score_time[good][np.argmax(distance)]), **metrics(pred, case))


def main():
    cfg = read(CONFIG)
    OUT.mkdir(parents=True, exist_ok=True)
    cases, directions, checks, jobs = [], [], {}, []
    with ProcessPoolExecutor(max_workers=3) as pool, threadpool_limits(limits=1):
        for design in cfg["designs"]:
            case, packet, row = inputs(design)
            nleft = int(case.fit_mask.sum())
            size = nleft+len(packet.times_s)
            nominal = predict(design, np.zeros((size, 2)))
            np.testing.assert_allclose(nominal, row["prediction_m"], atol=1e-8, rtol=0.)
            if design == "mean":
                archive = np.load(ROOT/"results/depth7/sparse-view/augmented-jacobian.npz")
                np.testing.assert_allclose(nominal, archive["nominal"], atol=1e-8, rtol=0.)
                np.testing.assert_array_equal(packet.times_s, archive["right_times_s"])
                np.testing.assert_array_equal(np.flatnonzero(case.fit_mask), archive["left_indices"])
                jacobian = archive["jacobian"]
                checks[design] = read(ROOT/"results/depth7/sparse-view/augmented-challenge.json")["halving"]
            else:
                columns = list(pool.map(column, [(design, j, size, cfg["finite_difference_step_px"],
                                                 cfg["halving_columns_modulus"]) for j in range(2*size)]))
                jacobian = np.column_stack([x[0] for x in columns])
                checks[design] = [x[1] for x in columns if x[1]]
            assert jacobian.shape == (nominal.size, 2*size)
            np.savez_compressed(OUT/f"jacobian-{design}.npz", jacobian=jacobian, nominal=nominal,
                                score_time_s=case.score_time, left_indices=np.flatnonzero(case.fit_mask),
                                right_times_s=packet.times_s)
            cases.append(dict(design=design, **metrics(nominal, case)))
            for source, n in (("left_only", nleft), ("both_views", size)):
                matrix = jacobian[:, :2*n]
                for objective in cfg["objectives"]:
                    if objective == "path_rms":
                        vector, detail = bounded_direction(matrix/np.sqrt(len(nominal)), n)
                        point = None
                        per_time = None
                    else:
                        candidates = [bounded_direction(matrix[3*j:3*j+3], n) for j in range(len(nominal))]
                        point = int(np.argmax([c[1]["searched_local_gain_m_per_px"] for c in candidates]))
                        vector, detail = candidates[point]
                        per_time = [dict(time_s=float(t), gain_m_per_px=c[1]["searched_local_gain_m_per_px"],
                            local_upper_bound_m_per_px=c[1]["local_upper_bound_m_per_px"])
                            for t, c in zip(case.score_time, candidates)]
                    shift = np.zeros((size, 2))
                    shift[:n] = vector
                    directions.append(dict(design=design, source=source, objective=objective,
                        target_time_s=float(case.score_time[point]) if point is not None else None,
                        direction=shift.tolist(), per_time=per_time, **detail))
                    for amplitude in cfg["amplitudes_px"]:
                        for sign in cfg["signs"]:
                            jobs.append((design, source, objective, shift.tolist(), amplitude, sign, nominal))
            print(design, "Jacobian and directions complete", flush=True)
        records = list(pool.map(finite, jobs))
    sources = ["configs/depth8/view-challenge.json", "scripts/depth8_view_challenge.py",
               "scripts/depth4_pixel_audit.py", "badminton/depth7_sparse_view.py",
               "results/depth8/view-design/runs.json", "results/depth8/view-exchange/runs.json"]
    write_json(OUT/"results.json", dict(config=cfg, nominal=cases, halving=checks, directions=directions, records=records,
        source_hashes={s:source_digest(ROOT/s) for s in sources},
        binary_sha256={str(p.relative_to(ROOT)).replace("\\", "/"):sha256(p.read_bytes()).hexdigest()
                       for p in [ROOT/"results/depth7/sparse-view/augmented-jacobian.npz", *sorted(OUT.glob("*.npz"))]}))


if __name__ == "__main__":
    main()
