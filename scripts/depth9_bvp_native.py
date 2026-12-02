"""Opt-in native-kernel parity and timing; run in its own Python process."""
import argparse
from hashlib import sha256
import time

import numpy as np
from threadpoolctl import threadpool_limits

from badminton import bvp_flight, bvp_flight_native
from badminton.depth2_cases import ROOT, create_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import source_digest


def kernel():
    library, command = bvp_flight_native.prepare()
    rng = np.random.default_rng(907021)
    rows = []
    with threadpool_limits(limits=1):
        for shots in (3, 6, 14, 22):
            n = shots*4
            velocity = rng.normal(size=(n, 3))*[35., 8., 15.]
            duration = rng.uniform(.20, 2.6, n)
            drag = rng.uniform(.18, .28, n)
            reference = bvp_flight.integrate(velocity, duration, drag)
            native = bvp_flight_native.integrate(velocity, duration, drag)
            difference = float(np.max(abs(native-reference)))
            assert difference < 2e-11
            times = {}
            for name, fn in (("numpy", bvp_flight.integrate), ("native", bvp_flight_native.integrate)):
                repeats = []
                for _ in range(3):
                    t = time.perf_counter()
                    for _ in range(100):
                        fn(velocity, duration, drag)
                    repeats.append((time.perf_counter()-t)/100)
                times[name] = float(np.median(repeats))
            targets = reference[-1, :shots, :3]
            guess = velocity[:shots]*.9
            slow = bvp_flight.solve(targets, duration[:shots], drag[:shots], guess)
            fast = bvp_flight_native.solve(targets, duration[:shots], drag[:shots], guess)
            vdiff = float(np.max(abs(slow[0]-fast[0])))
            gdiff = float(np.max(abs(slow[1]-fast[1])))
            assert vdiff < 1e-9 and gdiff < 1e-9
            rows.append(dict(shots=shots, batch=n, maximum_grid_coordinate_difference=difference,
                solved_velocity_difference_m_s=vdiff, solved_grid_difference=gdiff,
                numpy_seconds=times["numpy"], native_seconds=times["native"], speed_ratio=times["numpy"]/times["native"]))
    return dict(rows=rows, compiler_command=command, binary_sha256=sha256(library.read_bytes()).hexdigest(),
        numba_available=False, numba_failure="Installed extension targets NumPy 1.x; import fails under current NumPy 2.0.2. Shared environment was not modified.")


def fit_benchmark():
    # This is an isolated process experiment, not a shared-thread backend switch.
    from badminton import bvp_rally
    rows = []
    with threadpool_limits(limits=1):
        for seed in (87001, 87012, 87018):
            case = create_case(seed, "manual_clean")
            fits, details = {}, {}
            for name, module in (("numpy", bvp_flight), ("native", bvp_flight_native)):
                bvp_rally.bvp_flight = module
                audit = {}
                t = time.perf_counter()
                fit = bvp_rally.fit_bvp_rally(case.camera, case.observations, case.fit_mask, audit=audit)
                elapsed = time.perf_counter()-t
                fits[name] = fit.predict(case.score_time)[0]
                details[name] = dict(elapsed_s=elapsed, audit=audit)
            delta = fits["native"]-fits["numpy"]
            rows.append(dict(seed=seed, maximum_position_difference_m=float(np.linalg.norm(delta, axis=1).max()),
                path_rms_difference_m=float(np.linalg.norm(delta)/np.sqrt(len(delta))), **details))
        bvp_rally.bvp_flight = bvp_flight
    return dict(rows=rows, scope="Kernel substitution within this isolated benchmark process only; default estimator files are unchanged.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("kernel", "fits"), default="kernel")
    args = parser.parse_args()
    data = kernel() if args.phase == "kernel" else fit_benchmark()
    files = ["badminton/bvp_native.cpp", "badminton/bvp_flight_native.py", "scripts/depth9_bvp_native.py",
             "badminton/bvp_flight.py", "badminton/bvp_rally.py"]
    data["source_hashes"] = {p:source_digest(ROOT/p) for p in files}
    write_json(ROOT/"results/depth9/bvp"/("native-"+args.phase+".json"), data)


if __name__ == "__main__":
    main()
