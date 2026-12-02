"""Native backend paired long-rally benchmark, isolated from the default solver."""
import time

import numpy as np
from threadpoolctl import threadpool_limits

from badminton import bvp_rally, bvp_flight, bvp_flight_native
from badminton.reconstruct import write_json
from badminton.reconstruct_rally import from_bundle
from scripts.depth2_broadcast_features import source, ROOT, OUT, read_json
from scripts.depth2_evaluate import source_digest


def main():
    rows = []
    with threadpool_limits(limits=1):
        for tag in ("fuzhou_3_02_00", "fuzhou_3_07_05"):
            automatic, path, _, _ = source(tag)
            features = read_json(OUT/"features"/(tag+".json"))
            bundle = dict(camera=automatic["camera"], times_s=automatic["times_s"], uv=automatic["uv"],
                fit_mask=automatic["fit_mask"], contacts=features["contacts"],
                feet_xy_m=[r["foot_xy"] or [None, None] for r in features["rows"]], terminal=features["terminal"],
                source="Unchanged automatic inputs for paired backend timing")
            camera, observations, mask = from_bundle(bundle)
            predictions, details = {}, {}
            try:
                for name, backend in (("numpy", bvp_flight), ("native", bvp_flight_native)):
                    bvp_rally.bvp_flight = backend
                    audit = {}
                    start = time.perf_counter()
                    fit = bvp_rally.fit_bvp_rally(camera, observations, mask, use_terminal=True, audit=audit)
                    elapsed = time.perf_counter()-start
                    predictions[name] = fit.predict(observations.times_s)[0]
                    details[name] = dict(elapsed_s=elapsed, audit=audit, statuses=fit.segment_status)
                    print(tag, name, elapsed, flush=True)
            finally:
                bvp_rally.bvp_flight = bvp_flight
            good_a = np.isfinite(predictions["numpy"]).all(axis=1)
            good_b = np.isfinite(predictions["native"]).all(axis=1)
            assert np.array_equal(good_a, good_b)
            delta = predictions["native"][good_a]-predictions["numpy"][good_a]
            rows.append(dict(tag=tag, compared_frames=int(good_a.sum()),
                maximum_coordinate_difference_m=float(np.max(abs(delta))),
                path_rms_difference_m=float(np.linalg.norm(delta)/np.sqrt(len(delta))), **details))
    files = ["scripts/depth9_bvp_native_broadcast.py", "badminton/bvp_flight_native.py", "badminton/bvp_native.cpp",
             "badminton/bvp_flight.py", "badminton/bvp_rally.py"]
    write_json(ROOT/"results/depth9/bvp/native-broadcast.json", dict(rows=rows,
        source_hashes={p:source_digest(ROOT/p) for p in files},
        scope="Sequential paired runs in an isolated single-thread process on two existing development videos. Other research processes may compete for CPU; timings are indicative, not a general hardware-independent benchmark."))


if __name__ == "__main__":
    main()
