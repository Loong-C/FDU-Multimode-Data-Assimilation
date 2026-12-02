"""Minimal recovery control on the known failed input and unchanged nominal fits."""
from dataclasses import replace
import time

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.bvp_rally import fit_bvp_rally as version1
from badminton.bvp_rally_v2 import fit_bvp_rally as version2
from badminton.depth2_cases import ROOT, create_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import source_digest
from scripts.depth9_bvp_study import evaluate_fit


def main():
    files = ["scripts/depth9_bvp_v2_verify.py", "badminton/bvp_rally_v2.py",
        "badminton/bvp_rally.py", "badminton/bvp_flight.py", "badminton/bvp_flight_native.py",
        "badminton/bvp_native.cpp"]
    before = {p:source_digest(ROOT/p) for p in files}
    jobs = [(seed, 0.) for seed in (87001, 87012, 87018)]+[(87018, delta) for delta in (.1, -.1, .05, -.05)]
    rows = []
    with threadpool_limits(limits=1):
        for seed, delta in jobs:
            case = create_case(seed, "manual_clean")
            if delta:
                uv = case.observations.uv.copy()
                uv[np.flatnonzero(case.fit_mask)[91//2], 91 % 2] += delta
                case = replace(case, observations=replace(case.observations, uv=uv))
            predictions, outcomes = {}, {}
            for name, fitter, options in (("v1", version1, {}), ("v2_numpy", version2, {}),
                                         ("v2_native", version2, dict(native_backend=True))):
                audit = {}
                started = time.perf_counter()
                try:
                    fit = fitter(case.camera, case.observations, case.fit_mask, audit=audit, **options)
                    result = evaluate_fit(fit, case)
                    predictions[name] = fit.predict(case.score_time)[0]
                    result["status"] = "ok"
                except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
                    result = dict(status="failed", error=str(error))
                outcomes[name] = dict(elapsed_s=time.perf_counter()-started, audit=audit, **result)
            assert "v2_numpy" in predictions and "v2_native" in predictions
            np.testing.assert_array_equal(predictions["v2_numpy"], predictions["v2_native"])
            if "v1" in predictions:
                np.testing.assert_array_equal(predictions["v1"], predictions["v2_numpy"])
            rows.append(dict(seed=seed, column=91 if delta else None, pixel_change=delta,
                numpy_native_bitwise_equal=True,
                successful_original_bitwise_equal=True if "v1" in predictions else None, outcomes=outcomes))
            print(seed, delta, {k:r["status"] for k, r in outcomes.items()}, flush=True)
    assert before == {p:source_digest(ROOT/p) for p in files}
    write_json(ROOT/"results/depth9/bvp/v2-verification.json", dict(rows=rows, source_hashes=before,
        scope="Known numerical failure recovery and successful-path equivalence control; not new information or a robustness certificate."))


if __name__ == "__main__":
    main()
