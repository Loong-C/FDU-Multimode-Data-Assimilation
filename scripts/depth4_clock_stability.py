"""Separate hit-clock precision from fixed bounded-pixel failure inputs.

This is a simulated timing information control, not measured audio precision.
The generator changes only the manual event windows; no spatial truth is passed
to the fitting API. Directions are held fixed from the 25 ms clock experiment,
so their maxima are examples rather than worst-case bounds for other clocks.
"""

from dataclasses import replace
import json

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT, create_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import source_digest
from scripts.depth4_pixel_audit import METHODS, predict


OUT = ROOT/"results/depth4/clock-stability"


def main():
    directions = json.loads((ROOT/"results/depth4/pixel-audit/directions.json").read_text())
    sources = ["scripts/depth4_clock_stability.py", "scripts/depth4_pixel_audit.py",
               "badminton/depth2_cases.py", "badminton/depth2_rally.py", "badminton/rally.py"]
    before = {p: source_digest(ROOT/p) for p in sources}
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for seed in (87001, 87012, 87018):
            original = create_case(seed, "manual_clean")
            for radius_ms in (25., 10., 5., 1., 0.):
                factor = radius_ms/25.
                contacts = []
                for j, event in enumerate(original.observations.contacts):
                    # Simulator-only event acquisition: same relative error
                    # draw for all precision conditions, zero first-event error.
                    truth_time = original.true_contact_times[j]
                    center = truth_time + factor*(event.time_s-truth_time)
                    radius = radius_ms/1000 if j else 0.
                    contacts.append(replace(event, time_s=center, earliest_s=center-radius,
                                            latest_s=center+radius))
                case = replace(original, observations=replace(original.observations, contacts=contacts))
                base = {m: predict(case, m)[1] for m in METHODS}
                for record in directions:
                    if record["seed"] != seed:
                        continue
                    for sign in (-1, 1):
                        perturbation = sign*3*np.asarray(record["direction"])
                        changed = {m: predict(case, m, perturbation)[1] for m in METHODS}
                        common = np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in
                                                        [*base.values(), *changed.values()]])
                        n = int(common.sum())
                        for method in METHODS:
                            delta = changed[method]-base[method]
                            own = np.isfinite(delta).all(axis=1)
                            rows.append(dict(seed=seed, radius_ms=radius_ms, method=method,
                                direction_source=record["method"], sign=sign, amplitude_px=3,
                                planned=len(common), available=int(own.sum()), common=n,
                                path_change_rms_m=float(np.linalg.norm(delta[common])/np.sqrt(n)) if n else None,
                                maximum_point_change_m=float(np.max(np.linalg.norm(delta[own], axis=1))) if own.any() else None,
                                nominal_truth_rmse_m=float(np.linalg.norm(base[method][common]-case.true_states[common, :3])/np.sqrt(n)) if n else None,
                                changed_truth_rmse_m=float(np.linalg.norm(changed[method][common]-case.true_states[common, :3])/np.sqrt(n)) if n else None,
                                nominal=base[method].tolist(), changed=changed[method].tolist()))
                print(seed, radius_ms, [(m, max(r["path_change_rms_m"] for r in rows if
                      (r["seed"], r["radius_ms"], r["method"]) == (seed, radius_ms, m))) for m in METHODS], flush=True)
                write_json(OUT/"runs.json", rows)
    after = {p: source_digest(ROOT/p) for p in sources}
    write_json(OUT/"protocol.json", dict(seeds=[87001, 87012, 87018], radii_ms=[25, 10, 5, 1, 0],
        acquisition="Same uniform relative clock-error draw at each precision; exact times are a timing oracle control.",
        input="Original ball pixels, feet, camera and training mask remain unchanged. Only manual clock observations change.",
        perturbation="The two directions originally selected at 25 ms are held fixed and each is applied at plus/minus 3 px.",
        limitation="Not an independent test, not a demonstrated audio detector, not a new globally strongest direction for each clock.",
        directions_sha=source_digest(ROOT/"results/depth4/pixel-audit/directions.json"),
        before=before, after=after, unchanged_during_run=before == after))


if __name__ == "__main__":
    main()
