"""Paired fixed-drag sensitivity on all 50 known nonterminal singles returns."""
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.rally import fit_rally
from badminton.reconstruct import ROOT, write_json
from scripts.stage7a_real import load_reference
from scripts.stage7a_real_net import crossing, summary


def compare(rally):
    ref = load_reference(rally)
    obs = ref.obs
    clock = obs.times_s
    target = (ref.hold_schedule & np.isfinite(obs.uv).all(axis=1)
              & (clock >= obs.contacts[0].time_s)
              & (clock <= ref.event_info["terminal"]["frame"] / ref.fps))
    runs, errors = {}, {}
    with threadpool_limits(limits=1):
        for mode in ("unconstrained", "known_returns"):
            start = perf_counter()
            passages = range(len(obs.contacts)-1) if mode == "known_returns" else ()
            fit = fit_rally(ref.camera, obs, ~ref.hold_schedule, drag="fixed",
                            confirmed_crossings=passages, max_nfev=180)
            xyz, _ = fit.predict(clock)
            usable = target & np.isfinite(xyz).all(axis=1)
            errors[mode] = np.full(len(clock), np.nan)
            if usable.any():
                diff = ref.camera.project(xyz[usable]) - obs.uv[usable]
                errors[mode][usable] = (diff**2).sum(axis=1)
            rows = []
            for j, duration in enumerate(np.diff(fit.contact_times_s)):
                record = (crossing(fit.launches[j], fit.k[j], duration)
                          if fit.segment_status[j] == "ok" else {"status": "unavailable"})
                rows.append(dict(stroke=j+1, **record))
            runs[mode] = dict(seconds=perf_counter()-start, nfev=fit.nfev,
                              termination=fit.optimizer_message, statuses=fit.segment_status,
                              net=rows, predicted=int(usable.sum()), target=int(target.sum()),
                              sse_px2=float(np.nansum(errors[mode])))
    common = np.isfinite(errors["unconstrained"]) & np.isfinite(errors["known_returns"])
    for mode in runs:
        runs[mode]["common_n"] = int(common.sum())
        runs[mode]["common_sse_px2"] = float(errors[mode][common].sum())
    return rally, runs


def main():
    cfg = json.loads((ROOT / "configs/stage7/real.json").read_text())
    with ProcessPoolExecutor(max_workers=2) as pool:
        cases = dict(pool.map(compare, cfg["test_rallies"]))
    totals = {}
    for mode in ("unconstrained", "known_returns"):
        runs = [case[mode] for case in cases.values()]
        total = {k: sum(r[k] for r in runs) for k in
                 ("predicted", "target", "common_n", "sse_px2", "common_sse_px2", "seconds")}
        total["net"] = summary([row for r in runs for row in r["net"]])
        totals[mode] = total
    dest = ROOT / "results/stage75/assisted.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_json(dest, dict(protocol="Paired original manual Stage 7A inputs, fixed k=0.217, "
                          "identical initialisation and budget. Ordinary-return evidence applies to all "
                          "interior intervals only, including left-censored services. No metric 3D labels.",
                          totals=totals, cases=cases))


if __name__ == "__main__":
    main()
