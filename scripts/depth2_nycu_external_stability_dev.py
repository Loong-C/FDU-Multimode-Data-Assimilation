"""Prescore finite perturbations on the external development dates before selecting a candidate."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np

from scripts.depth2_nycu_external import OUT, PEOPLE, RAW, left_input, train_for_date, read_json, write_json
from scripts.depth2_nycu_external_endpoint import fit_endpoint
from scripts.depth2_nycu_deployment import compare_paths, perturb


METHODS = ("fixed", "robust", "robust_event", "robust_wrist_lag_safe_event")


def work(job):
    key, g, prior, players = job
    f = left_input(RAW, key)
    rows = {}
    for scenario in ("native", "occlusion"):
        mask = f["seen"].copy()
        if scenario == "occlusion":
            mask &= (f["t"] < 0.70 * f["t"][-1]) | (f["t"] > 0.90 * f["t"][-1])
        a = dict(f, seen=mask, rect=f["cam"].rectify(f["uv"][mask]))
        nominal = {m: fit_endpoint(a, players, prior, m) for m in METHODS}
        for j, pat in enumerate(("short_block", "whole_translation")):
            uv = perturb(a, pat, 3, 25059 + int(key) * 20 + j)
            b = dict(a, uv=uv, rect=f["cam"].rectify(uv[mask]))
            rows[scenario + "/" + pat] = {
                m: compare_paths(nominal[m], fit_endpoint(b, players, prior, m), f) for m in METHODS
            }
    return key, rows


if __name__ == "__main__":
    train = read_json(OUT / "external-training.json")
    people = read_json(PEOPLE)["trials"]
    priors = {g: train_for_date(train, people, g) for g in range(3)}
    jobs = [(k, r["group"], priors[r["group"]], people[k]) for k, r in train.items()]
    with ProcessPoolExecutor(max_workers=3) as workers:
        rows = dict(workers.map(work, jobs))
    summary = {}
    for group in next(iter(rows.values())):
        summary[group] = {}
        for m in METHODS:
            c = [v[group][m] for v in rows.values() if v[group][m]["n"]]
            summary[group][m] = dict(
                n=sum(v["n"] for v in c),
                p90=float(np.quantile([np.sqrt(v["sse"] / v["n"]) for v in c], 0.9)),
                mse=sum(v["sse"] for v in c) / sum(v["n"] for v in c),
            )
    write_json(OUT / "external-stability-development.json", dict(summary=summary, flights=rows))
    print(summary)
