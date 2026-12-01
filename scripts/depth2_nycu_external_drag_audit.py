"""Secondary development-only decomposition of the trained log-drag distribution."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.depth2_nycu_develop import OUT, pool, read_json, write_json
from scripts.depth2_nycu_external import PEOPLE, RAW, get_reference
from scripts.depth2_nycu_external_confirm import locked
from scripts.depth2_nycu_external_endpoint import fit_endpoint
from scripts.depth2_nycu_field import score_field


def evaluate(job):
    key, group, prior, people = job
    f = get_reference(RAW, key)
    modes = {
        "fixed_median": ("fixed", dict(prior, k=np.exp(prior["median_logk"]))),
        "ordinary_log_spread": ("shrink", prior),
        # Near-unregularized within the same feasible log-k bounds.
        "weak_log_sd_2": ("robust", dict(prior, robust_logsd=2.0)),
    }
    rows = {}
    for name, (method, train) in modes.items():
        z = fit_endpoint(f, people, train, method)
        rows[name] = dict(fit=z, score=score_field(f, z))
    return key, dict(group=group, methods=rows)


def main(workers):
    seal = locked()
    people = read_json(PEOPLE)["trials"]
    old = read_json(OUT / "external-endpoint-development.json")["trials"]
    jobs = [
        (k, v["group"], seal["priors"][str(v["group"])], people[k])
        for k, v in seal["index"].items()
        if v["role"] == "dev" and k not in seal["excluded"]
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = dict(ex.map(evaluate, jobs))
    for key, row in rows.items():
        for name in ("fixed", "robust"):
            row["methods"][name] = old[key]["methods"][name]
    agg = {
        m: pool([row["methods"][m]["score"] for row in rows.values()])
        for m in next(iter(rows.values()))["methods"]
    }
    write_json(
        OUT / "external-drag-audit-development.json",
        dict(
            role="development-only post-confirmation interpretation; no test access",
            pooled=agg,
            trials=rows,
        ),
    )
    print(agg)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=3)
    main(cli.parse_args().workers)
