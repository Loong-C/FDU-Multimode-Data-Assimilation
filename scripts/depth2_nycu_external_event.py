"""Physical landing-window and player ablations on held-out recording dates."""

from concurrent.futures import ProcessPoolExecutor
from scripts.depth2_nycu_external_endpoint import fit_endpoint
from scripts.depth2_nycu_external import (
    OUT,
    RAW,
    PEOPLE,
    get_reference,
    train_for_date,
    read_json,
    write_json,
)
from scripts.depth2_nycu_field import score_field
from scripts.depth2_nycu_develop import pool


METHODS = (
    "event",
    "foot_lag_event",
    "wrist_lag_event",
    "robust_event",
    "robust_foot_lag_event",
    "robust_wrist_lag_event",
    "robust_wrist_lag_safe",
    "robust_wrist_lag_safe_event",
)


def work(job):
    key, group, prior, players = job
    f = get_reference(RAW, key)
    methods = {}
    for name in METHODS:
        estimate = fit_endpoint(f, players, prior, name)
        methods[name] = dict(fit=estimate, score=score_field(f, estimate))
    return key, dict(group=group, methods=methods)


if __name__ == "__main__":
    training = read_json(OUT / "external-training.json")
    players = read_json(PEOPLE)["trials"]
    trained = {g: train_for_date(training, players, g) for g in range(3)}
    jobs = [(k, v["group"], trained[v["group"]], players[k]) for k, v in training.items()]
    with ProcessPoolExecutor(max_workers=3) as pool_process:
        rows = dict(pool_process.map(work, jobs))
    summary = {}
    for group in ("all", 0, 1, 2):
        subset = [r for r in rows.values() if group == "all" or r["group"] == group]
        summary[str(group)] = {m: pool([r["methods"][m]["score"] for r in subset]) for m in METHODS}
    write_json(OUT / "external-event-development.json", dict(pooled=summary, priors=trained, trials=rows))
    print(summary["all"])
