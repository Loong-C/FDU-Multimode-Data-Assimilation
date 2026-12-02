"""Small MAP-versus-integrated BVP ablation using only old development cases."""
from concurrent.futures import ProcessPoolExecutor
import time

from threadpoolctl import threadpool_limits

from badminton.bvp_rally import fit_bvp_rally
from badminton.depth2_cases import ROOT, create_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest
from scripts.depth9_bvp_study import evaluate_fit, summary


CONFIG = ROOT/"configs/depth9/bvp-map-ablation.json"


def work(job):
    seed, scenario = job
    case = create_case(seed, scenario)
    audit = {}
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        fit = fit_bvp_rally(case.camera, case.observations, case.fit_mask, mode="map", audit=audit)
    row = dict(seed=seed, scenario=scenario, method="bvp_independent_map", status="ok",
               elapsed_s=time.perf_counter()-start, audit=audit, **evaluate_fit(fit, case))
    if row["available"] != row["planned"]:
        row["status"] = "partial"
    return row


def main():
    cfg = read(CONFIG)
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(work, [(s, c) for s in cfg["seeds"] for c in cfg["scenarios"]]))
    files = ["configs/depth9/bvp-map-ablation.json", "scripts/depth9_bvp_map.py", "scripts/depth9_bvp_study.py",
             "badminton/bvp_rally.py", "badminton/bvp_flight.py"]
    write_json(ROOT/"results/depth9/bvp/map-ablation.json", dict(config=cfg, rows=rows, summary=summary(rows),
        source_hashes={p:source_digest(ROOT/p) for p in files}))


if __name__ == "__main__":
    main()
