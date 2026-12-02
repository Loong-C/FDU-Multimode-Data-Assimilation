"""Same-input long-rally optimizer comparison on the two allowed Fuzhou clips."""
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.bvp_rally import fit_bvp_rally
from badminton.depth2_rally import fit_depth2_rally
from badminton.posterior import flight_states
from badminton.reconstruct import write_json
from badminton.reconstruct_rally import from_bundle, finite_values
from scripts.depth2_broadcast_features import source, ROOT, OUT, read_json
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_evaluate import source_digest
from scripts.stage7a_real_net import crossing


TAGS = ("fuzhou_3_02_00", "fuzhou_3_07_05")
DEST = ROOT/"results/depth9/bvp/broadcast"


def work(tag):
    automatic, path, _, _ = source(tag)
    features = read_json(OUT/"features"/(tag+".json"))
    bundle = dict(camera=automatic["camera"], times_s=automatic["times_s"], uv=automatic["uv"],
        fit_mask=automatic["fit_mask"], contacts=features["contacts"],
        feet_xy_m=[r["foot_xy"] or [None, None] for r in features["rows"]], terminal=features["terminal"],
        source="Same automatic inputs and supplied events as the frozen broadcast development records")
    camera, observations, mask = from_bundle(bundle)
    # The first node of a left-censored clip is an artificial clip boundary,
    # not an observed racket contact. The crossing may precede the clip.
    confirmed_returns = tuple(range(1 if features["left_censored"] else 0, len(observations.contacts)-1))
    reference, _ = inputs_for_score(tag, features)
    active = (observations.times_s >= features["contacts"][0]["time_s"]-1e-7)&(
              observations.times_s <= features["terminal"]["time_s"]+1e-7)
    scoring = active&(np.arange(len(active))%4 == 2)&np.isfinite(reference).all(axis=1)
    assert not (scoring&mask).any()
    rows = []
    with threadpool_limits(limits=1):
        for method in ("feet_posture_white", "bvp_mixture", "bvp_mixture_net"):
            audit = {}
            start = time.perf_counter()
            row = dict(tag=tag, method=method, source_times_s=observations.times_s.tolist(),
                       contacts=features["contacts"], terminal=features["terminal"], planned=int(active.sum()),
                       holdout_planned=int(scoring.sum()), left_censored=features["left_censored"],
                       confirmed_return_indices=list(confirmed_returns))
            try:
                if method.startswith("bvp"):
                    fit = fit_bvp_rally(camera, observations, mask, use_terminal=True, audit=audit,
                        confirmed_crossings=confirmed_returns if method.endswith("net") else ())
                else:
                    fit = fit_depth2_rally(camera, observations, mask, method=method, use_terminal=True)
                predicted, _ = fit.predict(observations.times_s)
                valid = np.isfinite(predicted).all(axis=1)
                image = np.full_like(reference, np.nan)
                image[valid] = camera.project(predicted[valid])
                used = valid&scoring
                net = [crossing(fit.launches[j], fit.k[j], duration)
                       for j, duration in enumerate(np.diff(fit.contact_times_s))]
                seams = [float(np.linalg.norm(flight_states(fit.launches[j], [dt], fit.k[j])[0, :3]-fit.launches[j+1, :3]))
                         for j, dt in enumerate(np.diff(fit.contact_times_s))]
                row.update(status="ok" if np.all(valid[active]) else "partial", available=int(np.sum(valid&active)),
                    holdout_available=int(used.sum()), holdout_sse=float(np.sum((image[used]-reference[used])**2)),
                    position_m=finite_values(predicted), image_prediction_px=finite_values(image),
                    segment_status=fit.segment_status, contact_times_s=fit.contact_times_s.tolist(),
                    launches=fit.launches.tolist(), k=fit.k.tolist(), maximum_seam_m=max(seams), net=net,
                    confirmed_returns=len(confirmed_returns),
                    confirmed_above_net=sum(net[j]["status"] == "above_net" for j in confirmed_returns),
                    terminal_kind=fit.terminal_kind, terminal_time_s=fit.terminal_time_s, audit=audit)
            except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                row.update(status="failed", available=0, holdout_available=0, reason=str(exc), audit=audit)
            row["elapsed_s"] = time.perf_counter()-start
            rows.append(row)
            print(tag, method, row["status"], row["available"], round(row["elapsed_s"], 2), flush=True)
    common = scoring.copy()
    for row in rows:
        common &= np.isfinite(np.asarray(row.get("image_prediction_px", np.full_like(reference, np.nan)), float)).all(axis=1)
    for row in rows:
        if "image_prediction_px" in row:
            image = np.asarray(row["image_prediction_px"], float)
            row.update(common_holdout=int(common.sum()), common_holdout_sse=float(np.sum((image[common]-reference[common])**2)))
    return dict(tag=tag, rows=rows, camera=camera.to_dict(),
        input_hashes={str(p.relative_to(ROOT)).replace("\\", "/"):source_digest(p) for p in [path, OUT/"features"/(tag+".json")]})


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(work, TAGS))
    files = ["scripts/depth9_bvp_broadcast.py", "badminton/bvp_rally.py", "badminton/bvp_flight.py"]
    write_json(DEST/"results.json", dict(results=results, source_hashes={p:source_digest(ROOT/p) for p in files},
        statement="No 3D truth in broadcast footage. Same-input BVP comparison and separate ordinary-return soft-factor ablation. The artificial first node of left-censored clips is excluded from confirmed passage facts. Hard 100% passage is not asserted."))


if __name__ == "__main__":
    main()
