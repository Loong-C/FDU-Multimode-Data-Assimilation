"""Measure left-only shared and per-flight drag on previously evaluated NYCU batches."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize_scalar

from stage65_nycu import ROOT, RAW, fit_map, PosteriorModel, reference, score_trial, stream
from badminton.reconstruct import write_json


OUT = ROOT / "results/stage7a/stereo"
CONFIG = json.loads((ROOT / "configs/stage7/stereo.json").read_text(encoding="utf-8"))
SIX = ROOT / "results/stage65/nycu"


def fit_group(raw, ids):
    """Profile six feasible left-only MAPs; the shared parameter has one prior."""
    inputs = []
    for trial in ids:
        cam, _, t, seen, pixels = stream(raw/trial, "L")
        inputs.append((cam.ideal,t[seen],cam.rectify(pixels[seen])))
    mu, sd = np.log(CONFIG["k"]), CONFIG["log_k_prior_sd"]

    @lru_cache(maxsize=64)
    def profile(log_k):
        k = np.exp(log_k)
        xs, total = [], .5*((log_k-mu)/sd)**2
        for cam, t, uv in inputs:
            model = PosteriorModel(cam,t,uv, fixed_k=k, sigma_px=CONFIG["pixel_scale"],
                                   robust_scale=CONFIG["robust_transition"])
            fit = fit_map(model,max_nfev=250)
            xs.append(fit.x.tolist())
            total -= model.log_prob(fit.x)
        return total, xs

    tic = perf_counter()
    solution = minimize_scalar(lambda x: profile(x)[0], method="bounded",
                               bounds=(mu-6*sd,mu+6*sd), options={"xatol":2e-4})
    if not solution.success:
        raise ValueError(solution.message)
    _, xs = profile(solution.x)
    fits = {trial: {"shared":dict(status="ok",theta=x,k_m_inv=float(np.exp(solution.x)))} for trial,x in zip(ids,xs)}
    wall = perf_counter()-tic
    for trial, (cam,t,uv) in zip(ids,inputs):
        model = PosteriorModel(cam,t,uv,sigma_px=CONFIG["pixel_scale"], robust_scale=CONFIG["robust_transition"],
                               k_prior_median=CONFIG["k"],log_k_sd=sd)
        try:
            fit = fit_map(model,max_nfev=1500)
            fits[trial]["per_stroke"] = dict(status="ok",theta=fit.x[:6].tolist(),k_m_inv=float(np.exp(fit.x[6])))
        except (ValueError,RuntimeError) as e:
            fits[trial]["per_stroke"] = dict(status="failed",reason=str(e))
    return fits,dict(ids=ids,shared_k=float(np.exp(solution.x)),profile_evaluations=solution.nfev,wall_s=wall)


def run(raw, out):
    old = json.loads((SIX/"blind-fits.json").read_text(encoding="utf-8"))
    ids = [f"{i:03d}" for i in range(CONFIG["trials"][0],CONFIG["trials"][1]+1)]
    fits, batches = {}, []
    width = CONFIG["consecutive_batch_size"]
    for i in range(0,len(ids),width):
        batch = ids[i:i+width]
        try:
            xs, audit = fit_group(raw,batch)
        except (ValueError,RuntimeError) as exc:
            audit = dict(ids=batch,error=str(exc))
            xs = {key:{m:dict(status="failed",reason=str(exc)) for m in ("shared","per_stroke")} for key in batch}
        fits.update(xs)
        batches.append(audit)
    for key in ids:
        fits[key].update(fixed=old[key]["fixed_robust"],calibrated_fixed=old[key]["transfer_robust"])
    out.mkdir(exist_ok=True,parents=True)
    write_json(out/"left-fits.json",dict(batches=batches,fits=fits))
    results = {}
    config = json.loads((ROOT/"configs/stage65/nycu.json").read_text(encoding="utf-8"))
    for key in ids:
        t, xyz, right, seen, uv, _ = reference(raw/key,config)
        results[key]={m:score_trial(fit,t,xyz,right,seen,uv) for m,fit in fits[key].items()}
    from stage65_nycu import pool
    scores = [dict(scores=v) for v in results.values()]
    write_json(out/"scores.json",dict(cohort="previously used NYCU diagnostic",batches=batches,by_trial=results,
                                      pooled={m:pool(scores,m) for m in CONFIG["fit"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=RAW/"vicon_dataset")
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    run(args.raw,args.out)
