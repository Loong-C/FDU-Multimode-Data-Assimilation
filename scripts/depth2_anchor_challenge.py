"""Oracle observation-value experiment on the amplified-pixel challenge.

One independent spatial observation is held fixed when ball pixels move.
These simulated measurements are NOT available to the deployed estimator.
"""

import argparse
from dataclasses import replace
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT, create_case
from badminton.flight import DEFAULT_DRAG
from badminton.posterior import flight_states
from badminton.rally import fit_rally
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator, source_digest
from scripts.depth2_weak_pixels import amplified_direction


def augmented_solver(problem,max_nfev,at,observation,axes,sigma):
    def evaluate(x,derivative):
        residual,jac,contacts,jcontacts=problem.evaluate(x,derivative)
        tau,velocity,k=problem.unpack(x)
        j=int(np.searchsorted(tau,at,side="right")-1)
        initial=np.r_[np.zeros(3),velocity[j]]
        duration=at-tau[j]
        state=flight_states(initial,[duration],k[j])[0]
        p=contacts[j]+state[:3]
        extra=(p[axes]-observation[axes])/sigma
        if not derivative:
            return np.r_[residual,extra]
        gradient=jcontacts[j]-state[3:,None]*problem.tau_jac[j]
        for axis in range(3):
            moved=initial.copy()
            step=2e-5*max(1.,abs(initial[axis+3]))
            moved[axis+3]+=step
            gradient[:,3+3*j+axis]+=(flight_states(moved,[duration],k[j])[0,:3]-state[:3])/step
        return np.vstack([jac,gradient[axes]/sigma])
    return least_squares(lambda x:evaluate(x,False),problem.x0,jac=lambda x:evaluate(x,True),
                         bounds=(problem.low,problem.high),x_scale=problem.scale,max_nfev=max_nfev,
                         ftol=1e-7,xtol=1e-7,gtol=1e-6)


def fit(case,measurement):
    if measurement is None:
        return fit_estimator("baseline",case)
    at,point,axes,sigma=measurement
    return fit_rally(case.camera,case.observations,case.fit_mask,fixed_k=DEFAULT_DRAG,use_terminal=False,
                     constrained_solver=lambda p,n:augmented_solver(p,n,at,point,axes,sigma))


def run(seed):
    case=create_case(seed,"manual_clean")
    baseline=fit(case,None)
    direction,diagnostic=amplified_direction(case,baseline)
    prediction=baseline.predict(case.score_time)[0]
    last=np.flatnonzero(case.score_time>=case.observations.contacts[-1].latest_s+.08)
    locations={"early_first_flight":0,"early_last_flight":int(last[0]),
               "last_flight_apex":int(last[np.argmax(prediction[last,2])]),
               "last_observed_frame":len(prediction)-1}
    rng=np.random.default_rng(np.random.SeedSequence([seed,735013]))
    experiments={"baseline":None}
    records=[]
    for label,index in locations.items():
        sigma=.20
        measured=case.true_states[index,:3]+sigma*rng.normal(size=3)
        records.append(dict(location=label,time_s=float(case.score_time[index]),
                            measured_position_m=measured.tolist(),sigma_per_coordinate_m=sigma))
        for kind,axes in (("xyz",np.arange(3)),("height",np.array([2]))):
            experiments[kind+"_"+label]=(case.score_time[index],measured,axes,sigma)
    rows=[]
    for method,measurement in experiments.items():
        nominal=fit(case,measurement)
        base,status=nominal.predict(case.score_time)
        for sign in (-1,1):
            changed=replace(case,observations=replace(case.observations,uv=case.observations.uv+sign*3*direction))
            perturbed=fit(changed,measurement)
            pred,_=perturbed.predict(case.score_time)
            valid=np.isfinite(base).all(axis=1)&np.isfinite(pred).all(axis=1)
            n=int(valid.sum())
            delta=pred-base
            rows.append(dict(seed=seed,method=method,oracle=measurement is not None,amplitude_px=3,sign=sign,
                  planned=len(valid),available=n,
                  path_change_rms_m=float(np.linalg.norm(delta[valid])/np.sqrt(n)) if n else None,
                  maximum_point_change_m=float(np.max(np.linalg.norm(delta[valid],axis=1))) if n else None,
                  nominal_truth_rmse_m=float(np.linalg.norm(base[valid]-case.true_states[valid,:3])/np.sqrt(n)) if n else None,
                  perturbed_truth_rmse_m=float(np.linalg.norm(pred[valid]-case.true_states[valid,:3])/np.sqrt(n)) if n else None,
                  contact_shift_m=np.linalg.norm(perturbed.launches[:,:3]-nominal.launches[:,:3],axis=1).tolist()))
        print(seed,method,[(r["sign"],round(r["path_change_rms_m"],3) if r["path_change_rms_m"] is not None else None)
                           for r in rows[-2:]],flush=True)
    return rows,dict(seed=seed,measurements=records,diagnostic=diagnostic)


def plot(rows,output):
    methods=list(dict.fromkeys(r["method"] for r in rows))
    seeds=list(dict.fromkeys(r["seed"] for r in rows))
    values=np.array([[max(r["path_change_rms_m"] for r in rows if r["method"]==m and r["seed"]==s)
                      for s in seeds] for m in methods])
    fig=Figure(figsize=(10,5),layout="constrained")
    ax=fig.add_subplot()
    y=np.arange(len(methods))
    for i,seed in enumerate(seeds):
        ax.barh(y+(i-(len(seeds)-1)/2)*.35,values[:,i],height=.32,label=f"Development rally {seed}")
    ax.set_yticks(y,methods)
    ax.invert_yaxis()
    ax.set(xlabel="3D path RMS change under bounded 3 px weak-direction perturbation (m)",
           title="Oracle: one noisy spatial observation (0.20 m SD), fixed across refits")
    ax.legend()
    fig.savefig(output,dpi=160)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[87001,87018])
    parser.add_argument("--out",type=Path,default=ROOT/"results/depth2/simulation/anchor-challenge-oracle")
    args=parser.parse_args()
    if any(not 87001<=s<=87024 for s in args.seeds):
        raise ValueError("This oracle challenge uses development seeds only")
    args.out.mkdir(parents=True,exist_ok=True)
    rows,measurements=[],[]
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            data,info=run(seed)
            rows.extend(data)
            measurements.append(info)
    write_json(args.out/"runs.json",rows)
    write_json(args.out/"measurements.json",measurements)
    write_json(args.out/"protocol.json",dict(oracle=True,seeds=args.seeds,noise_seed_suffix=735013,
               source_sha=source_digest(Path(__file__)),baseline="frozen fit_rally",
               statement="Known-noise single measurement, supplied to both nominal and perturbed refits. No deployable accuracy claim."))
    plot(rows,args.out/"observation_value.png")


if __name__=="__main__":
    main()
