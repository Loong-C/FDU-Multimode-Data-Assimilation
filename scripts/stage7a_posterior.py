"""Four-chain audit of a three-stroke MAP's conditional uncertainty."""
import json
from time import perf_counter

import numpy as np
from badminton.posterior_sampling import _diagnostics
from badminton.rally import RallyObservations, TerminalEvent, _RallyProblem, fit_rally
from badminton.reconstruct import ROOT, write_json
from scripts.stage7a_simulation import generate


def main():
    # The first frozen seed, with a net terminal and known generating k. Sample
    # the exact bounded penalized density used by the joint least-squares MAP.
    source, _ = generate(7311,"net_collision")
    end = TerminalEvent("net",source.terminal_nominal,"synthetic noisy net",.04)
    obs = RallyObservations(source.t,source.uv,source.contacts,source="synthetic A",
                            feet_xy_m=source.feet,terminal=end)
    fit = fit_rally(source.camera,obs,~source.hold)
    p = _RallyProblem(source.camera,obs,~source.hold,True,"fixed",.217,True,True,fit)
    centre = p.x0
    residual,jac,_,jp = p.evaluate(centre,True)
    np.testing.assert_allclose(.5*residual@residual,fit.cost,rtol=1e-7)
    _,sv,vt=np.linalg.svd(jac,full_matrices=False)
    factor=vt.T/sv
    dimension=len(centre)
    def target(z):
        x=centre+factor@z
        if np.any(x<p.low) or np.any(x>p.high):
            return -np.inf
        r=p.evaluate(x,False)[0]
        return -.5*(r@r)
    def log_q(z):
        return -.5*(dimension+8)*np.log1p((z@z)/8)
    tic=perf_counter()
    warm,draws=400,1400
    paths,logs,accepted=[],[],[]
    for seed in np.random.SeedSequence(77101).spawn(4):
        rng=np.random.default_rng(seed)
        for _ in range(500):
            z=rng.normal(size=dimension)
            lp=target(z)
            if np.isfinite(lp):
                break
        else:
            raise RuntimeError("Could not initialize in the bounded rally posterior")
        chain,values,count=[],[],0
        for i in range(-warm,draws):
            if rng.uniform()<.75:
                other=rng.normal(size=dimension)/np.sqrt(rng.chisquare(8)/8)
                correction=log_q(z)-log_q(other)
            else:
                other=z+2.38/np.sqrt(dimension)*rng.normal(size=dimension)
                correction=0.
            new=target(other)
            if np.log(rng.uniform())<new-lp+correction:
                z,lp=other,new
                count+=int(i>=0)
            if i>=0:
                chain.append(centre+factor@z)
                values.append(lp)
        paths.append(chain)
        logs.append(values)
        accepted.append(count/draws)
    paths,logs=np.array(paths),np.array(logs)
    diag=np.array([_diagnostics(x) for x in np.moveaxis(np.concatenate([paths,logs[:,:,None]],axis=-1),2,0)])
    times=p.nominal[p.vary]+paths[:,:,p.tv:p.kv]
    intervals=np.quantile(times.reshape(-1,len(p.vary)),[.05,.5,.95],axis=0)
    out=ROOT/"results/stage7a/posterior"
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"chains.npz",parameters=paths,log_posterior=logs)
    good=bool(diag[:,0].max()<1.01 and diag[:,1:].min()>=400)
    write_json(out/"diagnostics.json",dict(case="7311/net_collision",conditional_on="known camera, k, event identities and terminal net classification",chains=4,
               warmup_per_chain=warm,draws_per_chain=draws,seed=77101,wall_s=perf_counter()-tic,
               acceptance=accepted,max_rhat=float(diag[:,0].max()),min_bulk_ess=float(diag[:,1].min()),
               min_tail_ess=float(diag[:,2].min()),interval_status="converged" if good else "diagnostic_only",
               map_times_s=fit.contact_times_s.tolist(),map_time_sd_s=fit.contact_time_sd_s.tolist(),
               time_q05_median_q95_s=intervals.tolist()))


if __name__=="__main__":
    main()
