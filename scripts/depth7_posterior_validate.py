"""Check the actual importance-proposal density against SciPy distributions."""
from hashlib import sha256
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, multivariate_t
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT, create_case
from badminton.depth7_posterior import Proposal, setup
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest


def main():
    cfg=read(ROOT/"configs/depth7/posterior.json")
    case=create_case(87001,"manual_clean")
    audits=[]
    with threadpool_limits(limits=1):
        p,likelihood=setup(case.camera,case.observations,case.fit_mask)
        for correlated in (False,True):
            opt=likelihood.fit(p.x0,correlated,180)
            guide=Proposal(likelihood,opt,correlated,cfg)
            x,logq=guide.draw(6,104087)
            maximum=0.
            for state,expected in zip(x,logq):
                clock=state[p.tv:]
                coord=np.floor((clock-guide.low)/guide.width).astype(int)
                index=np.flatnonzero(np.all(guide.coordinates==coord,axis=1))
                assert len(index)==1
                i=int(index[0])
                model=guide.cells[guide.cell_ids[i]]
                center=model["pivot"]+model["drift"]@(clock-model["clock"])
                covariance=model["root"]@model["root"].T
                fraction=cfg["student_state_proposal_mass"]
                terms=[np.log1p(-fraction)+multivariate_normal.logpdf(state[:p.tv],mean=center,cov=covariance),
                       np.log(fraction)+multivariate_t.logpdf(state[:p.tv],loc=center,
                           shape=covariance*cfg["student_scale"]**2,df=cfg["student_df"])]
                independent=np.log(guide.prob[i])-np.log(guide.width).sum()+logsumexp(terms)
                maximum=max(maximum,abs(float(independent-expected)))
            assert maximum<1e-5
            audits.append(dict(correlated=correlated,samples_checked=len(x),
                               maximum_log_density_difference=maximum,
                               clock_probability_sum=float(guide.prob.sum())))
    rows=read(ROOT/"results/depth7/posterior/summary.json")
    choices=[]
    for row in rows:
        path=ROOT/f"results/depth7/posterior/{row['stage']}/{row['seed']}_{row['sign']:+d}.npz"
        with np.load(path,allow_pickle=False) as data:
            w=data["weights"]
            assert np.isfinite(w).all() and np.all(w>=0) and np.isclose(w.sum(),1.)
            np.testing.assert_allclose(1/(w@w),row["ess"],rtol=1e-12)
            np.testing.assert_allclose(w.max(),row["maximum_weight"],rtol=1e-12)
            choices.append(dict(seed=row["seed"],sign=row["sign"],stage=row["stage"],samples=len(w),
                                input_raw_sha256=sha256(path.read_bytes()).hexdigest()))
    write_json(ROOT/"results/depth7/posterior/numerical-audit.json",dict(proposal_density=audits,saved_weights=choices,
        source_hashes={s:source_digest(ROOT/s) for s in ["scripts/depth7_posterior_validate.py",
            "badminton/depth7_posterior.py","configs/depth7/posterior.json"]},
        limit="Correct proposal weights and finite diagnostics do not prove that remote posterior modes were visited."))


if __name__=="__main__":
    main()
