"""Observed-Hessian diagnostics for the unchanged depth2 objective.

Only the local integration changes. MAP states, priors, input data and physical
scales stay identical. Bounded clock directions may have negative curvature;
the unbounded conditional state block must be positive definite.
"""

from dataclasses import replace

import numpy as np
from scipy.special import logsumexp

from .depth2_rally import _bounded_clock, _foot_model, _support_between_neighbours
from .depth3_rally import _ClockLikelihood
from .flight import DEFAULT_DRAG
from .rally import fit_rally


def hessian(likelihood,opt,correlated,step=2e-4):
    problem=likelihood.problem
    scale=problem.scale
    def gradient(x):
        residual=likelihood.evaluate(x,False,correlated)
        jac=likelihood.evaluate(x,True,correlated)*scale
        return jac.T@residual
    columns=[]
    for delta in np.diag(step*scale):
        columns.append((gradient(opt.x+delta)-gradient(opt.x-delta))/(2*step))
    raw=np.column_stack(columns)
    return .5*(raw+raw.T),float(np.linalg.norm(raw-raw.T)/max(np.linalg.norm(raw),1e-15))


def quadratic_box(problem,opt,H):
    """Integrate clocks in their actual box after analytic conditional state integration."""
    d=problem.tv
    gradient=(opt.jac*problem.scale).T@opt.fun
    A=H[:d,:d]
    B=H[:d,d:]
    C=H[d:,d:]
    gs,gt=gradient[:d],gradient[d:]
    # A Cholesky failure is reported; no negative eigenvalues are silently clipped.
    np.linalg.cholesky(A)
    inverse_g=np.linalg.solve(A,gs)
    inverse_B=np.linalg.solve(A,B)
    schur=C-B.T@inverse_B
    linear=gt-B.T@inverse_g
    nt=H.shape[0]-d
    if nt:
        low=(problem.low[d:]-opt.x[d:])/problem.scale[d:]
        high=(problem.high[d:]-opt.x[d:])/problem.scale[d:]
        if nt>3:
            raise ValueError("This diagnostic supports at most three clock dimensions")
        nodes,weights=np.polynomial.legendre.leggauss(28)
        points=np.array(np.meshgrid(*[.5*((hi-lo)*nodes+hi+lo) for lo,hi in zip(low,high)],
                                    indexing="ij")).reshape(nt,-1).T
        log_weight=sum(np.meshgrid(*[np.log(.5*(hi-lo)*weights) for lo,hi in zip(low,high)],indexing="ij")).ravel()
        lp=log_weight-points@linear-.5*np.einsum("ni,ij,nj->n",points,schur,points)
        log_z=logsumexp(lp)
        mean_time=np.exp(lp-log_z)@points
    else:
        mean_time=np.empty(0)
        log_z=0.
    mean_state=-inverse_g-inverse_B@mean_time
    center=opt.x+problem.scale*np.r_[mean_state,mean_time]
    log_mass=-opt.cost+.5*gs@inverse_g-.5*np.linalg.slogdet(A)[1]+log_z-.5*nt*np.log(2*np.pi)
    clipped=np.clip(center,problem.low,problem.high)
    return clipped,float(log_mass),dict(state_min_eigenvalue=float(np.linalg.eigvalsh(A)[0]),
               time_schur_eigenvalues=np.linalg.eigvalsh(schur).tolist(),
               clipped_nonclock_coordinates=int(np.count_nonzero(center[:d]!=clipped[:d])))


def fit_curvature(camera,observations,fit_mask,*,mode="observed",audit=None):
    info={} if audit is None else audit
    corrected,evidence=_foot_model(camera,observations)
    covariance=np.eye(2)*2.5**2 if observations.covariance_px2 is None else observations.covariance_px2
    corrected=replace(corrected,covariance_px2=covariance+np.eye(2)*1.5**2)
    def solve(problem,budget):
        likelihood=_ClockLikelihood(problem)
        clean=likelihood.fit(problem.x0,False,budget)
        correlated=likelihood.fit(clean.x,True,budget)
        opts=[clean,correlated]
        means,masses=[],[]
        branches=[]
        for branch,opt in enumerate(opts):
            flag=bool(branch)
            J=opt.jac*problem.scale
            GN=J.T@J
            old_mean,old_mass=_bounded_clock(problem,opt)
            gn_mean,gn_mass,gn_info=quadratic_box(problem,opt,GN)
            H,asymmetry=hessian(likelihood,opt,flag)
            Hhalf,_=hessian(likelihood,opt,flag,step=1e-4)
            diag=dict(correlated=flag,cost=float(opt.cost),map=opt.x.tolist(),
                      parameter_scales=problem.scale.tolist(),
                      gn_eigenvalues=np.linalg.eigvalsh(GN).tolist(),
                      observed_eigenvalues=np.linalg.eigvalsh(H).tolist(),
                      relative_hessian_difference=float(np.linalg.norm(H-GN)/np.linalg.norm(GN)),
                      finite_difference_asymmetry=asymmetry,
                      step_halving_relative_change=float(np.linalg.norm(H-Hhalf)/np.linalg.norm(H)),
                      gn_replication_max_parameter_delta=float(np.max(abs(old_mean-gn_mean))),
                      gn_replication_log_evidence_delta=float(gn_mass-old_mass),
                      active_clock_indices=np.flatnonzero((opt.x[problem.tv:]-problem.low[problem.tv:]<1e-7)|
                          (problem.high[problem.tv:]-opt.x[problem.tv:]<1e-7)).tolist())
            if mode=="observed":
                try:
                    mean,mass,details=quadratic_box(problem,opt,H)
                    diag.update(used_observed_hessian=True,quadratic=details)
                except np.linalg.LinAlgError:
                    mean,mass=gn_mean,gn_mass
                    diag.update(used_observed_hessian=False,fallback="Conditional state Hessian is not positive definite")
            else:
                mean,mass=gn_mean,gn_mass
                diag.update(used_observed_hessian=False,quadratic=gn_info)
            masses.append(mass-likelihood.log_normalizer(opt.x,flag))
            means.append(mean)
            branches.append(diag)
        weights=np.exp(masses-logsumexp(masses))
        mean=weights@np.array(means)
        clean.x=mean
        residuals=[likelihood.evaluate(mean,False,bool(b)) for b in range(2)]
        clean.cost=float(-logsumexp([-.5*r@r-likelihood.log_normalizer(mean,bool(b))
                                     for b,r in enumerate(residuals)])+np.log(2))
        clean.message="Bounded-clock local integration with "+mode+" curvature"
        info.update(mode=mode,branches=branches,branch_probabilities=weights.tolist())
        return clean
    result=fit_rally(camera,corrected,fit_mask,fixed_k=DEFAULT_DRAG,use_terminal=False,robust=False,
                     contact_evidence=evidence,constrained_solver=solve)
    return _support_between_neighbours(camera,corrected,fit_mask,result)
