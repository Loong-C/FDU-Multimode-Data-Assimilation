"""Equal-prior model comparison for a fixed drag and the historical log-drag random effects."""
from copy import copy
from dataclasses import replace

import numpy as np
from scipy.special import expit,logsumexp

from .depth2_rally import _bounded_clock,_foot_model,_support_between_neighbours
from .depth3_rally import _ClockLikelihood
from .depth4_drag import _DragPrior,_scales
from .flight import DEFAULT_DRAG
from .rally import fit_rally


def normalized_log_mass(problem,scaled_mass,covariance=None):
    """Convert a determinant in scaled parameter coordinates to the physical-measure integral."""
    # The bounded-clock routine omits the Gaussian volume (2*pi)^(d/2)
    # and computes the determinant after x = mean + scale * y.
    log_volume=.5*len(problem.scale)*np.log(2*np.pi)+np.log(problem.scale).sum()
    log_prior_norm=0.
    if covariance is not None:
        sign,logdet=np.linalg.slogdet(covariance)
        if sign!=1:
            raise ValueError("Log-drag prior must be positive definite")
        # The state uses log(k); this density and the integral are both in log(k).
        log_prior_norm=-.5*(len(covariance)*np.log(2*np.pi)+logdet)
    return float(scaled_mass+log_volume+log_prior_norm)


def _deviance(likelihood,x):
    energy=[]
    for correlated in (False,True):
        e=likelihood.evaluate(x,False,correlated)
        energy.append(-.5*(e@e)-likelihood.log_normalizer(x,correlated))
    return float(np.log(2.)-logsumexp(energy))


def mixture_rally(camera,observations,mask):
    corrected,feet=_foot_model(camera,observations)
    corrected=replace(corrected,covariance_px2=observations.covariance_px2+1.5**2*np.eye(2))
    n=len(observations.contacts)
    _,within,between=_scales("hierarchical_dates")
    slab=within**2*np.eye(n)+between**2*np.ones((n,n))
    meta,models,estimates={}, {}, {}
    def native(mode,solver):
        fit=fit_rally(camera,corrected,mask,fixed_k=DEFAULT_DRAG,drag=mode,use_terminal=False,robust=False,
                      contact_evidence=feet,constrained_solver=solver)
        return _support_between_neighbours(camera,corrected,mask,fit)
    for label,mode,cov in (("fixed","fixed",None),("slab","per_stroke",slab)):
        def solve(problem,budget):
            p=problem if cov is None else _DragPrior(problem,cov)
            likelihood=_ClockLikelihood(p)
            clean=likelihood.fit(p.x0,False,budget)
            correlated=likelihood.fit(clean.x,True,budget)
            if not clean.success or not correlated.success:
                raise RuntimeError(f"{label} noise-branch optimization did not converge")
            logs,means,details=[],[],[]
            for corr,opt in enumerate((clean,correlated)):
                mean,z=_bounded_clock(p,opt)
                log_norm=likelihood.log_normalizer(opt.x,bool(corr))
                mass=normalized_log_mass(p,z,cov)-log_norm
                logs.append(mass)
                means.append(mean)
                nontime=np.r_[np.arange(p.tv),np.arange(p.kv,p.d)]
                margin=np.minimum((opt.x-p.low)/p.scale,(p.high-opt.x)/p.scale)
                details.append(dict(noise="coherent" if corr else "independent",raw_scaled_log_mass=z,
                    physical_volume_and_prior_log_constant=normalized_log_mass(p,0.,cov),
                    pixel_covariance_log_normalizer=log_norm,log_mass=mass,nfev=opt.nfev,
                    smallest_nontime_parameter_margin_scaled=float(margin[nontime].min())))
            total=logsumexp(logs)
            mix=np.exp(logs-total)
            x=mix@np.array(means)
            result=copy(clean)
            result.x=x
            result.cost=_deviance(likelihood,x)
            result.nfev=clean.nfev+correlated.nfev
            result.message="Bounded-clock average inside one drag hypothesis"
            models[label]=result
            meta[label]=dict(log_evidence=total-np.log(2.),coherent_probability=mix[1],branches=details)
            return result
        estimates[label]=native(mode,solve)
    pslab=float(expit(meta["slab"]["log_evidence"]-meta["fixed"]["log_evidence"]))
    fixed_common=np.r_[models["fixed"].x,np.repeat(np.log(DEFAULT_DRAG),n)]
    avg=(1.-pslab)*fixed_common+pslab*models["slab"].x
    def decision(problem,budget):
        result=copy(models["slab"])
        result.x=avg
        # Report a deviance at this physical state for API compatibility. It is
        # conditional on the slab, and does not enter the between-model odds.
        result.cost=_deviance(_ClockLikelihood(_DragPrior(problem,slab)),avg)
        result.nfev=models["slab"].nfev+models["fixed"].nfev
        result.message="Physical parameter mean over fixed and historical per-stroke log drag"
        return result
    estimates["mixture"]=native("per_stroke",decision)
    meta["slab_probability"]=pslab
    return estimates,meta
