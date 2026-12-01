"""Shared rally log-drag plus independent shot effects under an externally fixed prior."""
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .depth2_rally import _foot_model, _solve, _support_between_neighbours, fit_depth2_rally
from .depth3_rally import _ClockLikelihood
from .flight import DEFAULT_DRAG
from .rally import fit_rally


@lru_cache(maxsize=1)
def config():
    return json.loads((Path(__file__).resolve().parents[1]/"configs/depth4/rally-drag.json").read_text())


class _DragPrior:
    """Replace the stock independent prior, leaving all trajectory likelihood rows intact."""

    def __init__(self,problem,covariance):
        if problem.obs.audio or problem.passages:
            raise ValueError("This synthetic comparison expects no audio or passage factors")
        self.problem=problem
        self.whiten=np.linalg.inv(np.linalg.cholesky(covariance))
        self.center=np.log(problem.fixed_k)

    def __getattr__(self,name):
        return getattr(self.problem,name)

    @property
    def time_sd(self):
        return self.problem.time_sd

    @time_sd.setter
    def time_sd(self,value):
        self.problem.time_sd=value

    def evaluate(self,x,derivative):
        residual,jac,position,position_j=self.problem.evaluate(x,derivative)
        count=self.d-self.kv
        dev=x[self.kv:]-self.center
        # The sealed rally model emits the log-k prior after position/time
        # and terminal terms. No audio or crossing terms follow in this study.
        if not np.allclose(residual[-count:],dev/.35,rtol=1e-12,atol=1e-12):
            raise RuntimeError("Unrecognized stock drag-prior row layout")
        residual[-count:]=self.whiten@dev
        if derivative:
            jac[-count:,self.kv:]=self.whiten
        return residual,jac,position,position_j


def _scales(method):
    cfg=config()
    if method=="shared_wide":
        return "shared",0.,cfg["transfer_log_sd"]
    within=cfg["independent_log_sd"] if method=="independent_external" else cfg["within_log_sd"]
    between={"independent_external":0.,"independent_within":0.,"hierarchical_dates":cfg["between_log_sd"],
             "hierarchical_transfer":cfg["transfer_log_sd"]}[method]
    return "per_stroke",within,between


def _information(p,x,prior):
    # Evaluate the ordinary pixel model at the returned point; after projecting
    # out all nuisance columns the remaining information includes all non-drag
    # state, foot and posture constraints, not just the pixels.
    jac=_ClockLikelihood(p).evaluate(x,True,False)
    other=jac[:,:p.kv]
    drag=jac[:,p.kv:]
    projected=drag-other@np.linalg.lstsq(other,drag,rcond=1e-10)[0]
    data=projected.T@projected-p.whiten.T@p.whiten
    root=np.linalg.cholesky(prior)
    vals=np.linalg.eigvalsh(root.T@(.5*(data+data.T))@root)
    posterior=np.linalg.inv(projected.T@projected)
    return dict(prior_scaled_information=vals.tolist(),effective_drag_dimensions=float(np.sum(vals/(1+vals))),
                conditional_laplace_log_k_sd=np.sqrt(np.diag(posterior)).tolist())


def fit_depth4_drag(camera,obs,fit_mask,*,method,fixed_k=DEFAULT_DRAG,audit=None):
    if method=="baseline":
        return fit_rally(camera,obs,fit_mask,fixed_k=fixed_k,use_terminal=False)
    if method=="fixed":
        return fit_depth2_rally(camera,obs,fit_mask,method="feet_posture_white",fixed_k=fixed_k,use_terminal=False)
    mode,within,between=_scales(method)
    n=1 if mode=="shared" else len(obs.contacts)
    covariance=within**2*np.eye(n)+between**2*np.ones((n,n))
    corrected,feet=_foot_model(camera,obs)
    pixel_cov=np.eye(2)*2.5**2 if obs.covariance_px2 is None else obs.covariance_px2
    corrected=replace(corrected,covariance_px2=pixel_cov+1.5**2*np.eye(2))
    def solve(problem,budget):
        p=_DragPrior(problem,covariance)
        opt=_solve(p,budget,bias_scale=4.,choose=True,time_fraction=0.,average=True,
                   drag_sigma=None,floor=0.,posture=True,replace_foot=False,land_prior=False)
        if audit is not None:
            log_devs=opt.x[p.kv:]-np.log(fixed_k)
            common=(log_devs[0] if mode=="shared" else
                    between**2/(within**2+n*between**2)*np.sum(log_devs))
            audit.update(within_log_sd=within,between_log_sd=between,
                         posterior_common_log_offset=float(common),**_information(p,opt.x,covariance))
        return opt
    result=fit_rally(camera,corrected,fit_mask,drag=mode,fixed_k=fixed_k,use_terminal=False,robust=False,
                     contact_evidence=feet,constrained_solver=solve)
    return _support_between_neighbours(camera,corrected,fit_mask,result)
