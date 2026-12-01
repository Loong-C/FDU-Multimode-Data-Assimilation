"""Integrate distinct ownership cells when observed ball centres fall inside manual hit windows."""
from itertools import product

import numpy as np
from scipy.special import logsumexp

from .depth2_rally import _bounded_clock


def clock_cells(likelihood,budget,audit):
    p=likelihood.problem
    if len(p.vary)>3:
        raise ValueError("Clock-cell integration supports up to three uncertain contacts")
    tv,kv=p.tv,p.kv
    low,high=p.low.copy(),p.high.copy()
    intervals=[]
    for col,j in enumerate(p.vary,start=tv):
        offsets=p.t-p.nominal[j]
        interior=offsets[(offsets>low[col]+1e-8)&(offsets<high[col]-1e-8)]
        boundaries=np.r_[low[col],np.unique(interior),high[col]]
        intervals.append(list(zip(boundaries[:-1],boundaries[1:])))
    cells=list(product(*intervals))
    if len(cells)>64:
        raise ValueError("Too many order cells to enumerate in this local diagnostic")
    modes=[]
    means=[]
    masses=[]
    components=[]
    try:
        for k,cell in enumerate(cells):
            if cell:
                # Avoid exactly assigning a frame on the ownership boundary
                # to the adjacent branch during a bounded optimization.
                lo,hi=np.asarray(cell).T
                p.low[tv:kv]=lo+1e-10
                p.high[tv:kv]=hi-1e-10
            init=p.x0.copy()
            init[tv:kv]=.5*(p.low[tv:kv]+p.high[tv:kv])
            for correlated in (False,True) if likelihood.groups else (False,):
                mode=likelihood.fit(init,correlated,budget)
                if not mode.success:
                    continue
                mean,logp=_bounded_clock(p,mode)
                logp-=likelihood.log_normalizer(mode.x,correlated)
                means.append(mean)
                masses.append(logp)
                modes.append(mode)
                components.append(dict(order_cell=k,coherent=correlated,map_cost=float(mode.cost)))
                if not correlated:
                    init=mode.x
    finally:
        p.low[:],p.high[:]=low,high
    if not modes:
        raise RuntimeError("All event ownership cells failed")
    weights=np.exp(np.asarray(masses)-logsumexp(masses))
    x=weights@np.asarray(means)
    result=modes[int(np.argmax(weights))]
    costs=[]
    for correlated in (False,True) if likelihood.groups else (False,):
        r=likelihood.evaluate(x,False,correlated)
        costs.append(-.5*r@r-likelihood.log_normalizer(x,correlated))
    result.x=x
    result.cost=float(-logsumexp(costs)+np.log(len(costs)))
    result.message="Posterior mean over bounded event ownership cells"
    audit.update(order_cells=len(cells),components=components,mixture_weights=weights.tolist(),branches=[])
    return result
