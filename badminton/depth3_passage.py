"""Moment conditioning of a local rally posterior on separately confirmed net passages."""
from functools import lru_cache

import numpy as np
from scipy.special import logsumexp,ndtri
from scipy.stats import qmc

from .court import DOUBLES_HALF_WIDTH, net_height
from .posterior import flight_states


def _bounded_covariance(problem,opt):
    """Match clock-truncated second moments using the same local Gaussian as depth2."""
    J=opt.jac*problem.scale
    U,s,vt=np.linalg.svd(J,full_matrices=False)
    root=vt.T/np.maximum(s,1e-12)
    cov=root@root.T
    if len(problem.vary):
        center=opt.x-problem.scale*(root@(U.T@opt.fun))
        cols=np.arange(problem.tv,problem.kv)
        sd=problem.scale[cols]
        lo,hi=(problem.low[cols]-center[cols])/sd,(problem.high[cols]-center[cols])/sd
        nodes,weights=np.polynomial.legendre.leggauss(28)
        grid=np.array(np.meshgrid(*[.5*((b-a)*nodes+a+b) for a,b in zip(lo,hi)],indexing="ij")).reshape(len(cols),-1).T
        logw=sum(np.meshgrid(*[np.log(.5*(b-a)*weights) for a,b in zip(lo,hi)],indexing="ij")).ravel()
        sub=cov[np.ix_(cols,cols)]
        A=np.linalg.solve(sub,cov[cols]).T
        logw-=.5*np.einsum("ij,jk,ik->i",grid,np.linalg.inv(sub),grid)
        weight=np.exp(logw-logsumexp(logw))
        centered=grid-weight@grid
        cov+=A@(centered.T@(weight[:,None]*centered)-sub)@A.T
    return cov*np.outer(problem.scale,problem.scale)


def margins(problem,x,known):
    tau,vel,k=problem.unpack(x)
    p=x[:3].copy()
    out=[]
    for j in range(len(tau)-1):
        dt=tau[j+1]-tau[j]
        times=np.linspace(0,dt,81) if j in known else [dt]
        points=flight_states(np.r_[p,vel[j]],times,k[j])[:,:3]
        if j in known:
            xy=problem.obs.feet_xy_m[[j,j+1],0]
            sign=np.sign(xy[0]-xy[1]) if np.isfinite(xy).all() else np.sign(points[0,0]-points[-1,0])
            ordered=points[::-1] if points[0,0]>points[-1,0] else points
            y=np.interp(0.,ordered[:,0],ordered[:,1])
            z=np.interp(0.,ordered[:,0],ordered[:,2])
            out.extend((sign*points[0,0],-sign*points[-1,0],DOUBLES_HALF_WIDTH-y,
                        DOUBLES_HALF_WIDTH+y,z-net_height(np.clip(y,-DOUBLES_HALF_WIDTH,DOUBLES_HALF_WIDTH))))
        p=points[-1]
    return np.asarray(out)


@lru_cache(maxsize=12)
def _normal_sample(rank):
    return ndtri(qmc.Sobol(rank,scramble=True,seed=418572).random_base2(14))


def condition(problem,opt,mean,known):
    """Linearize passage margins, integrate their joint Gaussian, transport the mean shift."""
    base=margins(problem,mean,known)
    if not len(base):
        return mean,1.
    G=np.empty((len(base),len(mean)))
    for i in range(len(mean)):
        step=1e-5*max(.01,abs(mean[i]))
        dx=np.eye(len(mean))[i]*step
        G[:,i]=(margins(problem,mean+dx,known)-margins(problem,mean-dx,known))/(2*step)
    cov=_bounded_covariance(problem,opt)
    projected=G@cov@G.T
    eig,vec=np.linalg.eigh(projected)
    good=eig>1e-12*max(1.,np.max(eig))
    if not good.any():
        return mean,float(np.all(base>=0))
    root=vec[:,good]*np.sqrt(eig[good])
    deviations=_normal_sample(int(good.sum()))@root.T
    deviations-=deviations.mean(axis=0)
    allowed=np.all(deviations+base>=0,axis=1)
    probability=float(allowed.mean())
    if not allowed.any():
        return mean,0.
    if allowed.all():
        return mean,1.
    shift=cov@G.T@((vec[:,good]/eig[good])@vec[:,good].T)@deviations[allowed].mean(axis=0)
    return np.clip(mean+shift,problem.low,problem.high),probability
