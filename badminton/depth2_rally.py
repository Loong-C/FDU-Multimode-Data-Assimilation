"""Strictly continuous manual-clock rally fits with short-flight correlated observation errors."""
from functools import partial
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import brentq, least_squares
from scipy.special import logsumexp,ndtr
from scipy.stats import chi2

from .flight import DEFAULT_DRAG
from .court import HALF_LENGTH,SINGLES_HALF_WIDTH
from .observations import StrokeObservations
from .posterior import fit_map, flight_states, landing_event, soft_l1_residual
from .rally import RallyFit, fit_rally


def _eligible(problem):
    # An interior short shot is between two independent neighbouring flight arcs.
    return [j for j in range(1,problem.n-1) if problem.nominal[j+1]-problem.nominal[j] < .55]


def _weights(problem, groups, x, bias_scale, floor=0.):
    tau = problem.unpack(x)[0]
    owner = np.searchsorted(tau,problem.t,side="right") - 1
    result = []
    for j in range(problem.n) if floor else groups:
        selected = np.flatnonzero(owner==j)
        if not len(selected) or (not floor and len(selected)<3):
            continue
        idx = (selected[:,None]*2 + [0,1]).ravel()
        W = problem.whitener[selected]
        sigma = np.median(np.sqrt(np.trace(np.linalg.inv(W) @ np.linalg.inv(W).transpose(0,2,1),axis1=1,axis2=2)/2))
        if floor:
            t=problem.t[selected]
            kernel=floor**2*(.5+np.exp(-abs(t[:,None]-t)/.12))
            if j in groups:
                kernel+=(bias_scale*sigma)**2
            gram=np.einsum("iac,jbc,ij->iajb",W,W,kernel).reshape(len(idx),len(idx))
            eig,U=np.linalg.eigh(np.eye(len(idx))+gram)
            transform=(U/np.sqrt(eig))@U.T
            logdet=np.log(eig).sum()
        else:
            G = W.reshape(-1,2) * (bias_scale*sigma)
            U, s, _ = np.linalg.svd(G,full_matrices=False)
            # Square root inverse of I + G G^T, and the corresponding log normalizer.
            transform = np.eye(len(idx)) - (U*(1.-1./np.sqrt(1+s*s))) @ U.T
            logdet = np.log1p(s*s).sum()
        result.append((idx,transform,logdet))
    return result


def _bounded_clock(problem,opt):
    """Laplace integral and posterior mean for a solution with bounded contact times."""
    J = opt.jac*problem.scale
    U,s,vt=np.linalg.svd(J,full_matrices=False)
    s=np.maximum(s,1e-12)
    root=vt.T/s
    cov=root@root.T
    step=-root@(U.T@opt.fun)
    center=opt.x+problem.scale*step
    log_mass=-opt.cost+.5*np.sum((U.T@opt.fun)**2)-np.log(s).sum()
    nt=len(problem.vary)
    if not nt:
        return np.clip(center,problem.low,problem.high),log_mass
    cols=problem.tv+np.arange(nt)
    sub=cov[np.ix_(cols,cols)]
    low=(problem.low[cols]-center[cols])/problem.scale[cols]
    high=(problem.high[cols]-center[cols])/problem.scale[cols]
    if nt<=3:
        # Dimensionless Gauss-Legendre integration on the annotated clock box.
        nodes,weights=np.polynomial.legendre.leggauss(28)
        coordinates=np.array(np.meshgrid(*[.5*((hi-lo)*nodes+hi+lo) for lo,hi in zip(low,high)],
                                         indexing="ij")).reshape(nt,-1).T
        log_w=sum(np.meshgrid(*[np.log(.5*(hi-lo)*weights) for lo,hi in zip(low,high)],indexing="ij")).ravel()
        precision=np.linalg.inv(sub)
        likelihood=log_w-.5*np.einsum("ij,jk,ik->i",coordinates,precision,coordinates)
        norm=logsumexp(likelihood)
        correction=np.exp(likelihood-norm)@coordinates
        log_mass += norm - .5*(nt*np.log(2*np.pi)+np.linalg.slogdet(sub)[1])
    else:
        # Keep the exact point estimate for long rallies outside this experiment.
        return opt.x,-opt.cost-np.log(s).sum()
    mean=center+problem.scale*(cov[:,cols]@np.linalg.solve(sub,correction))
    return np.clip(mean,problem.low,problem.high),log_mass


@lru_cache(maxsize=1)
def _archetypes():
    data=json.loads((Path(__file__).resolve().parents[1]/"configs/stage2-shots.json").read_text())
    states=np.array([spec["position_m"]+spec["velocity_m_s"] for spec in data["shots"].values()])
    horizontal=np.linalg.norm(states[:,3:5],axis=1)
    features=np.column_stack((np.log(horizontal),np.arctan2(states[:,5],horizontal)))
    return features, .60*states[:,2]+.40*1.8


def _posture(positions,velocity):
    # A velocity-conditioned *prior* from five historical synthetic stroke
    # archetypes. The label is latent; this factor contains no pose observations.
    prototypes,heights=_archetypes()
    horizontal=np.maximum(.1,np.linalg.norm(velocity[:,:2],axis=1))
    features=np.column_stack((np.log(horizontal),np.arctan2(velocity[:,2],horizontal)))
    logw=-.5*np.sum(((features[:,None]-prototypes)/[.45,.25])**2,axis=-1)
    logw-=logsumexp(logw,axis=1)[:,None]
    logp=logsumexp(logw-.5*((positions[:,2,None]-heights)/.45)**2,axis=1)
    return np.sqrt(np.maximum(-2*logp,1e-12))


def _landing_intent(theta,k,side,jacobian):
    """Soft tactical prior on a censored shot's hypothetical eventual landing in singles."""
    th=theta.copy()
    th[2]=max(th[2],0.)
    if th[2]==0 and th[5]<=0:
        return np.zeros(2),np.zeros((2,6))
    time,xy=landing_event(th,k)
    lo=np.array([0.,-SINGLES_HALF_WIDTH])
    hi=np.array([HALF_LENGTH,SINGLES_HALF_WIDTH])
    mapped=np.array([side*xy[0],xy[1]])
    sd=.8
    upper=(hi-mapped)/sd
    lower=(lo-mapped)/sd
    # A 15% broad background leaves misses and hypothetical out shots possible.
    mass=.15+.85*(ndtr(upper)-ndtr(lower))
    residual=np.sqrt(-2.*np.log(mass))
    if not jacobian:
        return residual,None
    velocity=flight_states(th,[time],k)[0,3:]
    slope=velocity[:2]/min(-1e-5,velocity[2])
    position_j=np.c_[np.eye(2),-slope if theta[2]>0 else np.zeros(2),np.zeros((2,3))]
    for a in range(3,6):
        dt=2e-5*max(abs(th[a]),1.)
        changed=th.copy()
        changed[a]+=dt
        at=flight_states(changed,[time],k)[0,:3]
        position_j[:,a]=((at[:2]-xy)-at[2]*slope)/dt
    norm=1/np.sqrt(2*np.pi)
    derivative=-.85*norm*(np.exp(-.5*lower**2)-np.exp(-.5*upper**2))/(sd*mass*np.maximum(residual,1e-8))
    return residual,derivative[:,None]*np.array([side,1.])[:,None]*position_j


def _solve(problem,max_nfev, *, bias_scale, choose, time_fraction, average, drag_sigma, floor, posture,
           replace_foot,land_prior):
    foot_x=problem.obs.feet_xy_m[-1,0]
    side=-np.sign(foot_x) if np.isfinite(foot_x) else 0.
    if replace_foot:
        # Keep the public observations and initialization intact. From here on
        # the explicit grounded/jump mixture supplies the entire foot likelihood.
        problem.obs=replace(problem.obs,feet_xy_m=np.full_like(problem.obs.feet_xy_m,np.nan))
    groups = _eligible(problem)
    # group membership is constant between window boundaries. Rebuild weights when it changes.
    cache = {}
    npix = 2*len(problem.t)
    nominal_sd=problem.time_sd
    def weights(x,correlated):
        key = (correlated,*np.searchsorted(problem.t,problem.unpack(x)[0],side="left"))
        if key not in cache:
            cache[key] = _weights(problem,groups if correlated else [],x,bias_scale,floor)
        return cache[key]
    def residual(x,jacobian,correlated):
        if time_fraction!=1 and (correlated or average):
            problem.time_sd=np.full_like(nominal_sd,np.inf) if time_fraction==0 else nominal_sd/time_fraction
        try:
            r,J,pos,jp = problem.evaluate(x,jacobian)
        finally:
            problem.time_sd=nominal_sd
        if correlated or floor:
            for idx,transform,_ in weights(x,correlated):
                r[idx] = transform @ r[idx]
                if jacobian:
                    J[idx] = transform @ J[idx]
        if drag_sigma:
            # Additional independent precision combines with the frozen log-k prior.
            strength=np.sqrt(drag_sigma**-2-.35**-2)
            r=np.r_[r,strength*(x[problem.kv:]-np.log(problem.fixed_k))]
            if jacobian:
                J=np.vstack((J,strength*np.eye(problem.d)[problem.kv:]))
        if posture:
            velocity=problem.unpack(x)[1]
            r=np.r_[r,_posture(pos,velocity)]
            if jacobian:
                delta=2e-5
                dz=np.array([0,0,delta])
                height_j=(_posture(pos+dz,velocity)-_posture(pos-dz,velocity))/(2*delta)
                grad=height_j[:,None]*jp[:,2]
                for a in range(3):
                    dv=np.eye(3)[a]*delta
                    slope=(_posture(pos,velocity+dv)-_posture(pos,velocity-dv))/(2*delta)
                    ids=np.arange(problem.n)
                    grad[ids,3+3*ids+a]+=slope
                J=np.vstack((J,grad))
        if land_prior and side and problem.terminal is None:
            _,velocity,k=problem.unpack(x)
            rr,local=_landing_intent(np.r_[pos[-1],velocity[-1]],k[-1],side,jacobian)
            r=np.r_[r,rr]
            if jacobian:
                grad=local[:,:3]@jp[-1]
                grad[:,problem.tv-3:problem.tv]+=local[:,3:]
                J=np.vstack((J,grad))
        r[:npix], derivative = soft_l1_residual(r[:npix],2.,derivative=True)
        if jacobian:
            J[:npix] *= derivative[:,None]
            return J
        return r
    def fit(correlated,start):
        return least_squares(lambda x:residual(x,False,correlated),start,
                             jac=lambda x:residual(x,True,correlated),
                             bounds=(problem.low,problem.high),x_scale=problem.scale,
                             max_nfev=max_nfev,ftol=1e-7,xtol=1e-7,gtol=1e-6)
    clean = fit(False,problem.x0) if choose or not groups else None
    if not groups:
        return clean
    correlated = fit(True,clean.x if choose else problem.x0)
    if choose and clean.success:
        # Integrate the bias per group, then approximate the remaining state integral.
        # Both hypotheses use equal prior mass. Compute determinants in fixed physical scales.
        def complexity(opt):
            s = np.linalg.svd(opt.jac*problem.scale,compute_uv=False)
            return np.log(np.maximum(s,1e-12)).sum()
        extra = .5*(sum(item[2] for item in weights(correlated.x,True))
                    -sum(item[2] for item in weights(clean.x,False)))
        if average and correlated.success:
            m0,z0=_bounded_clock(problem,clean)
            m1,z1=_bounded_clock(problem,correlated)
            log_probability=z1-extra-logsumexp([z0,z1-extra])
            p=np.exp(log_probability)
            clean.x=(1-p)*m0+p*m1
            clean.message=f"Bounded-clock posterior mean; correlated probability {p:.5f}"
            # The mixture has no single Gaussian objective; report its evaluated mixture deviance.
            e0,e1=residual(clean.x,False,False),residual(clean.x,False,True)
            clean.cost=float(-logsumexp([-.5*(e0@e0),-.5*(e1@e1)-extra])+np.log(2.))
            return clean
        if (not correlated.success or clean.cost+complexity(clean)
                <= correlated.cost+extra+complexity(correlated)):
            return clean
    return correlated


def fit_depth2_rally(camera, observations, fit_mask, *, fixed_k=DEFAULT_DRAG, method="feet_mean",
                     use_terminal=False, contact_evidence=None, confirmed_crossings=()):
    """Fit ordered manual contacts; optionally use separately supplied terminal or return facts."""
    settings = {"correlated": (4.,False,1.,False), "mixture": (4.,True,1.,False),
                "shape_only": (1e3,False,0.,False), "bounded_mean":(4.,True,0.,True),
                "feet_mean":(4.,True,0.,True), "feet_drag":(4.,True,0.,True),
                "feet_process":(4.,True,0.,True), "feet_smallprocess":(4.,True,0.,True),
                "feet_jitter":(4.,True,0.,True), "feet_posture":(4.,True,0.,True),
                "feet_posture_jitter":(4.,True,0.,True),
                "feet_white":(4.,True,0.,True), "feet_posture_white":(4.,True,0.,True),
                "feet_bodymix":(4.,True,0.,True), "feet_bodymix_white":(4.,True,0.,True),
                "feet_budget":(4.,True,0.,True), "feet_posture_budget":(4.,True,0.,True),
                "feet_court_budget":(4.,True,0.,True), "feet_posture_court_budget":(4.,True,0.,True),
                "feet_only":None, "frozen": None}
    config = settings[method]
    jitter=0.
    if "jitter" in method:
        observations,jitter=_estimate_pixel_jitter(observations,fit_mask)
    if "white" in method or "budget" in method:
        jitter=3/np.sqrt(2) if "budget" in method else 1.5
        cov=np.eye(2)*2.5**2 if observations.covariance_px2 is None else observations.covariance_px2
        observations=replace(observations,covariance_px2=cov+np.eye(2)*jitter**2)
    evidence=contact_evidence
    if method.startswith("feet_"):
        if "bodymix" in method:
            feet_evidence=_foot_mixture(camera,observations)
        else:
            observations,feet_evidence=_foot_model(camera,observations)
        if contact_evidence is None:
            evidence=feet_evidence
        else:
            def evidence(points):
                return tuple(np.concatenate(pair,axis=0) for pair in zip(
                    feet_evidence(points),contact_evidence(points)))
    kwargs=dict(use_terminal=use_terminal,fixed_k=fixed_k,contact_evidence=evidence,
                confirmed_crossings=confirmed_crossings)
    if config is None:
        return fit_rally(camera,observations,fit_mask,**kwargs)
    bias, choose, clock, average = config
    drag_sigma=.08 if method=="feet_drag" else None
    floor={"feet_process":1.5,"feet_smallprocess":.7}.get(method,0.)
    result=fit_rally(camera,observations,fit_mask,**kwargs,robust=False,drag="per_stroke" if drag_sigma else "fixed",
                     constrained_solver=partial(_solve,bias_scale=bias,choose=choose,time_fraction=clock,
                                                average=average,drag_sigma=drag_sigma,floor=floor,
                                                posture="posture" in method,replace_foot="bodymix" in method,
                                                land_prior="court" in method))
    for audit in result.segment_audit:
        audit["estimated_extra_pixel_sd"]=jitter
    if method.startswith("feet_"):
        return _support_between_neighbours(camera,observations,fit_mask,result)
    return result


def _estimate_pixel_jitter(obs,mask):
    """Estimate a video-wide localization floor from long-arc, training-only innovations."""
    if obs.covariance_px2 is None:
        covariance=np.broadcast_to(np.eye(2)*2.5**2,(len(mask),2,2))
    else:
        covariance=np.broadcast_to(obs.covariance_px2,(len(mask),2,2))
    groups=[]
    dof=0
    for j,start in enumerate(obs.contacts):
        valid=mask & np.isfinite(obs.uv).all(axis=1) & (obs.times_s>start.latest_s)
        if j+1<len(obs.contacts):
            valid &= obs.times_s<obs.contacts[j+1].earliest_s
        t=obs.times_s[valid]
        if len(t)<12 or np.ptp(t)<.45:
            continue
        internal=np.arange(t[0]+.24,t[-1]-.12,.24)
        knots=np.r_[np.repeat(t[0],4),internal,np.repeat(t[-1],4)]
        B=BSpline.design_matrix(t,knots,3).toarray()
        # Constant/smooth image curvature is fitted; unused dimensions estimate pixel noise.
        groups.append((np.einsum("ij,ab->iajb",B,np.eye(2)).reshape(len(t),2,-1),obs.uv[valid],covariance[valid]))
        dof+=2*(len(t)-np.linalg.matrix_rank(B))
    if not groups or dof<12:
        return obs,0.
    def weighted_sse(sd):
        total=0.
        for B,uv,R in groups:
            L=np.linalg.cholesky(R+sd*sd*np.eye(2))
            X=np.linalg.solve(L,B).reshape(uv.size,-1)
            y=np.linalg.solve(L,uv[:,:,None]).ravel()
            beta=np.linalg.lstsq(X,y,rcond=None)[0]
            diff=y-X@beta
            total+=diff@diff
        return total
    if weighted_sse(0.)<=chi2.ppf(.95,dof):
        return obs,0.
    upper=4.
    while weighted_sse(upper)>dof:
        upper*=2
    sd=brentq(lambda x:weighted_sse(x)-dof,0,upper)
    return replace(obs,covariance_px2=covariance+np.eye(2)*sd**2),float(sd)


def _foot_model(camera,obs):
    """Marginalize small foot elevation and reach in the ground-plane projection."""
    xy=obs.feet_xy_m.copy()
    indices=np.flatnonzero(np.isfinite(xy).all(axis=1))
    h=(camera.center[:2]-xy[indices])/camera.center[2]
    # Height prior represents a mix of grounded and jumping observations. All
    # constants are body/measurement scales, independent of side and shot index.
    xy[indices] += .06*h
    extra=[]
    for direction in h:
        covariance=(.56**2)*np.eye(2)+(.11**2)*np.outer(direction,direction)
        # The frozen solver already adds unit isotropic foot precision.
        eig,vec=np.linalg.eigh(np.linalg.inv(covariance)-np.eye(2))
        grad=np.c_[np.sqrt(np.maximum(eig,0.))[:,None]*vec.T,np.zeros(2)]
        extra.append(grad)
    grads=np.array(extra).reshape(-1,2,3)
    def evidence(points):
        diff=points[indices,:2]-xy[indices]
        residual=np.einsum("nij,nj->ni",grads[:,:,:2],diff)
        return np.repeat(indices,2),residual.ravel(),grads.reshape(-1,3)
    return replace(obs,feet_xy_m=xy),evidence


def _foot_mixture(camera,obs):
    indices=np.flatnonzero(np.isfinite(obs.feet_xy_m).all(axis=1))
    f=obs.feet_xy_m[indices]
    h=(camera.center[:2]-f)/camera.center[2]
    # A grounded component, three quadrature points for an uncertain jump,
    # plus a heavy tail for a bad foot association. xy offsets remain unknown.
    heights=np.array([0.,.12,.22,.32,.05])
    widths=np.array([.55,.55,.55,.55,1.6])
    log_prior=np.log([.66,.09,.13,.09,.03])-2*np.log(widths/widths.min())
    expected=f[:,None,:]+h[:,None,:]*heights[None,:,None]
    def evidence(points):
        d=points[indices,None,:2]-expected
        logw=log_prior-.5*np.sum(d*d,axis=2)/widths**2
        total=logsumexp(logw,axis=1)
        r=np.sqrt(np.maximum(-2*total,1e-12))
        probabilities=np.exp(logw-total[:,None])
        gradient=np.einsum("nj,nji,j->ni",probabilities,d,1/widths**2)/r[:,None]
        return indices,r,np.c_[gradient,np.zeros(len(indices))]
    return evidence


class _SupportedRallyFit(RallyFit):
    def predict(self,times_s,*,include_unreliable=False):
        base=replace(self,segment_status=["ok" if s=="supported_by_neighbours" else s for s in self.segment_status])
        xyz,status=RallyFit.predict(base,times_s,include_unreliable=include_unreliable)
        owner=np.searchsorted(self.contact_times_s,times_s,side="right")-1
        for j,tag in enumerate(self.segment_status):
            if tag=="supported_by_neighbours":
                status[(owner==j)&np.isfinite(xyz).all(axis=1)]=tag
        return xyz,status


def _anchor_spread(camera,obs,mask,j,k,at_end):
    start=obs.contacts[j]
    stop=obs.contacts[j+1] if j+1<len(obs.contacts) else None
    local=StrokeObservations(obs.times_s,obs.uv,start,stop,source=obs.source,covariance_px2=obs.covariance_px2)
    def foot(index):
        xy=obs.feet_xy_m[index]
        return xy if np.isfinite(xy).all() else None
    model=local.fit_model(camera,mask,player=foot(j),receiver=foot(j+1) if stop else None,fixed_k=k)
    if len(model.times)<8 or np.ptp(model.times)<.45:
        return np.inf
    fit=fit_map(model)
    dt=model.airborne_until if at_end else 0.
    gap=dt-model.times[-1] if at_end else model.times[0]
    if gap>.18:
        return np.inf
    state=flight_states(fit.x,[dt],k)[0]
    ray=state[:3]-camera.center
    ray/=np.linalg.norm(ray)
    grad=np.r_[ray,np.zeros(3)]
    if at_end:
        for a in range(3,6):
            step=max(1.,abs(fit.x[a]))*2e-5
            delta=np.eye(6)[a]*step
            grad[a]=ray@(model.end_position(fit.x+delta)-model.end_position(fit.x-delta))/(2*step)
    event=stop if at_end else start
    time_sd=(event.latest_s-event.earliest_s)/np.sqrt(12.)
    variance=grad@fit.cov@grad+(ray@state[3:]*time_sd)**2
    return float(np.sqrt(max(0.,variance)))


def _support_between_neighbours(camera,obs,mask,result):
    tags=result.segment_status.copy()
    for j in range(1,len(tags)-1):
        if (tags[j]!="insufficient_observations" or result.segment_audit[j]["training_pixels"]<1
                or tags[j-1]!="ok" or tags[j+1]!="ok"):
            continue
        elapsed=result.contact_times_s[j+1]-result.contact_times_s[j]
        if elapsed>.55:
            continue
        curve=flight_states(result.launches[j],np.linspace(0,elapsed,9),result.k[j])[:,:3]
        if np.min(curve[:,2])<0 or np.linalg.norm(curve[-1]-result.launches[j+1,:3])>1e-6:
            continue
        try:
            sd=[_anchor_spread(camera,obs,mask,j-1,result.k[j-1],True),
                _anchor_spread(camera,obs,mask,j+1,result.k[j+1],False)]
        except (ValueError,RuntimeError,np.linalg.LinAlgError):
            continue
        result.segment_audit[j]["independent_endpoint_range_sd_m"]=sd
        if np.isfinite(sd).all() and max(sd)<1.:
            tags[j]="supported_by_neighbours"
    if tags==result.segment_status:
        return result
    return _SupportedRallyFit(**(vars(result)|dict(segment_status=tags,
                   success=all(s in ("ok","supported_by_neighbours") for s in tags))))
