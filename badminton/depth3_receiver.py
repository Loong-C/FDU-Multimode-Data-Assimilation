"""Optional last receiver measurement at a separately confirmed future contact."""
from dataclasses import dataclass,replace

import numpy as np
from scipy.special import logsumexp

from .posterior import flight_states


@dataclass(frozen=True)
class ReceiverObservation:
    earliest_s: float
    latest_s: float
    mode: str
    point_m: np.ndarray | None = None
    vector_residual: bool = True
    precision: np.ndarray | None = None
    foot_xy: np.ndarray | None = None

    def evaluate(self,problem,x,pos,jp,derivative):
        tau,velocity,drag=problem.unpack(x)
        nodes,weights=np.polynomial.legendre.leggauss(5)
        times=.5*((self.latest_s-self.earliest_s)*nodes+self.latest_s+self.earliest_s)-tau[-1]
        if np.min(times)<=0 or self.latest_s<=self.earliest_s:
            raise ValueError("Confirmed next contact must follow the last identified launch")
        initial=np.r_[np.zeros(3),velocity[-1]]
        states=flight_states(initial,times,drag[-1])
        world=pos[-1]+states[:,:3]
        # A receiver contact implies that free flight remains above the floor.
        # Nonnegative height until arrival follows from a single maximum in z.
        z=np.minimum(world[:,2],0.)
        logp=-.5*(z/.08)**2
        slope=np.zeros_like(world)
        slope[:,2]=-z/.08**2
        if self.mode=="foot":
            floor=np.asarray(self.point_m,dtype=float)
            h=(problem.camera.center[:2]-floor)/problem.camera.center[2]
            centre=floor+.06*h
            covariance=.56**2*np.eye(2)+.11**2*np.outer(h,h)
            score=-(world[:,:2]-centre)@np.linalg.inv(covariance)
            signal=.5*np.einsum("ij,ij->i",world[:,:2]-centre,score)
            # Gross foot association is possible even at a confirmed hit.
            mass=.92*np.exp(signal)+.08*np.exp(-.5*np.sum(((world[:,:2]-centre)/1.6)**2,axis=1))
            wide=-(world[:,:2]-centre)/1.6**2
            narrow=.92*np.exp(signal)/mass
            logp+=np.log(mass)
            slope[:,:2]+=narrow[:,None]*score+(1-narrow[:,None])*wide
        elif self.mode in ("height","xyz"):
            axes=np.array([2]) if self.mode=="height" else np.arange(3)
            delta=world[:,axes]-np.asarray(self.point_m)[axes]
            logp+=-.5*np.sum((delta/.20)**2,axis=1)
            slope[:,axes]+=-delta/.20**2
        elif self.mode=="body":
            delta=world-self.point_m
            body_score=-delta@self.precision
            selected=.92*np.exp(.5*np.sum(delta*body_score,axis=1))
            floor_delta=world[:,:2]-self.foot_xy
            backup=.08*np.exp(-.5*np.sum((floor_delta/.95)**2,axis=1))
            total=np.maximum(1e-200,selected+backup)
            logp+=np.log(total)
            slope+=selected[:,None]*body_score/total[:,None]
            slope[:,:2]-=backup[:,None]*floor_delta/(.95**2*total[:,None])
        elif self.mode!="clock_only":
            raise ValueError("Unknown receiver observation")
        terms=np.log(.5*weights)+logp
        norm=logsumexp(terms)
        value=np.sqrt(max(-2*norm,1e-12))
        axes=np.array([0,1]) if self.mode=="foot" else np.array([2]) if self.mode=="height" else np.arange(3)
        vector=self.vector_residual and self.mode!="clock_only"
        if vector:
            if self.mode=="foot":
                scale=np.linalg.inv(np.linalg.cholesky(covariance))
            elif self.mode=="body":
                scale=np.linalg.cholesky(self.precision).T
            else:
                scale=np.eye(len(axes))/.20
            target=centre if self.mode=="foot" else np.asarray(self.point_m)[axes]
            reference=np.r_[scale@(world[len(times)//2,axes]-target),.35]
            length=np.linalg.norm(reference)
            direction=reference/length
        if not derivative:
            return value*direction if vector else value
        local=np.broadcast_to(jp[-1],(len(times),*jp[-1].shape)).copy()
        local-=states[:,3:,None]*problem.tau_jac[-1]
        for axis in range(3):
            moved=initial.copy()
            step=2e-5*max(1.,abs(moved[3+axis]))
            moved[3+axis]+=step
            local[:,:,problem.tv-3+axis]+=(flight_states(moved,times,drag[-1])[:,:3]-states[:,:3])/step
        grad=-np.einsum("i,ij,ijk->k",np.exp(terms-norm),slope,local)/value
        if not vector:
            return grad
        # A scalar norm of three coordinate residuals discards transverse
        # curvature from Gauss--Newton despite exactly preserving their cost.
        # Restore direction with the nominal-time whitened discrepancy while
        # preserving the integrated likelihood exactly at every state.
        jac=np.vstack([scale@local[len(times)//2,axes],np.zeros(problem.d)])
        direction_j=(jac-direction[:,None]*(direction@jac))/length
        return direction[:,None]*grad+value*direction_j


def cut_update(camera,observations,fit_mask,previous,receiver):
    """Condition only the last outgoing velocity on a newly supplied terminal observation."""
    from scipy.optimize import least_squares
    from .depth2_rally import _foot_model,_support_between_neighbours
    from .depth3_rally import _ClockLikelihood
    from .rally import fit_rally
    corrected,feet=_foot_model(camera,observations)
    cov=observations.covariance_px2 if observations.covariance_px2 is not None else np.eye(2)*2.5**2
    corrected=replace(corrected,covariance_px2=cov+np.eye(2)*1.5**2)
    def solve(problem,budget):
        x0=problem.x0.copy()
        cols=np.arange(problem.tv-3,problem.tv)
        v0=x0[cols]
        local=_ClockLikelihood(problem)
        jac=local.evaluate(x0,True,False)[:,cols]
        root=np.linalg.qr(jac,mode="r")
        # Terminal position is a past-flight endpoint and remains unchanged;
        # covariance here is conditional on the earlier states and hit clocks.
        _,_,pos,jp=problem.evaluate(x0,True)
        def evaluate(v,derivative):
            x=x0.copy()
            x[cols]=v
            updated=receiver.evaluate(problem,x,pos,jp,derivative)
            if derivative:
                return np.vstack([root,np.atleast_2d(updated)[:,cols]])
            return np.r_[root@(v-v0),updated]
        result=least_squares(lambda v:evaluate(v,False),v0,jac=lambda v:evaluate(v,True),
                             bounds=(problem.low[cols],problem.high[cols]),max_nfev=budget,
                             x_scale=problem.scale[cols],ftol=1e-7,xtol=1e-7,gtol=1e-6)
        x0[cols]=result.x
        result.x=x0
        return result
    result=fit_rally(camera,corrected,fit_mask,warm_start=previous,fixed_k=previous.k[-1],use_terminal=False,
                     robust=False,contact_evidence=feet,constrained_solver=solve)
    return _support_between_neighbours(camera,corrected,fit_mask,result)
