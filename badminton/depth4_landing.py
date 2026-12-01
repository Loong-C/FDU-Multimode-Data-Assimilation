"""Optional spatial evidence from separately observed post-impact shuttle pixels."""
from dataclasses import replace

import numpy as np

from .depth2_broadcast_ground import ground_solver
from .depth2_rally import _foot_model,_solve,_support_between_neighbours,fit_depth2_rally
from .flight import DEFAULT_DRAG
from .posterior import landing_event,soft_l1_residual
from .rally import fit_rally
from .video_players import _floor


def floor_anchor(camera,uv,covariance_px,settling_sd):
    if not len(uv):
        return None
    point=np.mean(uv,axis=0)
    xy=_floor(camera,point)
    if xy is None:
        return None
    jac=np.column_stack([(_floor(camera,point+axis)-_floor(camera,point-axis))*.5 for axis in np.eye(2)])
    covariance=jac@covariance_px@jac.T+np.eye(2)*settling_sd**2
    return dict(uv=point.tolist(),xy_m=xy.tolist(),cov_xy_m2=covariance.tolist())


class _GroundPixelRows:
    """Apply the frozen broadcast ground residual inside the selected pixel/clock mixture."""
    def __init__(self,problem,anchor):
        self.problem=problem
        self.target=np.array(anchor["xy_m"])
        self.W=np.linalg.inv(np.linalg.cholesky(anchor["cov_xy_m2"]))

    def __getattr__(self,name):
        return getattr(self.problem,name)

    @property
    def time_sd(self):
        return self.problem.time_sd

    @time_sd.setter
    def time_sd(self,value):
        self.problem.time_sd=value

    def evaluate(self,x,derivative):
        p=self.problem
        r,jac,positions,position_j=p.evaluate(x,derivative)
        _,velocity,k=p.unpack(x)
        state=np.r_[positions[-1],velocity[-1]]
        state[2]=max(state[2],1e-6)
        landing=landing_event(state,k[-1])[1]
        value,slope=soft_l1_residual(self.W@(landing-self.target),2.,derivative=True)
        if derivative:
            local=np.zeros((2,6))
            local[:,:2]=np.eye(2)
            for a in range(2,6):
                moved=state.copy()
                step=2e-5*max(1.,abs(state[a]))
                moved[a]+=step
                local[:,a]=(landing_event(moved,k[-1])[1]-landing)/step
            if positions[-1,2]<=1e-6:
                local[:,2]=0.
            block=local[:,:3]@position_j[-1]
            block[:,p.tv-3:p.tv]+=local[:,3:]
            jac=np.vstack([jac,slope[:,None]*(self.W@block)])
        return np.r_[r,value],jac,positions,position_j


def fit_landing(camera,obs,mask,method,anchor=None):
    use_terminal=obs.terminal is not None
    if method=="baseline":
        return fit_rally(camera,obs,mask,fixed_k=DEFAULT_DRAG,use_terminal=use_terminal,
                         constrained_solver=ground_solver(anchor) if anchor else None)
    if method not in {"feet_posture_white","gp07","gp15"}:
        raise ValueError("Unknown landing comparator")
    if anchor is None and method=="feet_posture_white":
        return fit_depth2_rally(camera,obs,mask,method=method,fixed_k=DEFAULT_DRAG,use_terminal=use_terminal)
    floor={"feet_posture_white":0.,"gp07":.7,"gp15":1.5}[method]
    corrected,feet=_foot_model(camera,obs)
    corrected=replace(corrected,covariance_px2=obs.covariance_px2+1.5**2*np.eye(2))
    def solve(problem,budget):
        p=_GroundPixelRows(problem,anchor) if anchor is not None else problem
        return _solve(p,budget,bias_scale=4.,choose=True,time_fraction=0.,average=True,
                      drag_sigma=None,floor=floor,posture=True,replace_foot=False,land_prior=False)
    result=fit_rally(camera,corrected,mask,fixed_k=DEFAULT_DRAG,use_terminal=use_terminal,
                     robust=False,contact_evidence=feet,constrained_solver=solve)
    return _support_between_neighbours(camera,corrected,mask,result)
