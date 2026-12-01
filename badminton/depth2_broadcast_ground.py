"""Turn otherwise unused terminal-window automatic detections into one uncertain metric ground observation."""
import numpy as np
from scipy.optimize import least_squares

from .posterior import landing_event,soft_l1_residual
from .video_players import _floor


def ground_observation(cam,t,uv,training,end,spec):
    dt=t-end["time_s"]
    sigma=end["sigma_s"]
    mask=training&np.isfinite(uv).all(1)&(abs(dt)<=sigma+1e-8)&(dt>-2*sigma+1e-8)
    frames=np.flatnonzero(mask)
    if end["kind"]!="ground" or not len(frames):
        return None
    if len(frames)==1:
        # Without temporal direction, inflate isotropically for possible shuttle movement.
        point=uv[frames[0]]
        cov=np.eye(2)*(spec["pixel_sd"]**2+(.012*cam.image_size[0])**2)
    else:
        X=np.column_stack([np.ones(len(frames)),dt[mask]])
        (point,speed),_,_,_=np.linalg.lstsq(X,uv[mask],rcond=None)
        residual=uv[mask]-(point+dt[mask,None]*speed)
        cov=np.eye(2)*spec["pixel_sd"]**2+np.outer(speed,speed)*sigma**2+residual.T@residual/len(frames)
    xy=_floor(cam,point)
    if xy is None:
        return None
    J=np.column_stack([(_floor(cam,point+d)-_floor(cam,point-d))/2 for d in np.eye(2)])
    cov_xy=J@cov@J.T+np.eye(2)*spec["ground_sd_m"]**2
    return dict(frames=frames.tolist(),uv=point.tolist(),xy_m=xy.tolist(),cov_xy_m2=cov_xy.tolist())


def ground_solver(anchor):
    """Add the collision position term to the existing joint residual and analytic chain rule."""
    target=np.asarray(anchor["xy_m"])
    whitener=np.linalg.inv(np.linalg.cholesky(anchor["cov_xy_m2"]))
    def solve(problem,budget):
        if problem.drag!="fixed":
            raise ValueError("The terminal spatial observation uses fixed shared drag")
        cache={}
        def residual_and_jac(x):
            if "x" in cache and np.array_equal(cache["x"],x):
                return cache["r"],cache["J"]
            residual,jac,positions,position_jac=problem.evaluate(x,True)
            _,v,drag=problem.unpack(x)
            state=np.r_[positions[-1],v[-1]]
            state[2]=max(state[2],1e-6)
            _,landing=landing_event(state,drag[-1])
            change,slope=soft_l1_residual(whitener@(landing-target),2.,derivative=True)
            local=np.zeros((2,6))
            local[:,:2]=np.eye(2)
            for a in range(2,6):
                moved=state.copy()
                step=2e-5*max(1.,abs(state[a]))
                moved[a]+=step
                local[:,a]=(landing_event(moved,drag[-1])[1]-landing)/step
            if positions[-1,2]<=1e-6:
                local[:,2]=0.
            global_jac=local[:,:3]@position_jac[-1]
            global_jac[:,problem.tv-3:problem.tv]+=local[:,3:]
            r=np.r_[residual,change]
            J=np.vstack([jac,slope[:,None]*(whitener@global_jac)])
            cache.update(x=x.copy(),r=r,J=J)
            return r,J
        return least_squares(lambda x:residual_and_jac(x)[0],problem.x0,jac=lambda x:residual_and_jac(x)[1],
                             bounds=(problem.low,problem.high),x_scale=problem.scale,max_nfev=budget,
                             ftol=1e-7,xtol=1e-7,gtol=1e-6)
    return solve
