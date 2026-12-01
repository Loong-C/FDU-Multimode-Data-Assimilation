"""Restricted terminal profiling at the same impact time as a feasible boundary decision."""
import numpy as np
from scipy.optimize import brentq,minimize

from .depth3_rally import _ClockLikelihood
from .posterior import flight_states,landing_event


def profile_final_velocity(p,x,target):
    tau,_,k=p.unpack(x)
    position=p.evaluate(x,False)[2][-1]
    length=target-tau[-1]
    ids=slice(p.tv-3,p.tv)
    orig=x[ids].copy()
    likelihood=_ClockLikelihood(p)
    cache={}
    def objective(v):
        if "v" in cache and np.array_equal(v,cache["v"]):
            return cache["out"]
        state=x.copy()
        state[ids]=v
        costs,grad=[],[]
        for model in (False,True):
            residual=likelihood.evaluate(state,False,model)
            jac=likelihood.evaluate(state,True,model)
            costs.append(.5*(residual@residual)+likelihood.log_normalizer(state,model))
            grad.append(residual@jac[:,ids])
        z=np.logaddexp(-costs[0],-costs[1])
        out=(np.log(2.)-z,np.exp(-np.asarray(costs)-z)@np.asarray(grad))
        cache.update(v=v.copy(),out=out)
        return out
    def height(v):
        return flight_states(np.r_[position,v],[length],k[-1])[0,2]
    def height_gradient(v):
        return np.array([(height(v+d*1e-5)-height(v-d*1e-5))/2e-5 for d in np.eye(3)])
    original_cost=objective(orig)[0]
    report=dict(start_cost=original_cost,accepted=False,maxiter=24)
    try:
        opt=minimize(objective,orig,jac=True,method="SLSQP",bounds=list(zip(p.low[ids],p.high[ids])),
                     constraints=[dict(type="eq",fun=height,jac=height_gradient)],options=dict(maxiter=24,ftol=1e-8))
        report.update(iterations=int(opt.nit),objective_evaluations=int(opt.nfev),reason=opt.message)
        if not opt.success:
            return x,report
        v=opt.x.copy()
        def root_miss(vz):
            return tau[-1]+landing_event(np.r_[position,v[:2],vz],k[-1])[0]-target
        v[-1]=brentq(root_miss,p.low[p.tv-1],p.high[p.tv-1],xtol=1e-10,maxiter=48)
        remaining=root_miss(v[-1])
        cost=objective(v)[0]
        report.update(end_cost=cost,ground_time_residual_s=remaining,velocity_change_m_s=(v-orig).tolist())
        if cost>original_cost+1e-8 or abs(remaining)>1e-8:
            report["reason"]="Original feasible decision retained after cost/root check"
            return x,report
        updated=x.copy()
        updated[ids]=v
        report["accepted"]=True
        return updated,report
    except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
        report["reason"]=str(exc)
        return x,report
