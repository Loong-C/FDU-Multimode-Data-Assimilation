"""Polish a soft-constraint warm start with explicit ordinary-return inequalities."""
import numpy as np
from scipy.optimize import minimize

from .court import DOUBLES_HALF_WIDTH, net_height
from .posterior import flight_states


def slacks(state, side, fractions, k, margin):
    path = flight_states(state[:6],fractions*state[6],k)[:,:3]
    start, end = path[0,0], path[-1,0]
    if start > end:
        path=path[::-1]
    y=np.interp(0.,path[:,0],path[:,1])
    z=np.interp(0.,path[:,0],path[:,2])
    top=net_height(np.clip(y,-DOUBLES_HALF_WIDTH,DOUBLES_HALF_WIDTH))
    return np.array([side*start, -side*end, DOUBLES_HALF_WIDTH-y,
                     DOUBLES_HALF_WIDTH+y, z-top-margin])


def constrained_passages(known, sides, margin):
    def solve(problem, budget):
        if problem.drag!="fixed":
            raise ValueError("This study assumes fixed independently specified drag")
        # Sample on fixed fractional grids; the largest permitted intersample
        # interval in any pair of manual contact windows is at most 1/240 s.
        contacts=problem.obs.contacts
        grids={j:np.linspace(0,1,1+max(1,int(np.ceil(
            (contacts[j+1].latest_s-contacts[j].earliest_s)*240)))) for j in known}
        xref=problem.x0.copy()
        scale=problem.scale
        cached={}

        def evaluate(y):
            if "y" in cached and np.array_equal(y,cached["y"]):
                return cached["data"]
            x=xref+scale*y
            residual,jac,pos,jp=problem.evaluate(x,True)
            t,velocity,k=problem.unpack(x)
            values,gradients=[],[]
            for j,grid in grids.items():
                state=np.r_[pos[j],velocity[j],t[j+1]-t[j]]
                slack=slacks(state,sides[j],grid,k[j],margin)
                local=np.empty((len(slack),len(state)))
                for a in range(len(state)):
                    step=2e-5*max(abs(state[a]),1.)
                    moved=state.copy()
                    moved[a]+=step
                    local[:,a]=(slacks(moved,sides[j],grid,k[j],margin)-slack)/step
                grad=local[:,:3]@jp[j]
                grad[:,3+3*j:6+3*j]+=local[:,3:6]
                grad+=local[:,6,None]*(problem.tau_jac[j+1]-problem.tau_jac[j])
                values.extend(slack)
                gradients.extend(grad)
            norm=len(residual)
            data=(.5*(residual@residual)/norm, (jac.T@residual)*scale/norm,
                  np.asarray(values),np.asarray(gradients)*scale)
            cached.update(y=y.copy(),data=data)
            return data

        result=minimize(lambda y:evaluate(y)[:2],np.zeros_like(xref),jac=True,method="SLSQP",
                        bounds=list(zip((problem.low-xref)/scale,(problem.high-xref)/scale)),
                        constraints=[dict(type="ineq",fun=lambda y:evaluate(y)[2],jac=lambda y:evaluate(y)[3])],
                        options={"ftol":1e-8,"maxiter":budget})
        y=result.x
        result.x=xref+scale*y
        r=problem.evaluate(result.x,False)[0]
        result.cost=.5*float(r@r)
        if np.min(evaluate(y)[2]) < -1e-4:
            result.success=False
            result.message="Net inequalities infeasible at the accepted tolerance"
        return result
    return solve
