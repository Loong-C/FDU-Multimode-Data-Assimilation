"""Enforce a terminal time interval on a strictly continuous, physically integrated rally."""
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from .depth2_rally import _foot_model,_solve,_support_between_neighbours
from .depth3_rally import _ClockLikelihood
from .flight import DEFAULT_DRAG
from .posterior import landing_event
from .rally import fit_rally


def _mixture_cost(problem,x):
    density=_ClockLikelihood(problem)
    clean=density.evaluate(x,False,False)
    correlated=density.evaluate(x,False,True)
    return float(np.log(2.)-np.logaddexp(-.5*(clean@clean),-.5*(correlated@correlated)-density.log_normalizer(x,True)))


def fit_boundary(camera,obs,mask,method,settings,*,confirmed_airborne_mask=None,edge_refit=None):
    if not obs.terminal or obs.terminal.kind!="ground" or method not in settings["methods"]:
        raise ValueError("Expected a confirmed ground event and declared boundary method")
    if method=="manual_and_airborne":
        airborne=np.asarray(confirmed_airborne_mask)
        if airborne.shape!=obs.times_s.shape or airborne.dtype!=bool:
            raise ValueError("Explicitly identify airborne associations. Use an empty boolean mask when unavailable.")
    corrected,feet=_foot_model(camera,obs)
    corrected=replace(corrected,covariance_px2=obs.covariance_px2+1.5**2*np.eye(2))
    diagnostics={}
    def solve(p,budget):
        opt=_solve(p,budget,bias_scale=4.,choose=True,time_fraction=0.,average=True,drag_sigma=None,
                   floor=0.,posture=True,replace_foot=False,land_prior=False)
        row=p.evaluate(opt.x,False)
        tau,velocity,k=p.unpack(opt.x)
        state=np.r_[row[2][-1],velocity[-1]]
        center=obs.terminal.time_s
        lo=center-settings["manual_half_width_s"]
        hi=center+settings["manual_half_width_s"]
        last_flight_center=float(p.t[-1])
        airborne_time=None
        if method=="manual_and_airborne":
            supported=p.fit_mask&airborne&(obs.times_s>=tau[-1])
            if supported.any():
                airborne_time=float(obs.times_s[supported][-1])
                lo=max(lo,airborne_time)
        diagnostics.update(soft_cost=opt.cost,limit_lo_s=lo,limit_hi_s=hi,last_training_flight_s=last_flight_center,
                           confirmed_airborne_s=airborne_time,root_evaluations=0,modified=False,
                           delta_final_vz_m_s=0.,budget_per_branch=budget)
        if state[2]<0 or not opt.success:
            diagnostics["boundary_status"]="native_fit_failed"
            return opt
        impact=tau[-1]+landing_event(state,k[-1])[0]
        diagnostics.update(soft_impact_s=impact,final_impact_s=impact)
        if method=="soft" or lo<=impact<=hi:
            diagnostics["boundary_status"]="soft" if method=="soft" else "already_feasible"
            return opt
        target=float(np.clip(impact,lo,hi))
        def temporal_miss(vz):
            shifted=state.copy()
            shifted[-1]=vz
            diagnostics["root_evaluations"]+=1
            return tau[-1]+landing_event(shifted,k[-1])[0]-target
        col=p.tv-1
        # A downstream one-dimensional constrained decision prevents a sub-frame
        # terminal inconsistency from perturbing earlier, well-observed trajectories.
        lower,upper=(state[-1],p.high[col]) if impact<lo else (p.low[col],state[-1])
        try:
            if lo>hi:
                raise ValueError("Inconsistent terminal window and airborne inputs")
            vz=brentq(temporal_miss,lower,upper,xtol=settings["boundary_root_velocity_xtol_m_s"],
                      maxiter=settings["boundary_root_max_iterations"])
            changed=opt.x.copy()
            changed[col]=vz
            new_impact=target+temporal_miss(vz)
            if new_impact<lo-1e-8 or new_impact>hi+1e-8:
                raise ValueError("Constrained first ground root failed the physical interval")
            if edge_refit is not None:
                changed,profile=edge_refit(p,changed,target)
                diagnostics["profile"]=profile
                vz=changed[col]
                final_state=np.r_[state[:3],changed[col-2:col+1]]
                new_impact=tau[-1]+landing_event(final_state,k[-1])[0]
            opt.x=changed
            opt.cost=_mixture_cost(p,changed)
            opt.message+=" with the final vertical launch speed constrained to the terminal interval"
            diagnostics.update(boundary_status="projected",modified=True,delta_final_vz_m_s=float(vz-state[-1]),
                               final_impact_s=new_impact,constrained_cost=opt.cost)
        except (ValueError,RuntimeError) as exc:
            # Do not mark a physically inconsistent solution as a successful fallback.
            opt.success=False
            opt.message=str(exc)
            diagnostics.update(boundary_status="no_feasible_root",failure=str(exc))
        return opt
    result=fit_rally(camera,corrected,mask,fixed_k=DEFAULT_DRAG,robust=False,use_terminal=True,
                     max_nfev=settings["maximum_least_squares_evaluations_per_branch"],contact_evidence=feet,
                     constrained_solver=solve)
    return _support_between_neighbours(camera,corrected,mask,result),diagnostics
