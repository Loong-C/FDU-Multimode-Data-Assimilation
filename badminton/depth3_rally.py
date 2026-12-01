"""Controlled tests of multiple initial states and conditional hit-clock integration."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import logsumexp

from .depth2_rally import (_bounded_clock, _eligible, _foot_model, _posture, _solve,
                           _support_between_neighbours, _weights)
from .flight import DEFAULT_DRAG
from .posterior import flight_states, soft_l1_residual
from .rally import _initial_states, fit_rally


class _ClockLikelihood:
    """The sealed feet_posture_white factors, with the manual uniform clock density."""

    def __init__(self, problem, receiver=None):
        self.problem = problem
        self.groups = _eligible(problem)
        self.transforms = {}
        self.pixel_count = 2*len(problem.t)
        self.time_sd = problem.time_sd
        self.receiver = receiver

    def transform(self, x, correlated):
        if not correlated:
            return []
        problem = self.problem
        owner_key = tuple(np.searchsorted(problem.t, problem.unpack(x)[0], side="left"))
        if owner_key not in self.transforms:
            self.transforms[owner_key] = _weights(problem, self.groups, x, 4.)
        return self.transforms[owner_key]

    def evaluate(self, x, derivative, correlated):
        p = self.problem
        p.time_sd = np.full_like(self.time_sd, np.inf)
        try:
            residual, jac, pos, contact_jac = p.evaluate(x, derivative)
        finally:
            p.time_sd = self.time_sd
        for indices, transform, _ in self.transform(x, correlated):
            residual[indices] = transform @ residual[indices]
            if derivative:
                jac[indices] = transform @ jac[indices]
        pixel = residual[:self.pixel_count]
        residual[:self.pixel_count], grad = soft_l1_residual(pixel, 2., derivative=True)
        velocity = p.unpack(x)[1]
        if not derivative:
            extra=_posture(pos, velocity)
            if self.receiver is not None:
                extra=np.r_[extra,self.receiver.evaluate(p,x,pos,contact_jac,False)]
            return np.r_[residual,extra]
        jac[:self.pixel_count] *= grad[:, None]
        delta = 2e-5
        dz = np.array([0., 0., delta])
        height = (_posture(pos+dz, velocity)-_posture(pos-dz, velocity))/(2*delta)
        extra = height[:, None]*contact_jac[:, 2]
        indices = np.arange(p.n)
        for a in range(3):
            dv = delta*np.eye(3)[a]
            extra[indices, 3+3*indices+a] += (_posture(pos, velocity+dv) -
                                               _posture(pos, velocity-dv))/(2*delta)
        if self.receiver is not None:
            extra=np.vstack([extra,self.receiver.evaluate(p,x,pos,contact_jac,True)])
        return np.vstack([jac, extra])

    def fit(self, x0, correlated, budget, clock=None):
        p = self.problem
        dim = p.d if clock is None else p.tv
        def full(x):
            return x if clock is None else np.r_[x, clock]
        opt = least_squares(lambda x: self.evaluate(full(x), False, correlated), x0[:dim],
                            jac=lambda x: self.evaluate(full(x), True, correlated)[:, :dim],
                            bounds=(p.low[:dim], p.high[:dim]), x_scale=p.scale[:dim],
                            max_nfev=budget, ftol=1e-7, xtol=1e-7, gtol=1e-6)
        opt.x = full(opt.x)
        return opt

    def log_normalizer(self, x, correlated):
        return .5*sum(logdet for _, _, logdet in self.transform(x, correlated))


def _ground_start(problem):
    states = _initial_states(problem.camera, problem.obs, np.zeros_like(problem.fit_mask),
                             problem.end, problem.fixed_k)
    return np.clip(np.r_[states[0, :3], states[:, 3:].ravel(), np.zeros(len(problem.vary))],
                   problem.low+1e-9, problem.high-1e-9)


def _integrate(likelihood, opts, order, budget, node_records):
    """Integrate the bounded clock nonlinearly, reoptimizing all initial states at every node."""
    problem = likelihood.problem
    nt = len(problem.vary)
    if nt > 3:
        raise ValueError("Conditional clock quadrature supports at most three uncertain contacts")
    if not nt:
        return [_bounded_clock(problem, opt) for opt in opts]
    nodes, weights = np.polynomial.legendre.leggauss(order)
    cols = np.arange(problem.tv, problem.kv)
    lo, hi = problem.low[cols], problem.high[cols]
    locations = np.array(np.meshgrid(*[.5*((b-a)*nodes+b+a) for a,b in zip(lo,hi)],
                                     indexing="ij")).reshape(nt, -1).T
    log_weights = sum(np.meshgrid(*[np.log(.5*(b-a)*weights/s) for a,b,s in zip(lo,hi,problem.scale[cols])],
                                  indexing="ij")).ravel()
    results = []
    for correlated, opt in enumerate(opts):
        modes = []
        mass = []
        for clock, log_weight in zip(locations, log_weights):
            node = likelihood.fit(opt.x, bool(correlated), budget, clock)
            if not node.success:
                continue
            singular = np.linalg.svd(node.jac*problem.scale[:problem.tv], compute_uv=False)
            mass.append(log_weight-node.cost-np.log(np.maximum(singular, 1e-12)).sum()
                        -likelihood.log_normalizer(node.x, bool(correlated)))
            modes.append(node.x)
        if not mass:
            raise RuntimeError("All conditional clock optimizations failed")
        total = logsumexp(mass)
        probabilities = np.exp(np.asarray(mass)-total)
        results.append((probabilities @ np.array(modes), total))
        if node_records is not None:
            node_records.append((np.asarray(modes), probabilities))
    return results


def _path(problem,x,times):
    tau,vel,k = problem.unpack(x)
    pos=x[:3].copy()
    owner=np.searchsorted(tau,times,side="right")-1
    xyz=np.full((len(times),3),np.nan)
    for j in range(problem.n):
        take=owner==j
        dt=times[take]-tau[j]
        if j+1<problem.n:
            dt=np.r_[dt,tau[j+1]-tau[j]]
        states=flight_states(np.r_[pos,vel[j]],dt,k[j])
        xyz[take]=states[:take.sum(),:3]
        if j+1<problem.n:
            pos=states[-1,:3]
    return xyz


def _solver(problem, budget, *, method, audit, receiver=None):
    likelihood = _ClockLikelihood(problem, receiver)
    if method=="clock_cells":
        from .depth3_clock_cells import clock_cells
        return clock_cells(likelihood,budget,audit)
    opts = []
    details = []
    want_starts = method in {"multistart","quadrature3","quadrature5"}
    for correlated in (False, True) if likelihood.groups else (False,):
        initial = opts[0].x if correlated else problem.x0
        candidates = {"cold":likelihood.fit(initial, correlated, budget)}
        if want_starts:
            candidates["ground"] = likelihood.fit(_ground_start(problem), correlated, budget)
            if len(problem.vary):
                fixed = likelihood.fit(problem.x0, correlated, budget, np.zeros(len(problem.vary)))
                candidates["fixed_release"] = likelihood.fit(fixed.x, correlated, budget)
        # Each likelihood branch has its own solve; rank by the same objective.
        def rank(name):
            opt = candidates[name]
            return not opt.success, opt.cost+likelihood.log_normalizer(opt.x, correlated)
        winner = min(candidates, key=rank)
        opt = candidates[winner]
        opts.append(opt)
        details.append(dict(model="coherent" if correlated else "independent", winner=winner,
                            costs={name:float(f.cost+likelihood.log_normalizer(f.x,correlated))
                                   for name, f in candidates.items()},
                            endpoints={name:f.x.tolist() for name,f in candidates.items()}))
    if not likelihood.groups and method!="passage_conditional":
        audit.update(branches=details,mixture_weights=[1.])
        return opts[0]
    nodes=[] if audit.get("include_trajectory_averages",False) else None
    if method.startswith("quadrature") and len(problem.vary):
        order = int(method.removeprefix("quadrature"))
        components = _integrate(likelihood, opts, order, budget, nodes)
    else:
        components = []
        for correlated, opt in enumerate(opts):
            mean, log_mass = _bounded_clock(problem, opt)
            if method=="passage_conditional":
                from .depth3_passage import condition
                mean, probability=condition(problem,opt,mean,audit["known_passages"])
                audit.setdefault("passage_probabilities",[]).append(probability)
                log_mass=log_mass+np.log(probability) if probability else -np.inf
            components.append((mean, log_mass-likelihood.log_normalizer(opt.x, bool(correlated))))
    weights = np.array([log_mass for _,log_mass in components])
    if not np.isfinite(weights).any():
        raise RuntimeError("No locally sampled state satisfies the confirmed passages")
    weights = np.exp(weights-logsumexp(weights))
    x = weights @ np.asarray([mean for mean,_ in components])
    if nodes:
        times=problem.obs.times_s
        sequences=np.array([_path(problem,q,times) for points,_ in nodes for q in points])
        prob=np.concatenate([w*inner for (_,inner),w in zip(nodes,weights)])
        mean=np.einsum("i,ijk->jk",prob,sequences)
        # Preserve the ODE and exact seam by selecting the actual curve closest
        # to the mean under time-integrated squared loss.
        shared=np.isfinite(sequences).all(axis=(0,2))
        if not shared.any():
            raise ValueError("Conditional clock nodes share no evaluable path times")
        distances=np.mean(np.sum((sequences[:,shared]-mean[shared])**2,axis=2),axis=1)
        medoid=int(np.argmin(distances))
        audit["conditional_mean_path"]=mean.tolist()
        audit["physical_medoid_path"]=sequences[medoid].tolist()
        audit["posterior_effective_nodes"]=float(1/(prob@prob))
    costs = []
    for correlated in range(len(components)):
        r = likelihood.evaluate(x, False, bool(correlated))
        costs.append(-.5*r@r-likelihood.log_normalizer(x, bool(correlated)))
    result = opts[0]
    result.x = x
    result.cost = float(-logsumexp(costs)+np.log(len(costs)))
    result.message = "Multiple-start and bounded-clock diagnostic " + method
    audit.update(branches=details, mixture_weights=weights.tolist())
    return result


def fit_depth3_rally(camera, observations, fit_mask, *, method="multistart", fixed_k=DEFAULT_DRAG,
                     use_terminal=False, confirmed_crossings=(), audit=None, body_reach=None, receiver=None):
    """Use only pixel, foot and manual event inputs; preserve the previous posture prior."""
    if method not in {"replicate", "multistart", "quadrature3", "quadrature5","external_drag",
                      "passage_soft","passage_conditional","clock_cells"}:
        raise ValueError("Unsupported depth3 rally method")
    if receiver is not None and method=="external_drag":
        raise ValueError("The receiver likelihood currently supports fixed drag only")
    corrected, feet = _foot_model(camera, observations)
    body_rows = set(body_reach.groups) if body_reach is not None else set()
    def evidence(positions):
        if not body_rows:
            return feet(positions)
        index, value, grad = feet(positions)
        keep = ~np.isin(index,list(body_rows))
        body_index, body_value, body_grad = body_reach(positions)
        return np.r_[index[keep], body_index], np.r_[value[keep], body_value], np.vstack([grad[keep],body_grad])
    cov = np.eye(2)*2.5**2 if observations.covariance_px2 is None else observations.covariance_px2
    corrected = replace(corrected, covariance_px2=cov+np.eye(2)*1.5**2)
    info = {} if audit is None else audit
    if method=="passage_conditional":
        if not confirmed_crossings or len(observations.contacts)>4:
            raise ValueError("Passage conditioning requires independently confirmed passages and up to four hits")
        if any(j<0 or j>=len(observations.contacts)-1 for j in confirmed_crossings):
            raise ValueError("A confirmed passage must end in another identified hit")
        info["known_passages"]=tuple(confirmed_crossings)
    per_stroke=method=="external_drag"
    def solve(problem,budget):
        if body_rows:
            # Foot coordinates still initialize every hit. Where landmark
            # integration already conditions on the foot, remove the stock
            # foot residual and the extra Gaussian foot precision exactly once.
            xy = problem.obs.feet_xy_m.copy()
            xy[list(body_rows)] = np.nan
            problem.obs = replace(problem.obs,feet_xy_m=xy)
        if per_stroke:
            # Transfer only the independent cross-flight scale. The centre
            # remains the pre-existing, externally supplied fixed coefficient.
            config_path=Path(__file__).resolve().parents[1]/"configs/depth3/rally-drag.json"
            sigma=json.loads(config_path.read_text(encoding="utf-8"))["log_drag_sd"]
            info.update(branches=[],mixture_weights=None,log_drag_sd=sigma)
            return _solve(problem,budget,bias_scale=4.,choose=True,time_fraction=0.,average=True,
                          drag_sigma=sigma,floor=0.,posture=True,replace_foot=False,land_prior=False)
        return _solver(problem,budget,method=method,audit=info,receiver=receiver)
    result = fit_rally(camera, corrected, fit_mask, fixed_k=fixed_k, robust=False, use_terminal=use_terminal,
                       drag="per_stroke" if per_stroke else "fixed",
                       confirmed_crossings=() if method=="passage_conditional" else confirmed_crossings, contact_evidence=evidence,
                       constrained_solver=solve)
    return _support_between_neighbours(camera, corrected, fit_mask, result)
