"""Endpoint shooting with the frozen foot, pixel-mixture and bounded-clock model.

The optimization coordinates change; posterior mass and means retain the original
launch-state measure. No extra camera or simulator reference enters this module.
"""
from copy import copy
from dataclasses import replace
import time

import numpy as np
from scipy.optimize import least_squares, OptimizeResult
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

from . import bvp_flight
from .depth2_rally import _bounded_clock, _foot_model, _posture, _support_between_neighbours
from .depth3_rally import _ClockLikelihood
from .flight import DEFAULT_DRAG
from .inverse import LOWER, UPPER, PRIOR_MEAN, PRIOR_STD
from .observations import FOOT_SD
from .posterior import flight_states, landing_event, soft_l1_residual
from .rally import fit_rally
from .crossing import rally_passage


class EndpointProblem:
    """Local endpoint residuals and a conservative exact dependency pattern."""
    def __init__(self, problem, likelihood, start, steps=64):
        self.p, self.likelihood, self.steps = problem, likelihood, steps
        self.n, self.d, self.tv = problem.n, problem.d, problem.tv
        if problem.drag != "fixed":
            raise ValueError("BVP v1 retains independently fixed drag; no free per-shot drag")
        tau, velocity, drag = problem.unpack(start)
        clocks = np.r_[tau, max(problem.end, tau[-1]+1e-5)]
        nodes = [start[:3].copy()]
        for j, duration in enumerate(np.diff(clocks)):
            nodes.append(flight_states(np.r_[nodes[-1], velocity[j]], [duration], drag[j])[0, :3])
        self.x0 = np.r_[np.array(nodes).ravel(), start[self.tv:]]
        self.low = np.r_[LOWER[:3], np.full(3*self.n, -100.), problem.low[self.tv:]]
        self.high = np.r_[UPPER[:3], np.full(3*self.n, 100.), problem.high[self.tv:]]
        self.scale = np.r_[np.tile(PRIOR_STD[:3], self.n+1), problem.scale[self.tv:]]
        self.guess = velocity.copy()
        self.last_q = None
        self.last = None
        self.calls = 0
        self.shooting_iterations = 0
        self.pattern = None

    def unpack(self, q):
        nodes = q[:self.tv].reshape(self.n+1, 3)
        tau = self.p.nominal.copy()
        tau[self.p.vary] += q[self.tv:]
        return nodes, np.r_[tau, max(self.p.end, tau[-1]+1e-5)]

    def flight(self, q):
        if self.last_q is not None and np.array_equal(q, self.last_q):
            return self.last
        nodes, clocks = self.unpack(q)
        duration = np.diff(clocks)
        velocity, grid, mismatch, iterations = bvp_flight.solve(np.diff(nodes, axis=0), duration,
            self.p.fixed_k, self.guess, self.steps)
        self.guess = velocity
        owner = np.searchsorted(clocks[:-1], self.p.t, side="right")-1
        fractions = (self.p.t-clocks[owner])/duration[owner]
        world = nodes[owner]+bvp_flight.interpolate(grid, owner, fractions, duration)
        self.last_q, self.last = q.copy(), (nodes, clocks, velocity, world, mismatch)
        self.calls += 1
        self.shooting_iterations += iterations
        return self.last

    def to_launch(self, q, refine=True):
        nodes, clocks, velocity, _, mismatch = self.flight(q)
        errors = np.linalg.norm(mismatch, axis=1).tolist()
        if refine:
            velocity, errors = bvp_flight.refine_native(nodes, clocks, velocity, np.full(self.n, self.p.fixed_k))
        return np.r_[nodes[0], velocity.ravel(), q[self.tv:]], errors

    def residual(self, q, correlated, dependency=False):
        p = self.p
        nodes, clocks, velocity, world, mismatch = self.flight(q)
        positions = nodes[:-1]
        original = np.r_[nodes[0], velocity.ravel(), q[self.tv:]]
        pieces, dependencies = [], []
        def columns(segments=(), contacts=(), clocks_only=()):
            cols = set()
            for j in segments:
                cols.update(range(3*j, 3*j+6))
                for contact in (j, j+1):
                    if contact < self.n and contact in p.vary:
                        cols.add(self.tv+int(np.flatnonzero(p.vary == contact)[0]))
            for j in contacts:
                cols.update(range(3*j, 3*j+3))
            for j in clocks_only:
                if j in p.vary:
                    cols.add(self.tv+int(np.flatnonzero(p.vary == j)[0]))
            return sorted(cols)
        def add(value, cols):
            value = np.asarray(value).ravel()
            pieces.append(value)
            if dependency:
                if isinstance(cols, list) and (not cols or isinstance(cols[0], (int, np.integer))):
                    dependencies.extend([cols]*len(value))
                else:
                    dependencies.extend(cols)
        projected, _, depth = p._project(world)
        pixels = np.einsum("nij,nj->ni", p.whitener, projected-p.uv).ravel()
        for indices, transform, _ in self.likelihood.transform(original, correlated):
            pixels[indices] = transform@pixels[indices]
        pixels = soft_l1_residual(pixels, 2.)
        # A frame may change owner inside the manual windows. Include every
        # possible adjacent segment, instead of trusting the current owner.
        windows = np.array([[w.earliest_s, w.latest_s] for w in p.obs.contacts])
        per_pixel = []
        for t in p.t:
            possible = [j for j in range(self.n) if t >= windows[j, 0] and (j == self.n-1 or t <= windows[j+1, 1])]
            per_pixel.append(columns(segments=possible))
        add(pixels, [cols for cols in per_pixel for _ in range(2)])
        add(np.minimum(depth-1e-5, 0.)/.01, per_pixel)
        for j in range(self.n):
            add((positions[j]-PRIOR_MEAN[:3])/PRIOR_STD[:3], columns(contacts=[j]))
        for j in range(self.n):
            add(velocity[j]/PRIOR_STD[3:], columns(segments=[j]))
        feet = np.flatnonzero(np.isfinite(p.obs.feet_xy_m).all(axis=1))
        for j in feet:
            add((positions[j, :2]-p.obs.feet_xy_m[j])/FOOT_SD, columns(contacts=[j]))
        if p.contact_evidence is not None:
            indices, residuals, _ = p.contact_evidence(positions)
            add(residuals, [columns(contacts=[j]) for j in indices])
        for bound, lower in ((LOWER[:3], True), (UPPER[:3], False)):
            delta = positions-bound
            active = delta < 0 if lower else delta > 0
            for j in range(self.n):
                add(np.where(active[j], delta[j], 0.)/.005, columns(contacts=[j]))
        ground = p.terminal and p.terminal.kind == "ground"
        if not ground:
            add(min(nodes[-1, 2], 0.)/.005, columns(contacts=[self.n]))
        if p.terminal and p.terminal.kind == "net":
            add(nodes[-1, 0]/.15, columns(contacts=[self.n]))
        if ground:
            initial = np.r_[positions[-1], velocity[-1]]
            initial[2] = max(initial[2], 0.)
            duration = landing_event(initial, p.fixed_k)[0]
            add((clocks[-2]+duration-p.terminal.time_s)/p.terminal.sigma_s, columns(segments=[self.n-1]))
        add(np.zeros(len(p.vary)), columns(clocks_only=p.vary))
        for j, (fractions, side) in p.passages.items():
            state = np.r_[positions[j], velocity[j], np.log(p.fixed_k), clocks[j+1]-clocks[j]]
            add(rally_passage(state, fractions, side, False)[0], columns(segments=[j]))
        if p.obs.audio:
            raise ValueError("BVP v1 does not yet support audio likelihoods")
        posture = _posture(positions, velocity)
        add(posture, [columns(segments=[j]) for j in range(self.n)])
        # Identically zero at valid endpoint solutions. Infeasible numerical
        # trials must not break continuity or evade the original velocity box.
        for j in range(self.n):
            numerical_excess = np.sign(mismatch[j])*np.maximum(abs(mismatch[j])-1e-9, 0.)
            add(numerical_excess/.001, columns(segments=[j]))
        if dependency:
            pattern = np.zeros((sum(len(r) for r in pieces), self.d), bool)
            for i, cols in enumerate(dependencies):
                pattern[i, cols] = True
            return np.concatenate(pieces), csr_matrix(pattern)
        return np.concatenate(pieces)


def fit_bvp_rally(camera, observations, fit_mask, *, fixed_k=DEFAULT_DRAG, use_terminal=False,
                  confirmed_crossings=(), contact_evidence=None, max_nfev=180, steps=64,
                  audit=None, mode="mixture"):
    """Compatible RallyFit entry; all additional evidence must be provided explicitly."""
    if mode not in {"mixture", "map"}:
        raise ValueError("mode must be mixture or map")
    audit = {} if audit is None else audit
    started = time.perf_counter()
    covariance = np.eye(2)*2.5**2 if observations.covariance_px2 is None else observations.covariance_px2
    corrected = replace(observations, covariance_px2=covariance+1.5**2*np.eye(2))
    corrected, feet = _foot_model(camera, corrected)
    evidence = feet
    if contact_evidence is not None:
        def evidence(points):
            return tuple(np.concatenate(pair, axis=0) for pair in zip(feet(points), contact_evidence(points)))
    def solver(p, budget):
        likelihood = _ClockLikelihood(p)
        results, details = [], []
        for correlated in (False, True) if mode == "mixture" and likelihood.groups else (False,):
            start = p.x0 if not results else results[0].x
            endpoint = EndpointProblem(p, likelihood, start, steps)
            _, sparsity = endpoint.residual(endpoint.x0, correlated, True)
            result = least_squares(lambda q:endpoint.residual(q, correlated), endpoint.x0,
                jac="3-point", jac_sparsity=sparsity, diff_step=2e-5,
                bounds=(endpoint.low, endpoint.high), x_scale=endpoint.scale,
                ftol=1e-8, xtol=1e-8, gtol=1e-6, max_nfev=budget,
                tr_options=dict(atol=1e-10, btol=1e-10, maxiter=500))
            x, native_error = endpoint.to_launch(result.x, True)
            before = likelihood.evaluate(x, False, correlated)
            approximate = endpoint.residual(result.x, correlated)[:-3*p.n]
            residual_difference = float(np.max(abs(before-approximate)))
            if max(native_error) > 1e-8 or np.any(x < p.low-1e-7) or np.any(x > p.high+1e-7):
                raise RuntimeError("Endpoint solution violates native continuity or launch-state bounds")
            # A short exact polish removes RK4/interpolation and stopping error;
            # the expensive main solve remains in local endpoint coordinates.
            precise = least_squares(lambda y:likelihood.evaluate(y, False, correlated),
                np.clip(x, p.low+1e-12, p.high-1e-12), jac=lambda y:likelihood.evaluate(y, True, correlated),
                bounds=(p.low, p.high), x_scale=p.scale, max_nfev=16,
                ftol=1e-9, xtol=1e-9, gtol=1e-7)
            if not precise.success:
                raise RuntimeError("Native likelihood refinement did not converge: "+precise.message)
            results.append(precise)
            details.append(dict(correlated=correlated, endpoint_success=bool(result.success),
                endpoint_nfev=result.nfev, residual_calls=endpoint.calls,
                shooting_iterations=endpoint.shooting_iterations, sparse_columns=p.d,
                sparsity_fraction=float(sparsity.nnz/np.prod(sparsity.shape)),
                native_endpoint_max_error_m=max(native_error), maximum_native_residual_difference=residual_difference,
                native_refinement_nfev=precise.nfev, native_refinement_parameter_change=float(np.linalg.norm(precise.x-x)),
                final_cost=precise.cost))
        result = copy(results[0])
        if len(results) == 2:
            means, masses = zip(*[_bounded_clock(p, opt) for opt in results])
            masses = [value-likelihood.log_normalizer(opt.x, bool(i)) for i, (value, opt) in enumerate(zip(masses, results))]
            weights = np.exp(masses-logsumexp(masses))
            result.x = weights@np.asarray(means)
            cost = [-.5*np.sum(likelihood.evaluate(result.x, False, bool(i))**2)-likelihood.log_normalizer(opt.x, bool(i))
                    for i, opt in enumerate(results)]
            result.cost = float(-logsumexp(cost)+np.log(2.))
            audit.update(coherent_probability=float(weights[1]))
        result.nfev = sum(r["endpoint_nfev"]+r["native_refinement_nfev"] for r in details)
        result.message = "BVP endpoint solve, native likelihood polish, original-coordinate posterior measure"
        audit.update(branches=details, clock_count=len(p.vary),
            clock_rule="28-point tensor Gauss-Legendre" if 0 < len(p.vary) <= 3 and len(results) == 2 else "same MAP fallback as frozen implementation",
            posterior_measure="Original first-position/outgoing-velocity coordinates; no endpoint-space Jacobian prior substituted")
        return result
    fit = fit_rally(camera, corrected, fit_mask, fixed_k=fixed_k, robust=False, use_terminal=use_terminal,
                    confirmed_crossings=confirmed_crossings, contact_evidence=evidence,
                    constrained_solver=solver, max_nfev=max_nfev)
    fit = _support_between_neighbours(camera, corrected, fit_mask, fit)
    audit["elapsed_s"] = time.perf_counter()-started
    return fit
