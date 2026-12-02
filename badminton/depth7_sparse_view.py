"""Sparse second-view observations with an uncertain, shared camera clock.

Only camera packets and the original monocular observations enter estimation.
Synthetic packet generation and truth scoring live in the experiment script.
"""
from copy import copy
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares
from scipy.special import logsumexp

from .depth2_rally import _bounded_clock, _foot_model, _support_between_neighbours
from .depth3_rally import _ClockLikelihood
from .flight import DEFAULT_DRAG
from .posterior import flight_states
from .rally import fit_rally


@dataclass(frozen=True)
class SparseView:
    camera: object
    times_s: np.ndarray
    pixels: np.ndarray
    pixel_sd: float = 1.
    clock_sd_s: float = 0.


def states_and_jacobian(problem, x, times, derivative=False):
    """Strictly continuous states and physical-coordinate position Jacobian."""
    tau, vel, drag = problem.unpack(x)
    times = np.asarray(times)
    owner = np.searchsorted(tau, times, side="right") - 1
    if np.any(owner < 0):
        raise ValueError("Second-view sample predates the first identified hit")
    position = x[:3].copy()
    jp = np.zeros((3, problem.d))
    jp[:, :3] = np.eye(3)
    states = np.empty((len(times), 6))
    jac = np.empty((len(times), 3, problem.d)) if derivative else None
    for j in range(problem.n):
        take = np.flatnonzero(owner == j)
        duration = times[take] - tau[j]
        if j + 1 < problem.n:
            duration = np.r_[duration, tau[j + 1] - tau[j]]
        if not len(duration):
            continue
        initial = np.r_[np.zeros(3), vel[j]]
        motion = flight_states(initial, duration, drag[j])
        world = motion.copy()
        world[:, :3] += position
        states[take] = world[:len(take)]
        if derivative:
            local = np.broadcast_to(jp, (len(duration), 3, problem.d)).copy()
            for axis in range(3):
                h = 2e-5 * max(1., abs(vel[j, axis]))
                pert = initial.copy()
                pert[3 + axis] += h
                local[:, :, 3 + 3*j + axis] += (
                    flight_states(pert, duration, drag[j])[:, :3] - motion[:, :3]) / h
            if problem.drag != "fixed":
                col = problem.kv + (j if problem.drag == "per_stroke" else 0)
                local[:, :, col] += (flight_states(initial, duration, drag[j]*np.exp(2e-5))[:, :3]
                                     - motion[:, :3]) / 2e-5
            local -= motion[:, 3:, None] * problem.tau_jac[j]
            if j + 1 < problem.n:
                local[-1] += motion[-1, 3:, None] * problem.tau_jac[j + 1]
                jp = local[-1].copy()
            jac[take] = local[:len(take)]
        if j + 1 < problem.n:
            position = world[-1, :3]
    return states, jac


def projection_jacobian(camera, points):
    # Differentiating only the projection avoids assumptions about k1.
    h = 1e-5
    return np.stack([(camera.project(points + h*np.eye(3)[a]) -
                      camera.project(points - h*np.eye(3)[a])) / (2*h) for a in range(3)], axis=-1)


class _Extended:
    """Only the bounds/scales needed by bounded-clock Laplace integration."""
    def __init__(self, original, packet):
        self.original = original
        self.free_clock = bool(len(packet.times_s) and packet.clock_sd_s > 0)
        self.d = original.d + int(self.free_clock)
        self.scale = np.r_[original.scale, packet.clock_sd_s] if self.free_clock else original.scale
        self.low = np.r_[original.low, -5*packet.clock_sd_s] if self.free_clock else original.low
        self.high = np.r_[original.high, 5*packet.clock_sd_s] if self.free_clock else original.high
        self.x0 = np.r_[original.x0, 0.] if self.free_clock else original.x0

    def __getattr__(self, key):
        return getattr(self.original, key)


class SparseLikelihood:
    def __init__(self, problem, packet):
        self.problem, self.packet = problem, packet
        self.base = _ClockLikelihood(problem)
        self.extended = _Extended(problem, packet)

    def extra(self, x, derivative):
        p, packet, extended = self.problem, self.packet, self.extended
        if not len(packet.times_s):
            return np.zeros((0, extended.d)) if derivative else np.zeros(0)
        offset = x[-1] if extended.free_clock else 0.
        state, jac = states_and_jacobian(p, x[:p.d], packet.times_s + offset, derivative)
        if not derivative:
            result = ((packet.camera.project(state[:, :3]) - packet.pixels) / packet.pixel_sd).ravel()
            return np.r_[result, offset/packet.clock_sd_s] if extended.free_clock else result
        dp = projection_jacobian(packet.camera, state[:, :3]) / packet.pixel_sd
        result = (dp @ jac).reshape(-1, p.d)
        if extended.free_clock:
            clock = np.einsum("nij,nj->ni", dp, state[:, 3:]).ravel()
            result = np.column_stack([result, clock])
            result = np.vstack([result, np.r_[np.zeros(p.d), 1/packet.clock_sd_s]])
        return result

    def evaluate(self, x, derivative, correlated):
        result = self.base.evaluate(x[:self.problem.d], derivative, correlated)
        if derivative and self.extended.free_clock:
            result = np.column_stack([result, np.zeros(len(result))])
        extra = self.extra(x, derivative)
        return np.vstack([result, extra]) if derivative else np.r_[result, extra]


def fit_sparse(camera, observations, mask, packet, audit=None, design=None):
    """Same frozen foot/noise model, augmented by a calibrated image packet."""
    audit = {} if audit is None else audit
    corrected, feet = _foot_model(camera, observations)
    corrected = replace(corrected, covariance_px2=observations.covariance_px2 + 1.5**2*np.eye(2))

    def solve(problem, budget):
        likelihood = SparseLikelihood(problem, packet)
        extended = likelihood.extended
        options, means, masses, details = [], [], [], []
        for correlated in (False, True):
            start = extended.x0 if not options else options[0].x
            opt = least_squares(lambda x: likelihood.evaluate(x, False, correlated), start,
                                jac=lambda x: likelihood.evaluate(x, True, correlated),
                                bounds=(extended.low, extended.high), x_scale=extended.scale,
                                max_nfev=budget, ftol=1e-7, xtol=1e-7, gtol=1e-6)
            if not opt.success:
                raise RuntimeError("Sparse-view noise branch did not converge: " + opt.message)
            mean, mass = _bounded_clock(extended, opt)
            mass -= likelihood.base.log_normalizer(opt.x[:problem.d], correlated)
            options.append(opt)
            means.append(mean)
            masses.append(mass)
            details.append(dict(correlated=correlated, cost=opt.cost, log_mass=mass, nfev=opt.nfev))
        weights = np.exp(masses-logsumexp(masses))
        mean = weights @ np.asarray(means)
        result = copy(options[0])
        result.x = mean[:problem.d]
        result.nfev = sum(o.nfev for o in options)
        result.cost = sum(w*.5*np.sum(likelihood.evaluate(mean, False, bool(i))**2)
                          for i, w in enumerate(weights))
        audit.update(branches=details, coherent_probability=weights[1],
                     estimated_camera_offset_s=float(mean[-1]) if extended.free_clock else 0.,
                     actual_packet_size=len(packet.times_s))
        if design is not None:
            design(problem, likelihood, mean, weights)
        return result

    fit = fit_rally(camera, corrected, mask, fixed_k=DEFAULT_DRAG, robust=False, use_terminal=False,
                    contact_evidence=feet, constrained_solver=solve)
    return _support_between_neighbours(camera, corrected, mask, fit)


def choose_times(problem, likelihood, mean, weights, times, camera, clock_sd, count=3):
    """Greedy whole-path A-optimal design; no reference states enter selection.

    One shared clock offset is marginalized, rather than assigning independent
    time errors to the chosen images. A working local information approximation
    averages the two noise-branch precisions before designing the packet.
    """
    state, jac = states_and_jacobian(problem, mean[:problem.d], times, True)
    scale = problem.scale
    info = sum(w*(likelihood.base.evaluate(mean[:problem.d], True, bool(i))*scale).T @
                 (likelihood.base.evaluate(mean[:problem.d], True, bool(i))*scale)
               for i, w in enumerate(weights))
    cov = np.linalg.inv(info)
    target = (jac * scale).reshape(-1, problem.d) / np.sqrt(len(times))
    sample = projection_jacobian(camera, state[:, :3]) @ (jac*scale)
    if clock_sd:
        d = problem.d + 1
        full = np.zeros((d, d))
        full[:-1, :-1] = cov
        full[-1, -1] = 1.
        cov = full
        target = np.column_stack([target, np.zeros(len(target))])
        sample = np.concatenate([sample, np.einsum("nij,nj->ni", projection_jacobian(camera, state[:, :3]),
                               state[:, 3:])[:, :, None]*clock_sd], axis=-1)
    windows = np.array([[w.earliest_s, w.latest_s] for w in problem.obs.contacts])
    # Candidate exposures stay inside one flight even over the allowed camera
    # offset range. The packet's native sensor is checked on predicted pixels.
    guard = max(.04, 5*clock_sd+.01)
    use = times > windows[0, 1] + guard
    use &= times < times[-1] - guard
    for low, high in windows[1:]:
        use &= (times < low-guard) | (times > high+guard)
    uv = camera.project(state[:, :3])
    use &= np.all((uv >= 0) & (uv < camera.image_size), axis=1)
    eligible = list(np.flatnonzero(use))
    if len(eligible) < count:
        raise ValueError("Not enough predicted visible second-view exposures")
    selected, curve = [], [float(np.sum((target@cov)*target))]
    for _ in range(count):
        best = None
        for i in eligible:
            h = sample[i]
            updated = cov - cov@h.T@np.linalg.solve(np.eye(2)+h@cov@h.T, h@cov)
            loss = float(np.sum((target@updated)*target))
            if best is None or loss < best[0]:
                best = loss, i, updated
        loss, index, cov = best
        selected.append(index)
        eligible.remove(index)
        curve.append(loss)
    return dict(indices=[int(i) for i in selected], times_s=times[selected].tolist(),
                local_path_mean_variance_m2=curve, all_candidate_indices=np.flatnonzero(use).tolist(),
                target="mean squared three-dimensional path uncertainty", clock_sd_s=clock_sd)
