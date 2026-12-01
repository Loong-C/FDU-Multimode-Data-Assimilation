"""Regularization experiments for weak directions in continuous monocular rally fits."""

from dataclasses import replace
from functools import partial

import numpy as np
from scipy.special import logsumexp

from .depth2_rally import (
    _archetypes,
    _bounded_clock,
    _foot_model,
    _solve,
    _support_between_neighbours,
    _weights,
)
from .depth3_rally import _ClockLikelihood, fit_depth3_rally
from .flight import DEFAULT_DRAG
from .rally import fit_rally


class _AffinePixels(_ClockLikelihood):
    """Marginalize video-coordinate offsets and slow linear drift separately for each shot."""

    def __init__(self, problem, sd):
        super().__init__(problem)
        self.sd = sd

    def transform(self, x, correlated):
        p = self.problem
        start = p.unpack(x)[0]
        owner = np.searchsorted(start, p.t, side="right") - 1
        key = (tuple(owner), correlated)
        if key not in self.transforms:
            groups = []
            for j in range(p.n):
                take = np.flatnonzero(owner == j)
                if not len(take):
                    continue
                t = p.t[take]
                relative = 2 * (t - t.min()) / max(0.04, np.ptp(t)) - 1 if len(t) > 1 else np.zeros(1)
                W = p.whitener[take]
                # sd is the marginal per-coordinate error at the observation ends.
                design = [self.sd / np.sqrt(2) * W, self.sd / np.sqrt(2) * relative[:, None, None] * W]
                if correlated and j in self.groups and len(take) >= 3:
                    inverse = np.linalg.inv(W)
                    sigma = np.median(np.sqrt(np.sum(inverse**2, axis=(1, 2)) / 2))
                    design.append(4 * sigma * W)
                G = np.concatenate(design, axis=2).reshape(2 * len(take), -1)
                u, s, _ = np.linalg.svd(G, full_matrices=False)
                matrix = np.eye(len(G)) - (u * (1 - (1 + s * s) ** (-0.5))) @ u.T
                ids = (2 * take[:, None] + np.arange(2)).ravel()
                groups.append((ids, matrix, float(np.log1p(s * s).sum())))
            self.transforms[key] = groups
        return self.transforms[key]


class _SmoothPixels(_ClockLikelihood):
    """Use the archived exponential covariance while retaining the selected posture/foot factors."""

    def transform(self, x, correlated):
        owner = tuple(np.searchsorted(self.problem.t, self.problem.unpack(x)[0], side="left"))
        key = (owner, correlated)
        if key not in self.transforms:
            self.transforms[key] = _weights(
                self.problem, self.groups if correlated else [], x, bias_scale=4.0, floor=3.0
            )
        return self.transforms[key]


def _pixel_solver(problem, budget, sd=None):
    # The mixture assigns equal model priors before observing the ball centers.
    # Both white and GP branches retain the optional short-shot offset.
    models = (
        [_ClockLikelihood(problem), _SmoothPixels(problem)] if sd is None else [_AffinePixels(problem, sd)]
    )
    fits = []
    means = []
    scores = []
    branches = []
    for likelihood in models:
        start = problem.x0
        for correlated in [False, True] if likelihood.groups else [False]:
            opt = likelihood.fit(start, correlated, budget)
            start = opt.x
            fits.append(opt)
            branches.append((likelihood, correlated))
            mean, weight = _bounded_clock(problem, opt)
            means.append(mean)
            scores.append(weight - likelihood.log_normalizer(opt.x, correlated))
    prob = np.exp(scores - logsumexp(scores))
    estimate = prob @ np.asarray(means)
    costs = []
    for likelihood, correlated in branches:
        r = likelihood.evaluate(estimate, False, correlated)
        costs.append(-0.5 * r @ r - likelihood.log_normalizer(estimate, correlated))
    fit = fits[0]
    fit.x = estimate
    fit.cost = float(np.log(len(fits)) - logsumexp(costs))
    if not all(o.success for o in fits):
        fit.success = False
        fit.message = "At least one image-error branch failed to converge"
    return fit


class StabilityPrior:
    def __init__(self, method, feet_xy=None):
        self.method = method
        self.raw_feet = feet_xy
        self.foot_weights = None
        self.selected = None

    def set_foot_weights(self, problem):
        """Contact-space image covariance with other states and contact times profiled out."""
        _, jac, _, contact_jac = problem.evaluate(problem.x0, True)
        jac = jac[: 2 * len(problem.t)] * problem.scale
        # Use a weak numerical ridge in physically standardized parameter space.
        _, singular, vt = np.linalg.svd(jac, full_matrices=True)
        padded = np.zeros(problem.d)
        padded[: len(singular)] = singular
        inverse_root = vt.T / np.sqrt(padded**2 + 1e-8)
        self.selected = np.flatnonzero(np.isfinite(problem.obs.feet_xy_m).all(axis=1))
        self.foot_weights = []
        for j in self.selected:
            feet = problem.obs.feet_xy_m[j]
            slope = (problem.camera.center[:2] - feet) / problem.camera.center[2]
            footprint = 0.56**2 * np.eye(2) + 0.11**2 * np.outer(slope, slope)
            whitener = np.linalg.inv(np.linalg.cholesky(footprint))
            image_root = whitener @ (contact_jac[j, :2] * problem.scale) @ inverse_root
            eig, vec = np.linalg.eigh(image_root @ image_root.T)
            ratio = np.maximum(eig, 0) / (1 + np.maximum(eig, 0))
            if self.method == "foot_iso":
                ratio[:] = ratio.mean()
            # Extra precision up to one independent-foot-model precision. This
            # is a regularization sweep, not a second observed foot.
            weights = np.sqrt(ratio)[:, None] * (vec.T @ whitener)
            self.foot_weights.append(weights)
        self.foot_weights = np.asarray(self.foot_weights).reshape(-1, 2, 2)

    def motion(self, velocity):
        prototypes, _ = _archetypes()
        horizontal = np.maximum(np.linalg.norm(velocity[:, :2], axis=1), 0.1)
        vertical = velocity[:, 2]
        features = np.column_stack((np.log(horizontal), np.arctan2(vertical, horizontal)))
        widths = np.array([0.45, 0.25])
        diff = (features[:, None] - prototypes) / widths
        logits = -0.5 * np.sum(diff**2, axis=2)
        normal = logsumexp(logits, axis=1)
        residual = np.sqrt(np.maximum(2 * (np.log(len(prototypes)) - normal), 1e-12))
        prob = np.exp(logits - normal[:, None])
        slope = np.einsum("nc,ncd->nd", prob, diff / widths) / residual[:, None]
        norm = horizontal**2 + vertical**2
        dh = velocity[:, :2] / horizontal[:, None]
        dh[np.linalg.norm(velocity[:, :2], axis=1) <= 0.1] = 0.0
        gradient = np.column_stack(
            (
                (slope[:, 0] / horizontal - slope[:, 1] * vertical / norm)[:, None] * dh,
                slope[:, 1] * horizontal / norm,
            )
        )
        return residual, gradient

    def evaluate(self, problem, x, pos, jac, derivative):
        blocks = []
        if self.method in {"reach_xy", "reach_xyz"}:
            ids = np.flatnonzero(np.isfinite(self.raw_feet).all(axis=1))
            foot = self.raw_feet[ids]
            slope = (problem.camera.center[:2] - foot) / problem.camera.center[2]
            # Ground backprojection for uncertain foot elevation forms a 3D
            # line. Permit up to .35m elevation and a .25m torso lean/lunge.
            # The upper body reference at rest is around 1.4m above the foot,
            # with an additional .2m allowance in any spatial direction.
            origin = np.column_stack((foot, np.full(len(foot), 1.4)))
            axis = np.column_stack((slope, np.ones(len(foot))))
            delta = pos[ids] - origin
            if self.method == "reach_xy":
                axis[:, 2] = 0
                delta[:, 2] = 0
            h = np.clip(np.sum(delta * axis, axis=1) / np.maximum(1e-12, np.sum(axis**2, axis=1)), 0, 0.35)
            offset = delta - h[:, None] * axis
            allowance = 0.25 if self.method == "reach_xy" else 0.20
            d = np.linalg.norm(offset, axis=1)
            # Rough sum of shoulder-to-hand and effective racket length.
            # No extra penalty inside this conservative body envelope.
            excess = d - (1.30 + allowance)
            sd = 0.14
            residual = np.maximum(excess, 0) / sd
            if derivative:
                grad = (excess > 0)[:, None] * offset / np.maximum(d[:, None], 1e-8) / sd
                blocks.append(np.einsum("ni,nid->nd", grad, jac[ids]))
            else:
                blocks.append(residual)
        if self.method in {"foot_weak", "foot_iso", "weak_and_speed"}:
            if self.foot_weights is None:
                self.set_foot_weights(problem)
            delta = pos[self.selected, :2] - problem.obs.feet_xy_m[self.selected]
            if derivative:
                blocks.append((self.foot_weights @ jac[self.selected, :2]).reshape(-1, problem.d))
            else:
                blocks.append((self.foot_weights @ delta[:, :, None]).ravel())
        if self.method in {"speed_all", "speed_end", "weak_and_speed"}:
            ids = np.arange(problem.n) if self.method == "speed_all" else np.array([problem.n - 1])
            residual, grad = self.motion(problem.unpack(x)[1][ids])
            if derivative:
                gradients = np.zeros((len(ids), problem.d))
                gradients[np.arange(len(ids))[:, None], 3 + 3 * ids[:, None] + np.arange(3)] = grad
                blocks.append(gradients)
            else:
                blocks.append(residual)
        return np.concatenate(blocks, axis=0)


def fit_stability_rally(camera, observations, fit_mask, method):
    """Accept native observations only. Every finite perturbation initializes independently."""
    if method in {"gp07", "gp15", "gp30", "gp_mix", "affine15", "affine30"}:
        # The old process ablation lacked both the selected posture factor and
        # the independent pixel error floor. Keep both in this matched ablation.
        amplitude = {
            "gp07": 0.7,
            "gp15": 1.5,
            "gp30": 3.0,
            "gp_mix": None,
            "affine15": 1.5,
            "affine30": 3.0,
        }[method]
        corrected, foot = _foot_model(camera, observations)
        cov = observations.covariance_px2
        if cov is None:
            cov = np.eye(2) * 2.5**2
        corrected = replace(corrected, covariance_px2=cov + np.eye(2) * 1.5**2)
        solver = (
            partial(_pixel_solver, sd=amplitude)
            if method.startswith("affine") or method == "gp_mix"
            else partial(
                _solve,
                bias_scale=4.0,
                choose=True,
                time_fraction=0.0,
                average=True,
                drag_sigma=None,
                floor=amplitude,
                posture=True,
                replace_foot=False,
                land_prior=False,
            )
        )
        fit = fit_rally(
            camera,
            corrected,
            fit_mask,
            robust=False,
            use_terminal=False,
            fixed_k=DEFAULT_DRAG,
            contact_evidence=foot,
            constrained_solver=solver,
        )
        return _support_between_neighbours(camera, corrected, fit_mask, fit)
    if method not in {
        "foot_weak",
        "foot_iso",
        "speed_all",
        "speed_end",
        "weak_and_speed",
        "reach_xy",
        "reach_xyz",
    }:
        raise ValueError(f"Unknown stability prior {method}")
    return fit_depth3_rally(
        camera,
        observations,
        fit_mask,
        method="replicate",
        receiver=StabilityPrior(method, observations.feet_xy_m),
    )
