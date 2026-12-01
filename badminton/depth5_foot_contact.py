"""Condition the selected model's foot proxy on a noisy binary ground-contact bit."""
from dataclasses import replace
from functools import partial

import numpy as np

from .depth2_rally import _solve, _support_between_neighbours
from .flight import DEFAULT_DRAG
from .rally import fit_rally


PRIOR_AIR = .06 / .22
AIR_MEAN = .22
AIR_VARIANCE = (.09 + .09) / .31 * .1**2
OTHER_VARIANCE = .11**2 - PRIOR_AIR * AIR_VARIANCE - PRIOR_AIR * (1 - PRIOR_AIR) * AIR_MEAN**2


def height_moments(bit, reliability):
    """Return mean and variance after one observation with equal sensitivity/specificity."""
    if bit == "missing":
        return .06, .11**2
    if bit not in ("air", "ground") or not .5 <= reliability <= 1.:
        raise ValueError("Expected an air/ground/missing label with reliability in [0.5, 1]")
    given_air = reliability if bit == "air" else 1. - reliability
    air_weight = PRIOR_AIR * given_air
    probability = air_weight / (air_weight + (1. - PRIOR_AIR) * (1. - given_air))
    mean = probability * AIR_MEAN
    variance = OTHER_VARIANCE + probability * AIR_VARIANCE + probability * (1. - probability) * AIR_MEAN**2
    return mean, variance


def condition_feet(camera, observations, bits, reliability):
    if len(bits) != len(observations.contacts):
        raise ValueError("Need one symbol per manual contact")
    xy = observations.feet_xy_m.copy()
    indices = np.flatnonzero(np.isfinite(xy).all(axis=1))
    derivatives = (camera.center[:2] - xy[indices]) / camera.center[2]
    gradients = []
    for index, direction in zip(indices, derivatives):
        mean, variance = height_moments(bits[index], reliability)
        xy[index] += mean * direction
        covariance = .56**2 * np.eye(2) + variance * np.outer(direction, direction)
        # The shared rally solver already applies unit horizontal foot precision.
        eig, vec = np.linalg.eigh(np.linalg.inv(covariance) - np.eye(2))
        gradients.append(np.c_[np.sqrt(np.maximum(eig, 0.))[:, None] * vec.T, np.zeros(2)])
    gradients = np.array(gradients).reshape(-1, 2, 3)

    def evidence(points):
        residual = np.einsum("nij,nj->ni", gradients[:, :, :2], points[indices, :2] - xy[indices])
        return np.repeat(indices, 2), residual.ravel(), gradients.reshape(-1, 3)
    return replace(observations, feet_xy_m=xy), evidence


def fit_ground_bits(camera, observations, fit_mask, bits, reliability):
    """Only the letters in bits and the prescribed measurement reliability are new inputs."""
    cov = np.eye(2) * 2.5**2 if observations.covariance_px2 is None else observations.covariance_px2
    observations = replace(observations, covariance_px2=cov + np.eye(2) * 1.5**2)
    observations, evidence = condition_feet(camera, observations, bits, reliability)
    solver = partial(_solve, bias_scale=4., choose=True, time_fraction=0., average=True,
                     drag_sigma=None, floor=0., posture=True, replace_foot=False, land_prior=False)
    result = fit_rally(camera, observations, fit_mask, fixed_k=DEFAULT_DRAG, use_terminal=False,
                       contact_evidence=evidence, robust=False, drag="fixed", constrained_solver=solver)
    return _support_between_neighbours(camera, observations, fit_mask, result)
