"""Conditional image-independent event evidence for a known ordinary net passage."""

import numpy as np

from .court import DOUBLES_HALF_WIDTH, net_height
from .posterior import flight_states


def passage_residual(path, hitter_side):
    """Stage 6.5 half-court, post-width and net-top one-sided residuals in metres/scales."""
    start_x, end_x = path[0, 0], path[-1, 0]
    side = hitter_side or (1. if start_x >= end_x else -1.)
    if start_x > end_x:
        path = path[::-1]
    # x is monotone in free flight. Score the nearest endpoint on a miss,
    # which makes the penalty continuous as a trajectory begins crossing.
    nearest_x = np.clip(0., path[0, 0], path[-1, 0])
    y = np.interp(nearest_x, path[:, 0], path[:, 1])
    z = np.interp(nearest_x, path[:, 0], path[:, 2])
    post_y = np.clip(y, -DOUBLES_HALF_WIDTH, DOUBLES_HALF_WIDTH)
    return np.array([min(side*start_x-.10, 0.)/.15, min(-side*end_x-.10, 0.)/.15,
                     (y-post_y)/.15, min(z-net_height(post_y), 0.)/.08])


def rally_passage(state, fractions, side, derivative):
    """Differentiate a passage wrt [launch xyz, velocity xyz, log k, duration]."""
    def path(parameters):
        return flight_states(parameters[:6], fractions*parameters[7], np.exp(parameters[6]))[:, :3]

    initial = path(state)
    residual = passage_residual(initial, side)
    if not derivative:
        return residual, None
    jac = np.zeros((len(residual), len(state)))
    for j in range(len(state)):
        step = 2e-5*max(1., abs(state[j]))
        if j < 3:
            shifted = initial.copy()
            shifted[:, j] += step
        else:
            moved = state.copy()
            moved[j] += step
            shifted = path(moved)
        jac[:, j] = (passage_residual(shifted, side)-residual)/step
    return residual, jac
