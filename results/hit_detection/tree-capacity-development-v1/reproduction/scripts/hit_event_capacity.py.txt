"""Training diagnostic: independent row corrections for disjoint event groups.

This is not an inference model. It uses training group membership directly and
minimizes the original event loss over a box, without sharing feature parameters.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scripts.hit_event_tree_training import pack_groups, event_objective


def _minimum(derivative, lower, upper):
    if derivative(lower) >= 0:
        return lower
    if derivative(upper) <= 0:
        return upper
    return brentq(derivative, lower, upper, xtol=1e-13, rtol=1e-14)


def independent_event_fit(base_logits, regularizer, groups, *, limit=10.):
    """Minimize disjoint max-BCE groups plus quadratic priors on [-limit,limit].

    For a positive group, only one row needs a nonnegative correction. Enumerate
    its possible winner and solve each convex scalar problem. For a negative
    group, optimize its maximum margin m: every row above m is reduced to m,
    while all other corrections stay zero. Rows outside all groups stay zero.
    Group overlaps are rejected because this separability would no longer hold.
    """
    base, prior = np.asarray(base_logits, float), np.asarray(regularizer, float)
    if (base.ndim != 1 or not len(base) or prior.shape != base.shape
            or not np.isfinite(base).all() or not np.isfinite(prior).all()
            or (prior < 0).any() or not np.isfinite(limit) or limit <= 0):
        raise ValueError('Expected finite logits, nonnegative priors and a positive box limit')
    packed = {key: pack_groups(groups[key], len(base)) for key in ('positive', 'negative')}
    seen = set()
    for key in packed:
        for group in groups[key]:
            if seen.intersection(group['rows']):
                raise ValueError('Independent optimization requires disjoint event groups')
            seen.update(group['rows'])
    correction = np.zeros(len(base))
    details = {'positive': [], 'negative': []}
    for key in packed:
        scales = .5 * packed[key]['weights'] / packed[key]['weights'].sum()
        for group, scale in zip(groups[key], scales):
            ids = np.asarray(group['rows'], int)
            b, q = base[ids], prior[ids]
            top = float(b.max())
            if key == 'positive':
                candidates = []
                for j, (margin, penalty) in enumerate(zip(b, q)):
                    lower = max(0., top - margin)
                    if lower > limit:
                        continue
                    value = _minimum(lambda d: -scale * expit(-margin-d) + 2*penalty*d,
                                     lower, limit)
                    loss = scale*np.logaddexp(0, -margin-value) + penalty*value*value
                    candidates.append((float(loss), j, value))
                _, winner, value = min(candidates)
                correction[ids[winner]] = value
            else:
                level = _minimum(lambda m: scale*expit(m) + 2*np.dot(q, np.minimum(0., m-b)),
                                 top-limit, top)
                correction[ids] = np.minimum(0., level-b)
            delta = correction[ids]
            peak = float(np.max(b+delta))
            loss = float(scale*np.logaddexp(0, -peak if key == 'positive' else peak)
                         + np.dot(q, delta*delta))
            details[key].append(dict(maximum_logit=peak,objective=loss))
    loss, _, _, parts = event_objective(correction, base, packed['positive'], packed['negative'], prior)
    return dict(correction=correction, objective=loss, components=parts, groups=details, limit=float(limit))
