"""Full-batch event derivatives and portable regression-tree export."""
import numpy as np
from scipy.special import expit
from badminton.hit_tree_residual import empty_forest, validate_forest


def pack_groups(groups, row_count):
    if not groups or not isinstance(row_count, (int, np.integer)) or row_count <= 0:
        raise ValueError('Expected nonempty groups and a positive row count')
    width = max(len(g['rows']) for g in groups)
    indices = np.zeros((len(groups), width), np.int64); valid = np.zeros_like(indices, bool)
    weights = np.asarray([g['weight'] for g in groups], float)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('Expected positive finite group weights')
    for i, group in enumerate(groups):
        rows = np.asarray(group['rows'])
        if (rows.ndim != 1 or not len(rows) or not np.issubdtype(rows.dtype, np.integer)
                or rows.min() < 0 or rows.max() >= row_count or len(set(rows.tolist())) != len(rows)):
            raise ValueError('Expected distinct valid candidate rows in every group')
        indices[i, :len(rows)] = rows; valid[i, :len(rows)] = True
    return dict(indices=indices, valid=valid, weights=weights)


def event_objective(correction, base_logits, positive, negative, regularizer):
    """Mean positive/negative max-BCE plus a fixed quadratic correction prior.

    Equal maxima share the logit derivative uniformly. The returned diagonal
    curvature shares the same responsibility; it is exact away from max ties
    and only a local fitting surrogate at ties. A full-objective line search
    must check each proposed tree because the winning frames can change.
    """
    d, base, penalty = (np.asarray(v, float) for v in (correction, base_logits, regularizer))
    if (d.ndim != 1 or not len(d) or base.shape != d.shape or penalty.shape != d.shape
            or not all(np.isfinite(v).all() for v in (d, base, penalty)) or (penalty < 0).any()):
        raise ValueError('Expected finite aligned logits, corrections and nonnegative priors')
    logits = base + d; gradient = 2*penalty*d; curvature = 2*penalty.copy()
    components = dict(prior=float(np.dot(penalty, d*d)))
    for label, group in ((1, positive), (0, negative)):
        ids, valid, weights = (np.asarray(group[k]) for k in ('indices', 'valid', 'weights'))
        if (ids.ndim != 2 or not np.issubdtype(ids.dtype, np.integer) or not len(ids)
                or valid.shape != ids.shape or valid.dtype != bool or not valid.any(axis=1).all()
                or ids.min() < 0 or ids.max() >= len(d) or weights.shape != (len(ids),)
                or not np.isfinite(weights).all() or (weights <= 0).any()):
            raise ValueError('Expected nonempty padded groups with positive finite weights')
        values = np.where(valid, logits[ids], -np.inf); peaks = values.max(axis=1)
        selected = valid & (values == peaks[:, None])
        responsibility = selected / selected.sum(axis=1)[:, None]
        scale = .5*weights/weights.sum(); probability = expit(peaks)
        loss = np.logaddexp(0, -peaks if label else peaks)
        components['positive' if label else 'negative'] = float(np.dot(scale, loss))
        g = (scale*(probability-label))[:, None]*responsibility
        h = (scale*probability*(1-probability))[:, None]*responsibility
        np.add.at(gradient, ids[valid], g[valid]); np.add.at(curvature, ids[valid], h[valid])
    return sum(components.values()), gradient, curvature, components


def export_tree(estimator, *, scale=1., leaf_limit=2.5):
    if not np.isfinite(scale) or scale < 0 or not np.isfinite(leaf_limit) or leaf_limit <= 0:
        raise ValueError('Expected a finite nonnegative scale and positive leaf limit')
    source = estimator.tree_; rows = np.arange(source.node_count, dtype=np.int64)
    leaf = source.children_left == -1
    result = dict(roots=np.array([0], np.int64),
        left=np.where(leaf, rows, source.children_left).astype(np.int64),
        right=np.where(leaf, rows, source.children_right).astype(np.int64),
        feature=np.where(leaf, 0, source.feature).astype(np.int64),
        threshold=np.where(leaf, 0., source.threshold).astype(np.float64),
        value=np.where(leaf, np.clip(source.value[:,0,0], -leaf_limit, leaf_limit)*scale, 0.),
        depth=int(estimator.get_depth()))
    validate_forest(result)
    return result


def constant_tree(value):
    if not np.isfinite(value): raise ValueError('Expected a finite constant correction')
    result = empty_forest()
    result.update(roots=np.array([0], np.int64), left=np.array([0], np.int64), right=np.array([0], np.int64),
        feature=np.array([0], np.int64), threshold=np.array([0.]), value=np.array([value], float))
    return result
