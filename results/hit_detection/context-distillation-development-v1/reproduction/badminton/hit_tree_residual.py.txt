"""Experimental numeric-only tree corrections to a frozen trajectory model."""
import numpy as np
from . import hit_trajectory_fusion as fusion


VERSION = 'trajectory-event-tree-residual-v1'
FEATURE_COUNT = fusion.INPUT_WIDTH + fusion.POSE_WIDTH + 1
NODE_KEYS = ('left', 'right', 'feature', 'threshold', 'value')


def encode_inputs(trajectory, pose, gate):
    x, p, g = np.asarray(trajectory), np.asarray(pose), np.asarray(gate)
    if (x.ndim != 2 or x.shape[1] != fusion.INPUT_WIDTH
            or p.shape != (len(x), fusion.POSE_WIDTH) or g.shape != (len(x),)
            or g.dtype != bool or not np.isfinite(x).all() or not np.isfinite(p).all()):
        raise ValueError('Expected aligned finite trajectory/pose features and a boolean gate')
    return np.column_stack((x, np.where(g[:, None], p, 0), g)).astype(np.float32)


def empty_forest():
    return dict(roots=np.empty(0, np.int64), left=np.empty(0, np.int64),
                right=np.empty(0, np.int64), feature=np.empty(0, np.int64),
                threshold=np.empty(0, np.float64), value=np.empty(0, np.float64), depth=0)


def validate_forest(forest):
    roots = np.asarray(forest['roots'])
    arrays = {k: np.asarray(forest[k]) for k in NODE_KEYS}
    depth = forest['depth']; n = len(arrays['value'])
    if (roots.ndim != 1 or not np.issubdtype(roots.dtype, np.integer)
            or any(v.shape != (n,) for v in arrays.values())
            or any(not np.issubdtype(arrays[k].dtype, np.integer) for k in ('left', 'right', 'feature'))
            or not np.isfinite(arrays['threshold']).all() or not np.isfinite(arrays['value']).all()
            or not isinstance(depth, (int, np.integer)) or not 0 <= depth <= 64
            or bool(n) != bool(len(roots))
            or (len(roots) and (roots[0] != 0 or np.any(np.diff(roots) <= 0) or roots[-1] >= n))):
        raise ValueError('Expected finite numeric trees with ordered roots and bounded depth')
    if not n:
        if depth: raise ValueError('An empty forest has depth zero')
        return
    left, right, feature = (arrays[k] for k in ('left', 'right', 'feature'))
    for first, stop in zip(roots, np.r_[roots[1:], n]):
        rows = np.arange(first, stop)
        leaf = (left[rows] == rows) & (right[rows] == rows)
        internal = rows[~leaf]
        if (np.any(feature[rows] < 0) or np.any(feature[rows] >= FEATURE_COUNT)
                or np.any(left[internal] <= internal) or np.any(right[internal] <= internal)
                or np.any(left[internal] >= stop) or np.any(right[internal] >= stop)
                or np.any(left[internal] == right[internal])
                or np.any(arrays['value'][internal] != 0)):
            raise ValueError('Each split must point forward to distinct children in its own tree')
        incoming = np.bincount(np.r_[left[internal], right[internal]] - first, minlength=stop-first)
        if incoming[0] != 0 or np.any(incoming[1:] != 1):
            raise ValueError('Every non-root node must have exactly one parent')
        levels = np.zeros(stop-first, np.int64)
        for node in internal:
            levels[left[node]-first] = levels[right[node]-first] = levels[node-first] + 1
        if levels.max() > depth:
            raise ValueError('Stored traversal depth does not reach every leaf')


def predict_correction(features, forest):
    """Match float32 tree routing and add exported leaf values in tree order."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != FEATURE_COUNT or not np.isfinite(x).all():
        raise ValueError('Expected finite encoded tree inputs')
    validate_forest(forest)
    result = np.zeros(len(x), np.float64)
    if not len(x): return result
    rows = np.arange(len(x))
    for root in forest['roots']:
        nodes = np.full(len(x), root, np.int64)
        for _ in range(forest['depth']):
            go_left = x[rows, forest['feature'][nodes]] <= forest['threshold'][nodes]
            nodes = np.where(go_left, forest['left'][nodes], forest['right'][nodes])
        result += forest['value'][nodes]
    return result


def append_tree(forest, tree):
    """Copy a validated single tree into a forest; inputs stay unchanged."""
    validate_forest(forest); validate_forest(tree)
    if len(tree['roots']) != 1:
        raise ValueError('Expected exactly one tree')
    offset = len(forest['value'])
    out = {k: np.concatenate((forest[k], tree[k] + offset if k in ('left', 'right') else tree[k])) for k in NODE_KEYS}
    out.update(roots=np.r_[forest['roots'], offset].astype(np.int64), depth=max(forest['depth'], tree['depth']))
    validate_forest(out)
    return out
