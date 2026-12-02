"""Sparse acquisition design targeting a bounded pixel response surrogate."""
import numpy as np

from .depth7_sparse_view import choose_times, projection_jacobian, states_and_jacobian
from .depth8_view_design import compare_designs
from .depth8_view_exchange import exchange_design


def block_norm_sum(response):
    """Sum operator norms of each 3x2 block, for every output exposure."""
    blocks = response.reshape(len(response), 3, -1, 2)
    aa = np.sum(blocks[:, :, :, 0]**2, axis=1)
    cc = np.sum(blocks[:, :, :, 1]**2, axis=1)
    bb = np.sum(blocks[:, :, :, 0]*blocks[:, :, :, 1], axis=1)
    return np.sqrt(np.maximum(0., .5*(aa+cc+np.hypot(aa-cc, 2*bb)))).sum(axis=1)


def bounded_design(problem, likelihood, mean, weights, times, camera, config):
    clock_sd = config["clock_sd_s"]
    count = config["packet_size"]
    greedy = compare_designs(problem, likelihood, mean, weights, times, camera, clock_sd, count)
    exchange_config = dict(config, starts=["mean", "worst"])
    exchange = exchange_design(problem, likelihood, mean, weights, times, camera, exchange_config)
    reference = choose_times(problem, likelihood, mean, weights, times, camera, clock_sd, count)
    starts = {**greedy, "exchange":exchange}
    x = mean[:problem.d]
    matrices = [likelihood.base.evaluate(x, True, bool(i))*problem.scale for i in (0, 1)]
    info = sum(w*j.T@j for w, j in zip(weights, matrices))
    dimension = problem.d+int(clock_sd > 0)
    covariance = np.zeros((dimension, dimension))
    covariance[:problem.d, :problem.d] = np.linalg.inv(info)
    # Derivative of the actual robust/correlated residuals with respect to raw
    # left-image coordinates. No optimization or reference truth is used here.
    original = problem.uv
    step = config["residual_pixel_difference_step"]
    rhs = np.zeros((dimension, original.size))
    try:
        for branch, (weight, jac) in enumerate(zip(weights, matrices)):
            for column in range(original.size):
                change = np.zeros_like(original)
                change.ravel()[column] = step
                problem.uv = original+change
                plus = likelihood.base.evaluate(x, False, bool(branch))
                problem.uv = original-change
                minus = likelihood.base.evaluate(x, False, bool(branch))
                rhs[:problem.d, column] -= weight*jac.T@((plus-minus)/(2*step))
    finally:
        problem.uv = original
    state, jac = states_and_jacobian(problem, x, times, True)
    target = np.zeros((len(times), 3, dimension))
    target[:, :, :problem.d] = jac*problem.scale
    dp = projection_jacobian(camera, state[:, :3])
    extra = np.zeros((len(times), 2, dimension))
    extra[:, :, :problem.d] = dp@(jac*problem.scale)
    if clock_sd:
        covariance[-1, -1] = 1.
        extra[:, :, -1] = np.einsum("nij,nj->ni", dp, state[:, 3:])*clock_sd
    cache = {}
    def evaluate(indices):
        key = tuple(sorted(indices))
        if key not in cache:
            h = extra[list(key)].reshape(-1, dimension)
            updated = covariance-covariance@h.T@np.linalg.solve(np.eye(len(h))+h@covariance@h.T, h@covariance)
            response = (target@updated)@np.column_stack((rhs, h.T))
            bound = block_norm_sum(response)
            cache[key] = dict(maximum_block_sum_gain_m_per_px=float(bound.max()),
                              maximum_bound_time_s=float(times[np.argmax(bound)]),
                              per_time_block_sum_gain_m_per_px=bound.tolist())
        return cache[key]
    paths = []
    for label in config["starts"]:
        selected = tuple(sorted(starts[label]["indices"]))
        history = [dict(indices=list(selected), **evaluate(selected))]
        converged = False
        for _ in range(config["maximum_exchanges_per_start"]):
            options = []
            for old in selected:
                for new in reference["all_candidate_indices"]:
                    if new not in selected:
                        trial = tuple(sorted((set(selected)-{old}) | {new}))
                        options.append((evaluate(trial)["maximum_block_sum_gain_m_per_px"], trial))
            value, choice = min(options)
            previous = evaluate(selected)["maximum_block_sum_gain_m_per_px"]
            if previous-value <= config["relative_improvement_tolerance"]*previous:
                converged = True
                break
            selected = choice
            history.append(dict(indices=list(selected), **evaluate(selected)))
        paths.append(dict(start=label, indices=list(selected), history=history, converged=converged,
                          **evaluate(selected)))
    winner = min(paths, key=lambda x:x["maximum_block_sum_gain_m_per_px"])
    return dict(indices=winner["indices"], times_s=times[winner["indices"]].tolist(),
                criterion=evaluate(winner["indices"]), starts=paths, candidate_indices=reference["all_candidate_indices"],
                all_starts_converged=all(p["converged"] for p in paths), evaluated_unique_sets=len(cache),
                surrogate="Frozen branch weights and robust GN response; not the full estimator Jacobian")
