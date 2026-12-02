"""Local exchange for the worst-time sparse-view design, using no ground truth."""
import numpy as np

from .depth7_sparse_view import choose_times, projection_jacobian, states_and_jacobian
from .depth8_view_design import compare_designs


def exchange_design(problem, likelihood, mean, weights, times, camera, config):
    clock_sd = config["clock_sd_s"]
    count = config["packet_size"]
    starts = compare_designs(problem, likelihood, mean, weights, times, camera, clock_sd, count)
    reference = choose_times(problem, likelihood, mean, weights, times, camera, clock_sd, count)
    state, jac = states_and_jacobian(problem, mean[:problem.d], times, True)
    matrices = [likelihood.base.evaluate(mean[:problem.d], True, bool(i))*problem.scale for i in (0, 1)]
    information = sum(w*j.T@j for w, j in zip(weights, matrices))
    dimension = problem.d + int(clock_sd > 0)
    covariance = np.zeros((dimension, dimension))
    covariance[:problem.d, :problem.d] = np.linalg.inv(information)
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
            updated = covariance-covariance@h.T@np.linalg.solve(
                np.eye(len(h))+h@covariance@h.T, h@covariance)
            variance = np.einsum("tad,de,tae->t", target, updated, target)
            cache[key] = dict(mean_position_variance_m2=float(variance.mean()),
                              maximum_position_variance_m2=float(variance.max()),
                              maximum_variance_time_s=float(times[np.argmax(variance)]))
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
                        options.append((evaluate(trial)["maximum_position_variance_m2"], trial))
            value, choice = min(options)
            previous = evaluate(selected)["maximum_position_variance_m2"]
            if previous-value <= config["relative_improvement_tolerance"]*previous:
                converged = True
                break
            selected = choice
            history.append(dict(indices=list(selected), **evaluate(selected)))
        paths.append(dict(start=label, indices=list(selected), history=history, converged=converged,
                          **evaluate(selected)))
    winner = min(paths, key=lambda x:x["maximum_position_variance_m2"])
    assert winner["maximum_position_variance_m2"] <= starts["mean"]["curve"][-1]["maximum_position_variance_m2"]+1e-10
    return dict(indices=winner["indices"], times_s=times[winner["indices"]].tolist(),
                criterion=evaluate(winner["indices"]), starts=paths,
                evaluated_unique_sets=len(cache), candidate_indices=reference["all_candidate_indices"],
                all_starts_converged=all(r["converged"] for r in paths))
