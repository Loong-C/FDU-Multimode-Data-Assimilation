"""Independent stacked least-squares checks of the acquisition-design surrogates."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import look_at_camera
from badminton.depth2_cases import ROOT, create_case
from badminton.depth7_sparse_view import SparseView, fit_sparse, projection_jacobian, states_and_jacobian
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest


def work(job):
    seed, scenario = job
    case = create_case(seed, scenario)
    spec = read(ROOT/"configs/depth7/sparse-view.json")["second_camera"]
    cam = look_at_camera(spec["center_m"], spec["target_m"], spec["focal_px"], spec["image_size"])
    captured = {}
    def capture(p, likelihood, mean, weights):
        captured.update(p=p, likelihood=likelihood, mean=mean, weights=weights)
    with threadpool_limits(limits=1):
        fit_sparse(case.camera, case.observations, case.fit_mask, SparseView(cam, np.zeros(0), np.zeros((0, 2))), design=capture)
        p, likelihood, mean, weights = [captured[k] for k in ("p", "likelihood", "mean", "weights")]
        x = mean[:p.d]
        state, derivatives = states_and_jacobian(p, x, case.score_time, True)
        target = np.concatenate((derivatives*p.scale, np.zeros((len(state), 3, 1))), axis=2)
        dp = projection_jacobian(cam, state[:, :3])
        all_h = np.concatenate((dp@(derivatives*p.scale),
            np.einsum("nij,nj->ni", dp, state[:, 3:])[:, :, None]*.005), axis=2)
        a, e = [], []
        original = p.uv
        try:
            for branch, weight in enumerate(weights):
                jac = likelihood.base.evaluate(x, True, bool(branch))*p.scale
                a.append(np.sqrt(weight)*np.column_stack((jac, np.zeros(len(jac)))))
                columns = []
                for j in range(original.size):
                    change = np.zeros_like(original)
                    change.ravel()[j] = .0005
                    p.uv = original+change
                    plus = likelihood.base.evaluate(x, False, bool(branch))
                    p.uv = original-change
                    minus = likelihood.base.evaluate(x, False, bool(branch))
                    columns.append((plus-minus)/.001)
                e.append(np.sqrt(weight)*np.column_stack((np.array(columns).T, np.zeros((len(jac), 6)))))
        finally:
            p.uv = original
        rows = []
        for directory in ("view-design", "view-exchange", "bounded-design"):
            for row in read(ROOT/f"results/depth8/{directory}/runs.json")["nominal"]:
                if row["seed"] != seed or row["scenario"] != scenario:
                    continue
                selection = row["selection"]
                ids = selection["indices"]
                h = all_h[ids].reshape(6, p.d+1)
                prior = np.eye(p.d+1)[-1:]
                stacked_a = np.vstack([*a, h, prior])
                stacked_e = np.vstack([*e, np.column_stack((np.zeros((6, original.size)), -np.eye(6))),
                                       np.zeros((1, original.size+6))])
                # SVD solves the stacked system without the Woodbury update or
                # the normal equations used by the frame-selection routines.
                u, singular, vt = np.linalg.svd(stacked_a, full_matrices=False)
                covariance = (vt.T/singular**2)@vt
                variance = np.einsum("tad,de,tae->t", target, covariance, target)
                response = target@(-np.linalg.lstsq(stacked_a, stacked_e, rcond=None)[0])
                blocks = response.reshape(len(state), 3, -1, 2).transpose(0, 2, 1, 3)
                bound = np.linalg.svd(blocks, compute_uv=False)[:, :, 0].sum(axis=1)
                if row["design"] == "bounded":
                    expected = selection["criterion"]["maximum_block_sum_gain_m_per_px"]
                    actual = float(bound.max())
                else:
                    expected = (selection["curve"][-1] if "curve" in selection else selection["criterion"])["maximum_position_variance_m2"]
                    actual = float(variance.max())
                relative = float(abs(actual-expected)/expected)
                assert relative < 2e-5
                if "starts" in selection:
                    key = "maximum_block_sum_gain_m_per_px" if row["design"] == "bounded" else "maximum_position_variance_m2"
                    for start in selection["starts"]:
                        history = [entry[key] for entry in start["history"]]
                        assert all(b < a for a, b in zip(history, history[1:])) and start["converged"]
                rows.append(dict(seed=seed, scenario=scenario, design=row["design"],
                    independent_selected_objective=actual, archived_objective=expected,
                    relative_difference=relative, scaled_residual_condition_number=float(singular[0]/singular[-1]),
                    independent_block_sum_gain_m_per_px=float(bound.max())))
    return rows


def main():
    cfg = read(ROOT/"configs/depth8/bounded-design.json")
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for group in pool.map(work, [(s, c) for s in cfg["seeds"] for c in cfg["scenarios"]]) for r in group]
    files = ["scripts/depth8_design_verify.py", "badminton/depth8_bounded_design.py", "badminton/depth8_view_design.py",
             "badminton/depth8_view_exchange.py", "results/depth8/view-design/runs.json",
             "results/depth8/view-exchange/runs.json", "results/depth8/bounded-design/runs.json"]
    write_json(ROOT/"results/depth8/design-verification.json", dict(rows=rows,
        source_hashes={s:source_digest(ROOT/s) for s in files},
        scope="Checks the declared local surrogates only, not nonlinear finite perturbation guarantees."))


if __name__ == "__main__":
    main()
