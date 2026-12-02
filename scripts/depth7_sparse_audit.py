"""Derivative, clock-sign and independent integration checks for sparse views."""
from dataclasses import replace

import numpy as np
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits

from badminton.camera import look_at_camera
from badminton.depth2_cases import ROOT, create_case
from badminton.depth7_sparse_view import SparseView, SparseLikelihood, fit_sparse, states_and_jacobian
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest


def main():
    cfg = read(ROOT/"configs/depth7/sparse-view.json")
    camera = cfg["second_camera"]
    cam = look_at_camera(camera["center_m"], camera["target_m"], camera["focal_px"], camera["image_size"])
    case = create_case(87001, "manual_clean")
    captured = {}
    def capture(problem, likelihood, mean, weights):
        captured.update(problem=problem, mean=mean)
    with threadpool_limits(limits=1):
        fit = fit_sparse(case.camera, case.observations, case.fit_mask,
                         SparseView(cam, np.zeros(0), np.zeros((0, 2))), design=capture)
        p, x = captured["problem"], captured["mean"]
        times = np.array([.24, 1.36, 2.24])
        state, jac = states_and_jacobian(p, x, times, True)
        tau, vel, drag = p.unpack(x)
        independently = np.zeros((len(times), 3))
        position = x[:3]
        for j in range(3):
            end = tau[j+1] if j < 2 else times[-1]
            def rhs(t, s):
                v = s[3:]
                return np.r_[v, -drag[j]*np.linalg.norm(v)*v + [0., 0., -9.81]]
            sol = solve_ivp(rhs, (tau[j], end), np.r_[position, vel[j]], method="DOP853",
                            rtol=1e-12, atol=1e-13, dense_output=True, max_step=.012)
            use = (times >= tau[j]) & (times < end if j < 2 else times <= end)
            independently[use] = sol.sol(times[use])[:3].T
            position = sol.y[:3, -1]
        integration = float(np.max(abs(state[:, :3]-independently)))
        api = float(np.max(abs(state[:, :3]-fit.predict(times)[0])))
        assert integration < 1e-7 and api < 1e-9
        gradients = []
        for sd in (0., .005, .02):
            offset = .003 if sd else 0.
            at, _ = states_and_jacobian(p, x, times+offset)
            packet = SparseView(cam, times, cam.project(at[:, :3]), 1., sd)
            likelihood = SparseLikelihood(p, packet)
            parameters = np.r_[x, offset] if sd else x
            extra = likelihood.extra(parameters, False)
            assert np.linalg.norm(extra[:6]) < 1e-10
            scales = likelihood.extended.scale
            analytic = likelihood.evaluate(parameters, True, True)*scales
            numeric = []
            for d in np.diag(scales*1e-5):
                numeric.append((likelihood.evaluate(parameters+d, False, True)-
                                likelihood.evaluate(parameters-d, False, True))/(2e-5))
            numeric = np.array(numeric).T
            relative = float(np.linalg.norm(analytic-numeric)/np.linalg.norm(numeric))
            max_absolute = float(np.max(abs(analytic-numeric)))
            assert relative < 5e-4
            gradients.append(dict(clock_sd_s=sd, full_residual_relative_jacobian_error=relative,
                                  maximum_whitened_scaled_entry_error=max_absolute,
                                  image_residual_at_correct_offset=float(np.linalg.norm(extra[:6]))))
        # The common clock creates off-diagonal covariance between frames.
        packet = SparseView(cam, times, cam.project(state[:, :3]), 1., .02)
        likelihood = SparseLikelihood(p, packet)
        h = likelihood.extra(np.r_[x, 0.], True)[:6]
        shared_cov = np.eye(6) + .02**2*np.outer(h[:, -1], h[:, -1])
        wrong_independent = np.eye(6)
        for j in range(3):
            v = h[2*j:2*j+2, -1]
            wrong_independent[2*j:2*j+2, 2*j:2*j+2] += .02**2*np.outer(v, v)
        offdiag = float(np.linalg.norm(shared_cov-wrong_independent))
        assert offdiag > 1.
    write_json(ROOT/"results/depth7/sparse-view/audit.json", dict(
        independently_integrated_position_error_m=integration, prediction_api_error_m=api,
        derivatives=gradients, common_vs_independent_clock_covariance_difference_px2=offdiag,
        source_hashes={s:source_digest(ROOT/s) for s in ["badminton/depth7_sparse_view.py", "scripts/depth7_sparse_audit.py"]}))


if __name__ == "__main__":
    main()
