"""Check the endpoint kernel, sparse dependencies and unchanged integration measure."""
from dataclasses import replace

import numpy as np
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits

from badminton.bvp_rally import EndpointProblem
from badminton.depth2_cases import ROOT, create_case
from badminton.depth2_rally import _foot_model
from badminton.depth3_rally import _ClockLikelihood
from badminton.flight import DEFAULT_DRAG
from badminton.posterior import flight_states
from badminton.rally import _RallyProblem
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import source_digest


def one(seed):
    c = create_case(seed, "manual_clean")
    obs = replace(c.observations, covariance_px2=c.observations.covariance_px2+1.5**2*np.eye(2))
    obs, feet = _foot_model(c.camera, obs)
    p = _RallyProblem(c.camera, obs, c.fit_mask, True, "fixed", DEFAULT_DRAG, False, False, None,
                      contact_evidence=feet)
    likelihood = _ClockLikelihood(p)
    ep = EndpointProblem(p, likelihood, p.x0)
    q = ep.x0.copy()
    native, errors = ep.to_launch(q)
    np.testing.assert_allclose(native, p.x0, atol=1e-8, rtol=1e-8)
    r, pattern = ep.residual(q, True, True)
    dense = []
    for j in range(p.d):
        dq = np.zeros(p.d)
        dq[j] = ep.scale[j]*2e-5
        dense.append((ep.residual(q+dq, True)-ep.residual(q-dq, True))/(2*dq[j]))
    dense = np.array(dense).T
    outside = float(np.max(abs(dense[~pattern.toarray()])))
    assert outside < 1e-5, outside
    # Admissible clocks at both ends of their boxes must retain the same sparse
    # dependency coverage even if a pixel changes its owning shot.
    clock_checks = []
    for fraction in (.02, .98):
        shifted = q.copy()
        shifted[p.tv:] = p.low[p.tv:]+fraction*(p.high[p.tv:]-p.low[p.tv:])
        derivatives = []
        for j in range(p.d):
            dq = np.zeros(p.d)
            dq[j] = ep.scale[j]*2e-5
            derivatives.append((ep.residual(shifted+dq, True)-ep.residual(shifted-dq, True))/(2*dq[j]))
        derivative = np.array(derivatives).T
        escaped = float(np.max(abs(derivative[~pattern.toarray()])))
        assert escaped < 1e-5, escaped
        clock_checks.append(dict(fraction=fraction, maximum_derivative_outside_sparse_pattern=escaped))
    ep.flight(q)
    nodes, clocks, velocity, world, _ = ep.flight(q)
    max_independent = 0.
    for j, dt in enumerate(np.diff(clocks)):
        def rhs(t, state):
            v = state[3:]
            return np.r_[v, -DEFAULT_DRAG*np.linalg.norm(v)*v+np.array([0., 0., -9.81])]
        sol = solve_ivp(rhs, (0., dt), np.r_[nodes[j], velocity[j]], method="DOP853", rtol=1e-12,
                        atol=1e-13, dense_output=True, max_step=.015)
        owner = np.searchsorted(clocks[:-1], p.t, side="right")-1
        use = owner == j
        if use.any():
            max_independent = max(max_independent, float(np.max(abs(world[use]-sol.sol(p.t[use]-clocks[j])[:3].T))))
    original_jac = likelihood.evaluate(native, True, True)
    transform = np.empty((p.d, p.d))
    for j in range(p.d):
        dq = np.zeros(p.d)
        dq[j] = ep.scale[j]*2e-5
        plus, _ = ep.to_launch(q+dq)
        minus, _ = ep.to_launch(q-dq)
        transform[:, j] = (plus-minus)/(2*dq[j])
    endpoint_jac = original_jac@transform
    original_scaled = original_jac*p.scale
    endpoint_scaled = endpoint_jac*ep.scale
    original_s = np.linalg.svd(original_scaled, compute_uv=False)
    endpoint_s = np.linalg.svd(endpoint_scaled, compute_uv=False)
    scaled_transform = transform*ep.scale[None, :]/p.scale[:, None]
    determinant = float(np.linalg.slogdet(scaled_transform)[1])
    mass_difference = float(np.log(original_s).sum()-np.log(endpoint_s).sum())
    assert abs(mass_difference+determinant) < 1e-7
    covariance_x = np.linalg.inv(original_scaled.T@original_scaled)
    covariance_q = np.linalg.inv(endpoint_scaled.T@endpoint_scaled)
    transported = scaled_transform@covariance_q@scaled_transform.T
    covariance_error = float(np.linalg.norm(transported-covariance_x)/np.linalg.norm(covariance_x))
    assert covariance_error < 1e-6
    return dict(seed=seed, native_roundtrip_max_parameter_error=float(np.max(abs(native-p.x0))),
        native_endpoint_error_m=errors, maximum_batch_interpolated_vs_independent_coordinate_error_m=max_independent,
        maximum_derivative_outside_sparse_pattern=outside, clock_edge_checks=clock_checks,
        original_scaled_condition_number=float(original_s[0]/original_s[-1]),
        endpoint_scaled_condition_number=float(endpoint_s[0]/endpoint_s[-1]),
        log_abs_scaled_coordinate_determinant=determinant,
        spurious_log_mass_change_if_endpoint_volume_is_used=mass_difference,
        covariance_transport_relative_error=covariance_error)


def main():
    with threadpool_limits(limits=1):
        rows = [one(s) for s in (87001, 87012, 87018)]
    files = ["scripts/depth9_bvp_verify.py", "badminton/bvp_flight.py", "badminton/bvp_rally.py"]
    write_json(ROOT/"results/depth9/bvp/verification.json", dict(rows=rows,
        source_hashes={p:source_digest(ROOT/p) for p in files},
        statement="All uncertainty masses are evaluated after returning to the frozen launch-state coordinates. Better endpoint condition numbers are numerical properties, not added observational information."))


if __name__ == "__main__":
    main()
