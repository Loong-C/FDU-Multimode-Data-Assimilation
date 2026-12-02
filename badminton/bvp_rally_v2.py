"""Versioned native-refinement recovery; the frozen estimator remains unchanged.

Only a failed native endpoint refinement is retried. Original successful paths,
the 1e-8 m publication guard, likelihood and posterior measure are unchanged.
Function-global copies provide dependency injection without process-global edits.
"""
from types import FunctionType

import numpy as np

from . import bvp_rally as frozen
from .flight import DEFAULT_DRAG
from .posterior import flight_states


def _retry_native(nodes, clocks, velocity, drag, initial_errors, iterations=8):
    result = np.array(velocity, copy=True)
    errors = list(initial_errors)
    details = []
    for j, dt in enumerate(np.diff(clocks)):
        if errors[j] <= 1e-8:
            continue
        target = nodes[j+1]-nodes[j]
        current = result[j].copy()
        best, best_error = current.copy(), errors[j]
        history = [dict(step=0, error_norm_m=best_error)]
        for step in range(1, iterations+1):
            end = flight_states(np.r_[np.zeros(3), current], [dt], drag)[0, :3]
            error = end-target
            jac = np.empty((3, 3))
            for axis in range(3):
                h = 2e-5*max(1., abs(current[axis]))
                moved = current.copy()
                moved[axis] += h
                jac[:, axis] = (flight_states(np.r_[np.zeros(3), moved], [dt], drag)[0, :3]-end)/h
            current -= np.linalg.solve(jac, error)
            error = flight_states(np.r_[np.zeros(3), current], [dt], drag)[0, :3]-target
            norm = float(np.linalg.norm(error))
            history.append(dict(step=step, error_norm_m=norm))
            if norm < best_error:
                best, best_error = current.copy(), norm
            if np.max(abs(error)) < 2e-12:
                break
        result[j], errors[j] = best, best_error
        details.append(dict(segment=j, initial_error_m=initial_errors[j],
            final_error_m=best_error, history=history))
    return result, errors, details


def _injected_estimator(recoveries, native_backend):
    class EndpointProblemV2(frozen.EndpointProblem):
        def to_launch(self, q, refine=True):
            x, errors = super().to_launch(q, refine)
            if refine and max(errors) > 1e-8:
                nodes, clocks, _, _, _ = self.flight(q)
                velocity, errors, detail = _retry_native(nodes, clocks,
                    x[3:self.tv].reshape(self.n, 3), self.p.fixed_k, errors)
                x[3:self.tv] = velocity.ravel()
                recoveries.extend(detail)
            return x, errors

    if native_backend:
        from . import bvp_flight_native
        # Each bound method owns a private globals map; concurrent callers do
        # not replace the frozen module's backend or affect each other's fits.
        old = frozen.EndpointProblem.flight
        EndpointProblemV2.flight = FunctionType(old.__code__,
            dict(old.__globals__, bvp_flight=bvp_flight_native), old.__name__,
            old.__defaults__, old.__closure__)
    old = frozen.fit_bvp_rally
    estimator = FunctionType(old.__code__, dict(old.__globals__, EndpointProblem=EndpointProblemV2),
        old.__name__, old.__defaults__, old.__closure__)
    estimator.__kwdefaults__ = old.__kwdefaults__.copy()
    return estimator


def fit_bvp_rally(camera, observations, fit_mask, *, fixed_k=DEFAULT_DRAG,
                  use_terminal=False, confirmed_crossings=(), contact_evidence=None,
                  max_nfev=180, steps=64, audit=None, mode="mixture", native_backend=False):
    audit = {} if audit is None else audit
    recoveries = []
    estimator = _injected_estimator(recoveries, native_backend)
    try:
        return estimator(camera, observations, fit_mask, fixed_k=fixed_k,
            use_terminal=use_terminal, confirmed_crossings=confirmed_crossings,
            contact_evidence=contact_evidence, max_nfev=max_nfev, steps=steps,
            audit=audit, mode=mode)
    finally:
        audit.update(estimator_version="bvp_native_refinement_recovery_v2",
            numerical_backend="native" if native_backend else "numpy",
            native_endpoint_recoveries=recoveries)
