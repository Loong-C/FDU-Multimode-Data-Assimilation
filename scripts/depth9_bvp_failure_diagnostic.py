"""Read-only instrumentation of the frozen BVP failure under one legal pixel change.

Hooks live only in this isolated process; no frozen source or audit is rewritten.
"""
from dataclasses import replace
import time

import numpy as np
from threadpoolctl import threadpool_limits

from badminton import bvp_rally
from badminton.depth2_cases import ROOT, create_case
from badminton.flight import DEFAULT_DRAG
from badminton.posterior import flight_states
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator, source_digest
from scripts.depth9_bvp_study import evaluate_fit


OUT = ROOT/"results/depth9/bvp/failure-diagnostic.json"


def refinement_trace(trace):
    """Replay the native Newton iterations at the saved failed endpoint."""
    nodes = np.array(trace["endpoint_nodes"])
    clocks = np.array(trace["endpoint_clocks"])
    velocities = np.array(trace["batch_initial_velocities"])
    result = []
    for j, dt in enumerate(np.diff(clocks)):
        target = nodes[j+1]-nodes[j]
        velocity = velocities[j].copy()
        iterations = []
        for step in range(9):
            end = flight_states(np.r_[np.zeros(3), velocity], [dt], DEFAULT_DRAG)[0, :3]
            error = end-target
            iterations.append(dict(step=step, velocity_m_s=velocity.tolist(),
                endpoint_error_m=error.tolist(), error_norm_m=float(np.linalg.norm(error))))
            if np.max(abs(error)) < 2e-12:
                break
            jac = np.empty((3, 3))
            for axis in range(3):
                h = 2e-5*max(1., abs(velocity[axis]))
                moved = velocity.copy()
                moved[axis] += h
                jac[:, axis] = (flight_states(np.r_[np.zeros(3), moved], [dt], DEFAULT_DRAG)[0, :3]-end)/h
            velocity -= np.linalg.solve(jac, error)
        result.append(dict(segment=j, iterations=iterations))
    return result


def instrumented(case):
    traces = []
    original_class = bvp_rally.EndpointProblem
    original_optimize = bvp_rally.least_squares

    class RecordedEndpoint(original_class):
        def __init__(self, problem, likelihood, start, steps=64):
            super().__init__(problem, likelihood, start, steps)
            self.record = dict(branch=len(traces), original_initial_state=start.tolist(),
                endpoint_initial_state=self.x0.tolist(), original_lower=problem.low.tolist(),
                original_upper=problem.high.tolist())
            traces.append(self.record)

        def to_launch(self, q, refine=True):
            x, errors = super().to_launch(q, refine)
            nodes, clocks, velocity, world, mismatch = self.last
            self.record.update(endpoint_final_state=q.tolist(), endpoint_nodes=nodes.tolist(),
                endpoint_clocks=clocks.tolist(), batch_initial_velocities=velocity.tolist(),
                batch_endpoint_mismatch_m=mismatch.tolist(), native_state=x.tolist(),
                native_endpoint_error_m=errors,
                lower_violation=np.maximum(self.p.low-x, 0.).tolist(),
                upper_violation=np.maximum(x-self.p.high, 0.).tolist())
            return x, errors

    def optimize(*args, **kwargs):
        result = original_optimize(*args, **kwargs)
        trace = traces[-1]
        key = "endpoint_optimizer" if kwargs.get("jac") == "3-point" else "native_optimizer"
        trace[key] = dict(success=bool(result.success), status=int(result.status),
            message=result.message, nfev=result.nfev, cost=float(result.cost),
            optimality=float(result.optimality), active_mask=result.active_mask.tolist())
        return result

    bvp_rally.EndpointProblem, bvp_rally.least_squares = RecordedEndpoint, optimize
    audit = {}
    try:
        fit = bvp_rally.fit_bvp_rally(case.camera, case.observations, case.fit_mask, audit=audit)
        return dict(status="ok", audit=audit, traces=traces, **evaluate_fit(fit, case))
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
        return dict(status="failed", error=str(error), audit=audit, traces=traces)
    finally:
        bvp_rally.EndpointProblem, bvp_rally.least_squares = original_class, original_optimize


def main():
    files = ["scripts/depth9_bvp_failure_diagnostic.py", "badminton/bvp_rally.py",
             "badminton/bvp_flight.py", "badminton/depth2_rally.py", "badminton/rally.py"]
    before = {path:source_digest(ROOT/path) for path in files}
    original = create_case(87018, "manual_clean")
    index = int(np.flatnonzero(original.fit_mask)[91//2])
    rows = []
    with threadpool_limits(limits=1):
        for step in (.1, .05):
            for sign in (1, -1):
                uv = original.observations.uv.copy()
                uv[index, 91 % 2] += sign*step
                case = replace(original, observations=replace(original.observations, uv=uv))
                for method in ("bvp", "feet_posture_white"):
                    started = time.perf_counter()
                    if method == "bvp":
                        result = instrumented(case)
                    else:
                        try:
                            result = dict(status="ok", **evaluate_fit(fit_estimator(method, case), case))
                        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
                            result = dict(status="failed", error=str(error))
                    result.update(method=method, pixel_change=sign*step, elapsed_s=time.perf_counter()-started)
                    if method == "bvp" and result["status"] == "failed":
                        result["native_newton_replay"] = refinement_trace(result["traces"][-1])
                    rows.append(result)
                    print(method, sign*step, result["status"], result.get("error", ""), flush=True)
                    write_json(OUT, dict(seed=87018, column=91, training_frame=index,
                        coordinate="v", time_s=float(original.observations.times_s[index]), rows=rows,
                        source_hashes=before, scope="Isolated legal-input reproduction; frozen numerical files and original audit preserved."))
    assert before == {path:source_digest(ROOT/path) for path in files}


if __name__ == "__main__":
    main()
