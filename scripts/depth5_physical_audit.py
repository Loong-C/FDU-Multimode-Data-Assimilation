"""Explain the preregistered 87001 selected-direction negative 3 px refit, with independent flight integration."""

from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from badminton.court import net_height
from badminton.depth2_cases import ROOT, create_case, reference_motion
from badminton.depth2_rally import _foot_model
from badminton.depth3_rally import _ClockLikelihood
from badminton.flight import DEFAULT_DRAG
from badminton.rally import _RallyProblem, fit_rally
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator


MODELS = ("baseline", "feet_posture_white")
SOURCE = ROOT / "results/depth4/pixel-audit"
OUT = ROOT / "results/depth5/physical-audit"


def rms(v):
    return float(np.linalg.norm(v) / np.sqrt(len(v)))


def inspect_fit(case, fit, *, score_truth=True):
    cam = case.camera
    times = case.score_time
    own = np.searchsorted(fit.contact_times_s, times, side="right") - 1
    xyz = fit.predict(times)[0]
    reference = np.empty_like(xyz)
    strokes = []
    for i, (start, launch, drag) in enumerate(zip(fit.contact_times_s, fit.launches, fit.k)):
        last = i == len(fit.k) - 1
        stop = times[-1] if last else fit.contact_times_s[i + 1]
        duration = stop - start
        flight = reference_motion(launch, duration, drag)
        end = flight(duration)
        take = own == i
        reference[take] = flight(times[take] - start)[:3].T
        train = take & fit.fit_mask
        residual = cam.project(xyz[train]) - case.observations.uv[train]
        cross = None
        if launch[0] * end[0] < 0:
            dt = brentq(lambda t: flight(t)[0], 0, duration)
            through = flight(dt)[:3]
            top = net_height(through[1])
            cross = dict(
                t_s=float(start + dt),
                point_m=through.tolist(),
                between_posts=bool(np.isfinite(top)),
                clearance_m=float(through[2] - top) if np.isfinite(top) else None,
            )
        foot = case.observations.feet_xy_m[i]
        strokes.append(
            dict(
                number=i + 1,
                start_s=float(start),
                stop_audited_s=float(stop),
                initial_m=launch[:3].tolist(),
                velocity_m_s=launch[3:].tolist(),
                initial_speed_m_s=float(np.linalg.norm(launch[3:])),
                range_from_camera_m=float(np.linalg.norm(launch[:3] - cam.center)),
                k_per_m=float(drag),
                training_count=int(train.sum()),
                training_radial_residual_rmse_px=rms(residual),
                foot_xy_m=foot.tolist(),
                contact_minus_foot_xy_m=(launch[:2] - foot).tolist(),
                foot_horizontal_distance_m=float(np.linalg.norm(launch[:2] - foot)),
                # v_z'=-g at v_z=0, so an interior extremum cannot be a minimum.
                minimum_height_m=float(min(launch[2], end[2])),
                seam_to_next_m=None if last else float(np.linalg.norm(end[:3] - fit.launches[i + 1, :3])),
                x_at_end_m=float(end[0]),
                net_plane_crossing=cross,
                known_normal_return=not last,
                fitted_status=fit.segment_status[i],
            )
        )
    train = fit.fit_mask
    residual = cam.project(xyz[train]) - case.observations.uv[train]
    radial = np.linalg.norm(residual, axis=1)
    return dict(
        strokes=strokes,
        n_score=len(times),
        n_train=int(train.sum()),
        cost=float(fit.cost),
        fit_message=fit.optimizer_message,
        nfev=int(fit.nfev),
        training_radial_residual_rmse_px=rms(residual),
        training_p90_radial_residual_px=float(np.quantile(radial, 0.9)),
        maximum_difference_native_vs_dop853_m=float(np.max(np.linalg.norm(reference - xyz, axis=1))),
        truth_rmse_m=rms(xyz - case.true_states[:, :3]) if score_truth else None,
    )


def objective(case, fit, method):
    obs = case.observations
    evidence = None
    if method == "feet_posture_white":
        obs, evidence = _foot_model(
            case.camera, replace(obs, covariance_px2=obs.covariance_px2 + 1.5**2 * np.eye(2))
        )
    p = _RallyProblem(
        case.camera,
        obs,
        case.fit_mask,
        True,
        "fixed",
        DEFAULT_DRAG,
        False,
        method == "baseline",
        fit,
        contact_evidence=evidence,
    )
    if method == "baseline":
        r = p.evaluate(p.x0, False)[0]
        return float(0.5 * r @ r)
    likelihood = _ClockLikelihood(p)
    logps = []
    for correlated in (False, True) if likelihood.groups else (False,):
        r = likelihood.evaluate(p.x0, False, correlated)
        logps.append(-0.5 * r @ r - likelihood.log_normalizer(p.x0, correlated))
    return float(np.log(len(logps)) - logsumexp(logps))


def warm(case, fit, method):
    if method == "baseline":
        return fit_rally(
            case.camera,
            case.observations,
            case.fit_mask,
            estimate_times=True,
            fixed_k=DEFAULT_DRAG,
            use_terminal=False,
            warm_start=fit,
        )
    # Inject only the warm start into the existing delegate. The frozen outer
    # entry still constructs all observations, weights, bounds and branches.
    with patch("badminton.depth2_rally.fit_rally", partial(fit_rally, warm_start=fit)):
        return fit_estimator(method, case)


def continuous_path(states, clock, times):
    """Propagate the first contact and outgoing velocities with substituted hit times."""
    result = np.empty((len(times), 3))
    pos = states.launches[0, :3]
    for j, start in enumerate(clock):
        stop = clock[j + 1] if j + 1 < len(clock) else times[-1]
        flight = reference_motion(np.r_[pos, states.launches[j, 3:]], stop - start, states.k[j])
        select = np.searchsorted(clock, times, side="right") - 1 == j
        result[select] = flight(times[select] - start)[:3].T
        pos = flight(stop - start)[:3]
    return result


def changes(case, old, new):
    xyz = old.predict(case.score_time)[0]
    fresh = new.predict(case.score_time)[0]
    delta = fresh - xyz
    ray = case.true_states[:, :3] - case.true_camera.center
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    radial = np.sum(delta * ray, axis=1)
    owner = np.searchsorted(old.contact_times_s, case.score_time, side="right") - 1
    shifted_owner = np.searchsorted(new.contact_times_s, case.score_time, side="right") - 1
    speed_change = new.launches[:, 3:] - old.launches[:, 3:]
    ranges = np.linalg.norm(new.launches[:, :3] - case.camera.center, axis=1) - np.linalg.norm(
        old.launches[:, :3] - case.camera.center, axis=1
    )
    # Average the two orders of changing clock and launch parameters. Both
    # mixed paths propagate contact positions from the previous flight.
    old_at_new = continuous_path(old, new.contact_times_s, case.score_time)
    new_at_old = continuous_path(new, old.contact_times_s, case.score_time)
    clock_component = 0.5 * ((old_at_new - xyz) + (fresh - new_at_old))
    launch_component = delta - clock_component
    return dict(
        xyz_rms_m=rms(delta),
        radial_rms_m=rms(radial),
        transverse_rms_m=rms(delta - radial[:, None] * ray),
        height_rms_m=rms(delta[:, 2]),
        height_signed_min_max_m=[float(delta[:, 2].min()), float(delta[:, 2].max())],
        max_point_m=float(np.max(np.linalg.norm(delta, axis=1))),
        score_owner_switches=int(np.sum(owner != shifted_owner)),
        contact_time_change_ms=(1000 * (new.contact_times_s - old.contact_times_s)).tolist(),
        contact_xyz_change_m=(new.launches[:, :3] - old.launches[:, :3]).tolist(),
        contact_range_change_m=ranges.tolist(),
        launch_velocity_change_m_s=speed_change.tolist(),
        launch_velocity_vector_change_norm_m_s=np.linalg.norm(speed_change, axis=1).tolist(),
        launch_speed_change_m_s=(
            np.linalg.norm(new.launches[:, 3:], axis=1) - np.linalg.norm(old.launches[:, 3:], axis=1)
        ).tolist(),
        clock_component_rms_m=rms(clock_component),
        launch_component_rms_m=rms(launch_component),
        clock_component_fraction_in_net_shift=float(np.sum(clock_component * delta) / np.sum(delta**2)),
        fixed_score_times_per_true_stroke_rms_m=[rms(delta[case.owner == i]) for i in range(3)],
    )


def main():
    case = create_case(87001, "manual_clean")
    rows = json.loads((SOURCE / "directions.json").read_text(encoding="utf8"))
    source = next(r for r in rows if r["seed"] == 87001 and r["method"] == "feet_posture_white")
    delta = -3 * np.asarray(source["direction"])
    assert np.max(np.linalg.norm(delta, axis=1)) <= 3 + 1e-10 and np.all(delta[~case.fit_mask] == 0.0)
    shifted = replace(case, observations=replace(case.observations, uv=case.observations.uv + delta))
    archived = json.loads((SOURCE / "runs.json").read_text(encoding="utf8"))
    records = {}
    for method in MODELS:
        base = fit_estimator(method, case)
        new = fit_estimator(method, shifted)
        from_old = warm(shifted, base, method)
        old_path = base.predict(case.score_time)[0]
        new_path = new.predict(case.score_time)[0]
        from_old_path = from_old.predict(case.score_time)[0]
        stored = next(
            r
            for r in archived
            if r["seed"] == 87001
            and r["direction_source"] == "feet_posture_white"
            and r["sign"] == -1
            and r["amplitude_px"] == 3
            and r["method"] == method
        )
        archive_diff = float(np.max(np.abs(np.asarray(stored["prediction_m"]) - new_path)))
        assert archive_diff < 1e-6
        scores = [objective(shifted, fit, method) for fit in (base, new, from_old)]
        assert abs(scores[1] - new.cost) < 1e-5 and abs(scores[2] - from_old.cost) < 1e-5
        records[method] = dict(
            nominal=inspect_fit(case, base),
            changed=inspect_fit(shifted, new),
            changes=changes(case, base, new),
            shifted_input_objective=dict(
                held_nominal=scores[0], cold=scores[1], started_from_nominal=scores[2]
            ),
            archive_max_coordinate_difference_m=archive_diff,
            warm_reconstruction=dict(
                cost=float(from_old.cost),
                fit_message=from_old.optimizer_message,
                nfev=int(from_old.nfev),
                difference_from_cold_rms_m=rms(from_old_path - new_path),
                difference_from_nominal_rms_m=rms(from_old_path - old_path),
                max_point_difference_from_cold_m=float(
                    np.max(np.linalg.norm(from_old_path - new_path, axis=1))
                ),
            ),
            nominal_positions_on_changed_input_training_rmse_px=rms(
                case.camera.project(old_path[case.fit_mask]) - shifted.observations.uv[case.fit_mask]
            ),
        )
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(
        OUT / "results.json",
        dict(
            seed=87001,
            scenario="manual_clean",
            direction_source="feet_posture_white",
            sign=-1,
            amplitude_px=3,
            n_train=int(case.fit_mask.sum()),
            n_score=len(case.score_time),
            train_delta_norm_min_max_px=[
                float(f(np.linalg.norm(delta[case.fit_mask], axis=1))) for f in (np.min, np.max)
            ],
            shift_sha256_float64le=sha256(delta.astype("<f8").tobytes()).hexdigest(),
            windows_s=[[w.earliest_s, w.time_s, w.latest_s] for w in case.observations.contacts],
            models=records,
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
