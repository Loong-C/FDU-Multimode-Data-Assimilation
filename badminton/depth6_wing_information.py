"""Observation-only, truth-local information about the two contacts bordering a short flight."""

import numpy as np

from .depth2_cases import reference_motion
from .depth_information import scaled_jacobian, spectrum, whiten_pixels


_SCALES = np.array([1., 1., 1., 10., 10., 10.])  # metres and metres/second


def wing_information(case, durations):
    """Compute a conditional Fisher diagnostic for the first and last trajectory independently.

    Each flight has six free launch coordinates and known drag, camera and timing.
    Only the wing's actual training centers enter the information matrix. Observations
    are whitened by their own 2-D covariance. The transverse SD is the root sum of the
    two perpendicular variances, i.e. the RMS length of perpendicular position error.
    Separate clock terms propagate an independent uniform contact time along the world
    trajectory. A joint estimator can correlate contact time and state differently.
    """
    durations = np.asarray(durations, dtype=float)
    if durations.shape != (3,) or not np.isfinite(durations).all() or np.any(durations <= 0):
        raise ValueError("Expected three positive flight durations in seconds")
    observations = case.observations
    covariance = np.broadcast_to(observations.covariance_px2, (len(case.score_time), 2, 2))
    camera = case.true_camera
    results = []
    for wing, anchor, contact in ((0, "end", 1), (2, "start", 2)):
        duration = durations[wing]
        anchor_time = duration if anchor == "end" else 0.
        belongs = case.owner == wing
        pixels = observations.uv
        visible = belongs & np.isfinite(pixels).all(axis=1) & np.all(
            (pixels >= 0) & (pixels < camera.image_size), axis=1)
        used = belongs & case.fit_mask & np.isfinite(pixels).all(axis=1)
        times = case.score_time[used] - case.true_contact_times[wing]
        in_frame_times = case.score_time[visible] - case.true_contact_times[wing]
        launch = case.true_launches[wing]
        drag = case.true_drag[wing]
        def pixel_and_anchor(state):
            path = reference_motion(state, duration, drag)
            training_uv = camera.project(path(times)[:3].T) if len(times) else np.empty((0, 2))
            return np.r_[training_uv.ravel(), path(anchor_time)[:3]]

        jac = scaled_jacobian(pixel_and_anchor, launch, _SCALES)
        anchor_jac = jac[-3:]
        if len(times):
            whitened = whiten_pixels(jac[:-3].reshape(-1, 2, 6), covariance[used])
            values, vt, rank, _ = spectrum(whitened, relative_tolerance=1e-8)
        else:
            values, vt, rank = np.zeros(6), np.eye(6), 0

        physical = reference_motion(launch, duration, drag)(anchor_time)
        ray = physical[:3] - camera.center
        ray /= np.linalg.norm(ray)
        transverse = np.eye(3) - np.outer(ray, ray)
        # The SVD and both functionals use derivatives with respect to the same
        # normalized coordinates. An unmeasured null component stays unbounded.
        def rms_sd(functional):
            if rank < 6 and np.linalg.norm(functional @ vt[rank:].T) > 1e-8 * np.linalg.norm(functional):
                return None
            return float(np.linalg.norm((functional @ vt[:rank].T) / values[:rank]))

        los = rms_sd(ray @ anchor_jac)
        perp = rms_sd(transverse @ anchor_jac)
        weak = vt[-1].copy()
        if ray @ anchor_jac @ weak < 0:
            weak *= -1
        window = observations.contacts[contact]
        clock_sd = (window.latest_s - window.earliest_s) / np.sqrt(12.)
        clock_los = float(abs(ray @ physical[3:]) * clock_sd)
        clock_perp = float(np.linalg.norm(transverse @ physical[3:]) * clock_sd)
        results.append(dict(
            wing_index=wing, anchor=anchor, contact_index=contact, duration_s=float(duration),
            training_count=len(times), training_span_s=float(np.ptp(times)) if len(times) else 0.,
            max_training_gap_s=float(np.diff(np.r_[0., times, duration]).max()),
            anchor_training_gap_s=float(np.min(np.abs(times - anchor_time))) if len(times) else None,
            observed_in_frame_count=int(visible.sum()), native_count=int(belongs.sum()),
            observed_in_frame_span_s=float(np.ptp(in_frame_times)) if len(in_frame_times) else 0.,
            parameter_scales_m_and_m_s=_SCALES.tolist(), rank=rank, rank_relative_tolerance=1e-8,
            singular_values=values.tolist(), condition_number=float(values[0] / values[-1]) if rank == 6 else None,
            weakest_standardized_direction=weak.tolist(),
            weakest_launch_delta_m_and_m_s=(weak * _SCALES).tolist(),
            los_sd_m=los, transverse_rms_sd_m=perp, clock_sd_s=float(clock_sd),
            contact_velocity_m_s=physical[3:].tolist(), clock_los_sd_m=clock_los,
            clock_transverse_rms_sd_m=clock_perp,
            los_sd_with_clock_m=float(np.hypot(los, clock_los)) if los is not None else None,
            transverse_rms_sd_with_clock_m=float(np.hypot(perp, clock_perp)) if perp is not None else None))
    return results
