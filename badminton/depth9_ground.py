"""Image-only terminal evidence, separating first impact from a later rest point."""
import cv2
import numpy as np

from .video_court import _ridge_image


def plane_point(camera, uv, height=0.):
    center, direction = camera.rays(np.asarray(uv))
    distance = (height-center[2])/direction[2]
    return center+distance*direction if distance > 0 else None


def incoming_gate(times, uv, mask, terminal, config, shape):
    upper = terminal["time_s"]-terminal["sigma_s"]-config["incoming_guard_s"]
    use = mask & np.isfinite(uv).all(axis=1) & (times <= upper) & (times >= upper-config["incoming_fit_s"])
    ids = np.flatnonzero(use)
    if len(ids) < 3:
        return None
    x = np.column_stack((np.ones(len(ids)), times[ids]-terminal["time_s"]))
    coeff = np.linalg.lstsq(x, uv[ids], rcond=None)[0]
    err = np.linalg.norm(x@coeff-uv[ids], axis=1)
    if err.max() > 8 and len(ids) > 4:
        keep = err <= max(4., np.median(err)*2.5)
        if keep.sum() >= 3:
            coeff = np.linalg.lstsq(x[keep], uv[ids][keep], rcond=None)[0]
            ids = ids[keep]
    predicted, velocity = coeff
    direction = velocity/max(np.linalg.norm(velocity), 1e-10)
    end = predicted+direction*config["postimpact_forward_margin_px"]
    start = uv[ids[0 if config.get("gate_start") == "first_incoming_sample" else -1]]
    h, w = shape
    yy, xx = np.indices((h, w))
    delta = np.stack((xx-start[0], yy-start[1]), axis=-1)
    span = end-start
    ratio = np.clip((delta@span)/max(span@span, 1e-10), 0., 1.)
    distance = np.linalg.norm(delta-ratio[:, :, None]*span, axis=2)
    region = distance <= config["gate_radius_px"]
    return dict(mask=region, input_frames=ids.tolist(), predicted_impact_uv=predicted.tolist(),
                incoming_velocity_px_s=velocity.tolist(), last_uv=start.tolist(), end_uv=end.tolist())


def foreground_candidates(frame, background, gate, config):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(float)
    reference = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY).astype(float)
    delta = gray-reference
    # Photometric drift is estimated only on the current spatial gate.
    correction = float(np.median(delta[gate])) if gate.any() else 0.
    delta -= correction
    _, _, ridge = _ridge_image(background)
    if config["static_ridge_dilate_px"]:
        n = 2*config["static_ridge_dilate_px"]+1
        ridge = cv2.dilate(ridge, np.ones((n, n), np.uint8))
    # Large connected foreground includes bodies and rackets. No large dilation
    # is used: a nearby shuttle should not disappear solely through mask padding.
    foreground = (np.abs(delta) > config["background_difference_floor"]).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
    person = np.zeros_like(foreground, bool)
    for j in range(1, count):
        if stats[j, cv2.CC_STAT_AREA] >= config["large_foreground_area_px"]:
            person[labels == j] = True
    positive = (delta > config["positive_difference_threshold"]) & gate & ~person & (ridge == 0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(positive.astype(np.uint8))
    points = []
    for j in range(1, count):
        area = int(stats[j, cv2.CC_STAT_AREA])
        if not config["minimum_component_area_px"] <= area <= config["maximum_component_area_px"]:
            continue
        if max(stats[j, 2:4]) > config["maximum_component_extent_px"]:
            continue
        y, x = np.nonzero(labels == j)
        weights = np.maximum(delta[y, x], 1.)
        point = np.average(np.column_stack((x, y)), axis=0, weights=weights)
        points.append(dict(uv=point.tolist(), area=area, contrast=float(np.mean(delta[y, x])),
                           pixel_sum=float(weights.sum())))
    return points, dict(positive=positive, person=person, ridge=ridge, difference=delta)


def persistent_clusters(rows, terminal, config):
    clusters = []
    for row in rows:
        if row["time_s"] < terminal["time_s"]+terminal["sigma_s"]:
            continue
        for point in row["points"]:
            uv = np.array(point["uv"])
            candidates = [(np.linalg.norm(uv-c["center"]), c) for c in clusters
                          if row["frame"] not in c["frames"]]
            distance, cluster = min(candidates, key=lambda x:x[0]) if candidates else (np.inf, None)
            if distance > config["rest_association_px"]:
                cluster = dict(center=uv, samples=[], frames=[], times=[])
                clusters.append(cluster)
            cluster["samples"].append(uv)
            cluster["frames"].append(row["frame"])
            cluster["times"].append(row["time_s"])
            cluster["center"] = np.median(cluster["samples"], axis=0)
    result = []
    for cluster in clusters:
        points = np.array(cluster["samples"])
        center = np.mean(points, axis=0)
        rms = float(np.sqrt(np.mean(np.sum((points-center)**2, axis=1))))
        span = max(cluster["times"])-min(cluster["times"])
        accepted = len(points) >= config["rest_minimum_frames"] and span >= config["rest_minimum_span_s"] and rms <= config["rest_maximum_rms_px"]
        previous = [row["frame"] for row in rows if row["time_s"] < terminal["time_s"]-terminal["sigma_s"]
                    and any(np.linalg.norm(np.array(p["uv"])-center) <= config["rest_association_px"] for p in row["points"])]
        if len(points) >= 3:
            covariance = (points-center).T@(points-center)/len(points)+config["centroid_noise_floor_px"]**2*np.eye(2)
            result.append(dict(uv=center.tolist(), frames=cluster["frames"], first_time_s=min(cluster["times"]),
                last_time_s=max(cluster["times"]), count=len(points), rms_px=rms, covariance_px2=covariance.tolist(),
                accepted_as_persistent_foreground=bool(accepted), preterminal_matching_frames=previous,
                accepted_as_new_rest_candidate=bool(accepted and len(previous) <= 1),
                rest_rejection_reason="present_before_terminal" if len(previous) > 1 else None))
    return sorted(result, key=lambda r:(not r["accepted_as_persistent_foreground"], -r["count"], r["rms_px"]))


def impact_fit(rows, times, uv, training, terminal, config):
    """Associate RGB points to automatic detections and profile a continuous kink."""
    selected = []
    for row in rows:
        frame = row["frame"]
        if not training[frame] or not np.isfinite(uv[frame]).all() or not row["points"]:
            continue
        near = min(row["points"], key=lambda p:np.linalg.norm(np.array(p["uv"])-uv[frame]))
        distance = np.linalg.norm(np.array(near["uv"])-uv[frame])
        if distance <= 10.:
            selected.append((frame, row["time_s"], near["uv"]))
    if len(selected) < 2*config["impact_minimum_points_per_side"]:
        return dict(status="rejected", reason="too_few_RGB_associations", associated_frames=[s[0] for s in selected])
    t = np.array([s[1] for s in selected])
    pixel = np.array([s[2] for s in selected])
    best = None
    profile = []
    dt = float(np.median(np.diff(times)))
    low, high = terminal["time_s"]-terminal["sigma_s"], terminal["time_s"]+terminal["sigma_s"]
    for knot in np.linspace(low, high, max(3, int(np.ceil((high-low)/(dt/10)))+1)):
        window_center = terminal["time_s"] if config.get("impact_fixed_window", False) else knot
        nearby = abs(t-window_center) <= config["impact_search_half_window_s"]
        offset = t[nearby]-knot
        if min(np.sum(offset < 0), np.sum(offset > 0)) < config["impact_minimum_points_per_side"]:
            continue
        values = pixel[nearby]
        matrix = np.column_stack((np.ones(len(offset)), np.minimum(offset, 0.), np.maximum(offset, 0.)))
        if config.get("impact_polynomial_order", 1) == 2:
            matrix = np.column_stack((matrix, np.minimum(offset, 0.)**2, np.maximum(offset, 0.)**2))
        coeff = np.linalg.lstsq(matrix, values, rcond=None)[0]
        residual = matrix@coeff-values
        sse = float(np.sum(residual**2))
        linear = np.column_stack((np.ones(len(offset)), offset))
        base_sse = float(np.sum((linear@np.linalg.lstsq(linear, values, rcond=None)[0]-values)**2))
        cosine = coeff[1]@coeff[2]/max(np.linalg.norm(coeff[1])*np.linalg.norm(coeff[2]), 1e-12)
        angle = float(np.rad2deg(np.arccos(np.clip(cosine, -1., 1.))))
        improvement = 1-sse/max(base_sse, 1e-12)
        inv = np.linalg.inv(matrix.T@matrix)
        scatter = residual.T@residual/max(len(values)-matrix.shape[1], 1)
        covariance = scatter*inv[0, 0]+config["impact_pixel_sd_floor"]**2*np.eye(2)
        result = dict(time_s=float(knot), uv=coeff[0].tolist(), covariance_px2=covariance.tolist(),
                associated_frames=[selected[j][0] for j in np.flatnonzero(nearby)], sse_px2=sse,
                rmse_px=float(np.sqrt(sse/len(values))), linear_sse_px2=base_sse,
                sse_improvement_fraction=improvement, direction_change_deg=angle,
                incoming_velocity_px_s=coeff[1].tolist(), outgoing_velocity_px_s=coeff[2].tolist(),
                time_interval_s=[low, high])
        profile.append(result)
        if best is None or sse/len(values) < best[0]:
            best = (sse/len(values), result)
    if best is None:
        return dict(status="rejected", reason="insufficient_observations_on_both_sides", associated_frames=[s[0] for s in selected])
    result = dict(best[1])
    result["source_frames"] = sorted({frame for row in profile for frame in row["associated_frames"]})
    # Profile the same data at each knot. These descriptive weights are not a
    # fully marginalized posterior or a calibrated time-coverage guarantee.
    if config.get("impact_fixed_window", False):
        costs = np.array([row["sse_px2"] for row in profile])/config["impact_pixel_sd_floor"]**2
        relative = costs-costs.min()
        weights = np.exp(-.5*relative)
        weights /= weights.sum()
        offsets = np.array([row["uv"] for row in profile])-result["uv"]
        covariance = np.array(result["covariance_px2"])+np.einsum("i,ij,ik->jk", weights, offsets, offsets)
        result["covariance_px2"] = covariance.tolist()
        result["time_sd_s"] = float(np.sqrt(weights@((np.array([row["time_s"] for row in profile])-result["time_s"])**2)))
        result["time_profile_covers_manual_window"] = bool(abs(profile[0]["time_s"]-low) < 1e-10 and abs(profile[-1]["time_s"]-high) < 1e-10)
        result["time_profile"] = [dict(time_s=row["time_s"], uv=row["uv"], sse_px2=row["sse_px2"],
            relative_chi_square=float(delta), weight=float(weight)) for row, delta, weight in zip(profile, relative, weights)]
        result["profile_note"] = "Same-data piecewise-quadratic profile, 2.5 px working localization scale; descriptive moments, not calibrated posterior intervals. Original manual time window retained."
    accepted = (result["direction_change_deg"] >= config["impact_minimum_direction_change_deg"]
        and result["sse_improvement_fraction"] >= config["impact_minimum_sse_improvement_fraction"]
        and result["linear_sse_px2"]-result["sse_px2"] >= config.get("impact_minimum_sse_improvement_px2", 25.))
    result.update(status="accepted_motion_kink" if accepted else "rejected", reason=None if accepted else "weak_motion_kink")
    return result


def ground_anchor(camera, impact, terminal, config):
    """Provide a soft ground observation only for a confirmed ground termination."""
    if terminal["kind"] != "ground" or impact.get("status") != "accepted_motion_kink":
        return None
    uv = np.array(impact["uv"])
    z = config["ground_point_height_m"]
    world = plane_point(camera, uv, z)
    if world is None:
        return None
    jac = np.column_stack([(plane_point(camera, uv+axis, z)-plane_point(camera, uv-axis, z))/2 for axis in np.eye(2)])
    dz = (plane_point(camera, uv, z+.001)-plane_point(camera, uv, z-.001))/.002
    covariance = jac@np.array(impact["covariance_px2"])@jac.T+np.outer(dz, dz)*config["ground_point_height_sd_m"]**2
    covariance[:2, :2] += np.eye(2)*config["minimum_ground_sd_m"]**2
    return dict(kind="first_ground_impact", uv=impact["uv"], covariance_px2=impact["covariance_px2"],
        cov_uv_px2=impact["covariance_px2"], xy_m=world[:2].tolist(), cov_xy_m2=covariance[:2, :2].tolist(),
        time_s=impact["time_s"], time_sd_s=impact.get("time_sd_s"), time_interval_s=impact["time_interval_s"],
        time_profile=impact.get("time_profile"), time_profile_covers_manual_window=impact.get("time_profile_covers_manual_window", False), xyz_m=world.tolist(),
        covariance_xyz_m2=covariance.tolist(), height_m=z, height_sd_m=config["ground_point_height_sd_m"],
        source_frames=impact["source_frames"], fit_frames_to_remove=impact["source_frames"],
        reuse_policy="Remove all listed source frames from original flight pixel factors before adding this summary factor. Guide observations were used for association, not as an extra independent spatial factor.",
        source="automatic RGB motion kink within confirmed ground-termination window",
        uncertainty_status="working covariance including explicit height and location floors; not coverage calibrated")
