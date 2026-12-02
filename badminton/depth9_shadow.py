"""Color-preserving floor-shadow candidates; never silently treat them as feet."""
import cv2
import numpy as np


def floor_points(camera, pixels):
    """Intersect native pixel rays with z=0, retaining invalid rays as NaNs."""
    pixels = np.asarray(pixels, float)
    centre, ray = camera.rays(pixels)
    distance = -centre[2]/ray[..., 2]
    points = centre+distance[..., None]*ray
    return np.where((distance > 0)[..., None], points[..., :2], np.nan)


def floor_mask(camera, shape, extents):
    x, y = extents
    polygon = camera.project(np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]], float))
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 1)
    return mask.astype(bool)


def shadow_mask(frame, background, camera, config):
    """No shuttle pixels, human ball labels or reference player positions used."""
    current = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(float)
    back = cv2.cvtColor(background, cv2.COLOR_BGR2HSV).astype(float)
    hue = abs(current[:, :, 0]-back[:, :, 0])*2
    hue = np.minimum(hue, 360-hue)
    drop = back[:, :, 2]-current[:, :, 2]
    mask = (hue < config["hue_difference_degrees"])
    mask &= (drop >= config["value_drop_min"]) & (drop <= config["value_drop_max"])
    mask &= (back[:, :, 1] >= config["minimum_background_saturation"])
    mask &= (current[:, :, 1] >= config["minimum_current_saturation"])
    mask &= (back[:, :, 2] >= config["minimum_background_value"])
    mask &= floor_mask(camera, frame.shape, config["floor_extent_xy_m"])
    if config.get("exclude_static_white_edges", False):
        white = ((back[:, :, 1] < config["static_white_max_saturation"]) &
                 (back[:, :, 2] > config["static_white_min_value"]))
        width = config["static_white_dilation_pixels"]
        white = cv2.dilate(white.astype(np.uint8), np.ones((width, width), np.uint8)).astype(bool)
        mask &= ~white
    # Do not blur the original measurements. A small closing links holes only.
    linked = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return linked.astype(bool), drop


def candidates(frame, background, camera, foot_pixel, body_height_px, config, *, mask_and_drop=None):
    """Return an ordered candidate list plus reasons; every position is a shadow centroid.

    The ranking uses only proximity and shape. It is not a calibrated probability.
    The bounding foot pixel is solely a search hint, not an observed ground point.
    """
    foot = np.asarray(foot_pixel, float)
    if foot.shape != (2,) or not np.isfinite(foot).all() or body_height_px < 8:
        return dict(status="missing_search_hint", candidates=[])
    mask, drop = shadow_mask(frame, background, camera, config) if mask_and_drop is None else mask_and_drop
    h, w = mask.shape
    radius = config["search_half_width_body_heights"]*body_height_px
    x0, x1 = max(0, int(np.floor(foot[0]-radius))), min(w, int(np.ceil(foot[0]+radius+1)))
    y0 = max(0, int(np.floor(foot[1]-config["search_up_body_heights"]*body_height_px)))
    y1 = min(h, int(np.ceil(foot[1]+config["search_down_body_heights"]*body_height_px+1)))
    if x1 <= x0 or y1 <= y0:
        return dict(status="search_outside_image", candidates=[])
    patch = mask[y0:y1, x0:x1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(patch.astype(np.uint8))
    result = []
    rejected = dict(area=0, vertical=0, shape=0)
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if not config["minimum_area_at_1280"]*(w/1280.)**2 <= area <= config["maximum_area_body_heights_squared"]*body_height_px**2:
            rejected["area"] += 1
            continue
        if height > config["maximum_component_height_body_heights"]*body_height_px:
            rejected["vertical"] += 1
            continue
        if width/max(1, height) < config["minimum_width_height_ratio"]:
            rejected["shape"] += 1
            continue
        py, px = np.nonzero(labels == label)
        pixels = np.column_stack((px+x0, py+y0))
        weights = np.maximum(1., drop[py+y0, px+x0])
        centre = np.average(pixels, axis=0, weights=weights)
        delta = pixels-centre
        covariance = (delta.T*weights)@delta/weights.sum()+config["pixel_uncertainty_floor"]**2*np.eye(2)
        floor = floor_points(camera, pixels)
        if not np.isfinite(floor).all():
            continue
        xy = floor_points(camera, centre)
        original = floor_points(camera, foot)
        pad = config["ground_centroid_to_foot_radius_m"]
        xy_range = np.array([floor.min(axis=0)-pad, floor.max(axis=0)+pad])
        distance = float(np.linalg.norm(centre-foot)/body_height_px)
        # Width or darkness alone is not evidence that a candidate is the correct foot shadow.
        rank = float(np.log1p(area)*np.exp(-.5*(distance/.5)**2))
        result.append(dict(centroid_uv=centre.tolist(), shadow_ground_centroid_xy_m=xy.tolist(),
            component_pixels=int(area), bbox_xywh=[int(x+x0), int(y+y0), int(width), int(height)],
            image_spread_plus_floor_covariance_px2=covariance.tolist(),
            candidate_foot_ground_envelope_xy_m=xy_range.tolist(),
            foot_proxy_to_shadow_centroid_distance_m=float(np.linalg.norm(xy-original)),
            foot_proxy_to_shadow_depth_change_m=float(xy[0]-original[0]),
            proxy_to_centroid_vertical_pixels=float(centre[1]-foot[1]),
            rank_score=rank, calibrated_probability=None, automatic_contact_constraint_approved=False))
    result.sort(key=lambda row:row["rank_score"], reverse=True)
    origin = floor_points(camera, foot)
    return dict(status="candidate" if result else "no_component", candidates=result,
                search_rect_xyxy=[x0, y0, x1, y1], rejected_counts=rejected,
                search_foot_pixel=foot.tolist(), body_height_px=float(body_height_px),
                hint_ground_xy_m=origin.tolist(),
                hint_outside_declared_floor=bool(np.any(abs(origin) > config["floor_extent_xy_m"])))


def conditional_height_interval(camera, shoe_pixel, candidate, maximum_height=.8):
    """Only a conditional interval under unverified vertical-light association.

    Evaluate every corner of the expanded ground envelope along the camera ray.
    It must not be presented as a measured jump height or a confidence interval.
    """
    foot = np.asarray(shoe_pixel, float)
    if foot.shape != (2,) or not np.isfinite(foot).all():
        return None
    centre, ray = camera.rays(foot)
    box = np.array(candidate["candidate_foot_ground_envelope_xy_m"])
    intervals = [0., maximum_height]
    # r_xy(h)=C_xy+(h-C_z)*d_xy/d_z.
    slope = ray[:2]/ray[2]
    origin = centre[:2]-centre[2]*slope
    for axis in range(2):
        if abs(slope[axis]) < 1e-12:
            if not box[0, axis] <= origin[axis] <= box[1, axis]:
                return None
            continue
        bounds = sorted((box[:, axis]-origin[axis])/slope[axis])
        intervals[0] = max(intervals[0], bounds[0])
        intervals[1] = min(intervals[1], bounds[1])
    return None if intervals[0] > intervals[1] else dict(
        minimum_m=float(intervals[0]), maximum_m=float(intervals[1]),
        status="conditional_geometric_envelope_not_calibrated",
        conditions="Correct shadow association and shadow-to-foot offset within the explicitly supplied allowance; no lighting validation")
