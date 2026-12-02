"""Experimental background-aware streak fit near calibrated white court/net lines."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from .video_court import LINES


def line_distance(camera, shape):
    """Fixed metric geometry gate, independent of held-out ball labels."""
    mask = np.zeros(shape, np.uint8)
    for segment in LINES:
        points = np.column_stack((segment, np.zeros(2)))
        uv = np.rint(camera.project(points)).astype(np.int32)
        cv2.line(mask, tuple(uv[0]), tuple(uv[1]), 1, 2)
    y = np.linspace(-3.05, 3.05, 101)
    uv = np.rint(camera.project(np.column_stack((np.zeros_like(y), y, 1.524+.026*(y/3.05)**2)))).astype(np.int32)
    cv2.polylines(mask, [uv], False, 1, 3)
    return cv2.distanceTransform(1-mask, cv2.DIST_L2, 5)


def streak_center(gray, background, uv, seed, direction, spec):
    """Fit once; return a candidate and diagnostics, never a claimed true center."""
    radius = spec["roi_radius_px"]
    x, y = np.rint(uv).astype(int)
    height, width = gray.shape
    if not (radius <= x < width-radius and radius <= y < height-radius):
        return None, dict(reason="sensor_boundary")
    roi = np.s_[y-radius:y+radius+1, x-radius:x+radius+1]
    current = gray[roi].astype(float)
    bg = background[roi].astype(float)
    yy, xx = np.indices(current.shape, dtype=float)
    xx, yy = xx+x-radius, yy+y-radius
    outer = (xx-uv[0])**2+(yy-uv[1])**2 > (.8*radius)**2
    bias = np.median((current-bg)[outer])
    bg = np.clip(bg+bias, 0., 255.)
    direction = np.asarray(direction, float)
    direction /= max(np.linalg.norm(direction), 1e-12)
    if np.linalg.norm(direction) < .5:
        direction = np.array([1., 0.])
    side = np.array([-direction[1], direction[0]])
    def evaluate(q, derivative=False):
        dx, dy = xx-q[0], yy-q[1]
        a, b = dx*direction[0]+dy*direction[1], dx*side[0]+dy*side[1]
        amp, sa, sb = np.exp(q[2:])
        spot = amp*np.exp(-.5*((a/sa)**2+(b/sb)**2))
        latent = bg+spot
        predicted = np.clip(latent, 0., 255.)
        if not derivative:
            return ((predicted-current)/spec["pixel_intensity_sd"]).ravel()
        terms = np.stack((a*direction[0]/sa**2+b*side[0]/sb**2,
                          a*direction[1]/sa**2+b*side[1]/sb**2,
                          np.ones_like(a), (a/sa)**2, (b/sb)**2), axis=-1)
        return (terms*(spot*(latent < 255)/spec["pixel_intensity_sd"])[..., None]).reshape(-1, 5)
    limit = spec["maximum_shift_px"]
    low = np.r_[uv-limit, np.log([8., .6, .6])]
    high = np.r_[uv+limit, np.log([350., 6., 3.])]
    start = np.clip(np.r_[seed, np.log([max(15., np.max(current-bg)), 2., 1.2])], low+1e-7, high-1e-7)
    fit = least_squares(evaluate, start, jac=lambda q:evaluate(q, True), bounds=(low, high),
                        loss="soft_l1", f_scale=1., max_nfev=spec["iterations"], x_scale="jac")
    before = np.sum(np.minimum(((bg-current)/spec["pixel_intensity_sd"])**2, 25.))
    after = np.sum(np.minimum(evaluate(fit.x)**2, 25.))
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    covariance = np.linalg.pinv(fit.jac.T@fit.jac)
    sd = float(np.sqrt(max(np.linalg.eigvalsh(covariance[:2, :2]))))
    boundary = bool(np.any(abs(fit.x-low) < 1e-4) or np.any(abs(fit.x-high) < 1e-4))
    accepted = bool(fit.success and not boundary and singular[-1] > 1e-5
                    and sd <= spec["maximum_center_sd_px"] and after/max(before, 1e-9) <= spec["maximum_residual_ratio"])
    info = dict(reason="accepted" if accepted else "weak_or_misspecified_streak", accepted=accepted,
                candidate_uv=fit.x[:2].tolist(), fitted_scales_px=np.exp(fit.x[3:]).tolist(),
                local_center_sd_px=sd, residual_ratio=float(after/max(before, 1e-9)),
                parameter_boundary=boundary, nfev=fit.nfev)
    return fit.x[:2] if accepted else None, info
