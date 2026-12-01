"""Local information and metric depth diagnostics for a fixed calibrated camera."""

import numpy as np

from .flight import GRAVITY


def scaled_jacobian(function, parameters, scales, step=1e-4):
    """Differentiate in dimensionless coordinates; function may return an array."""
    x = np.asarray(parameters, dtype=float)
    scales = np.asarray(scales, dtype=float)
    if x.ndim != 1 or scales.shape != x.shape or np.any(scales <= 0) or step <= 0:
        raise ValueError("One positive physical scale per parameter and positive step required")
    columns = []
    for offset in np.diag(step * scales):
        columns.append((function(x + offset) - function(x - offset)) / (2 * step))
    return np.stack(columns, axis=-1)


def whiten_pixels(jacobian, covariance):
    """Whiten N x 2 x P pixel derivatives with shared or per-frame 2 x 2 covariance."""
    jacobian = np.asarray(jacobian)
    covariance = np.asarray(covariance)
    if jacobian.ndim != 3 or jacobian.shape[1] != 2:
        raise ValueError("Expected two pixel coordinates per time")
    cholesky = np.linalg.cholesky(np.broadcast_to(covariance, (len(jacobian), 2, 2)))
    return np.linalg.solve(cholesky, jacobian).reshape(-1, jacobian.shape[-1])


def spectrum(jacobian, relative_tolerance=1e-8):
    """SVD in noise units. Leave unresolved parameter directions unbounded."""
    jacobian = np.asarray(jacobian)
    # A wide matrix needs the additional right null vectors.
    _, values, vt = np.linalg.svd(jacobian, full_matrices=jacobian.shape[0] < jacobian.shape[1])
    rank = int(np.sum(values > values[0] * relative_tolerance))
    values = np.pad(values, (0, len(vt) - len(values)))
    covariance = None
    if rank == len(vt):
        inverse = vt.T / values
        covariance = inverse @ inverse.T
    return values, vt, rank, covariance


def depth_from_curvature(camera, times, pixels, sigma_px, degree=3):
    """Estimate depth at window midpoint and uncertainty in its denominator.

    A local polynomial in scaled time estimates unit rays and their first two
    derivatives. Propagate coordinate noise through the polynomial AND the
    normal vector. A ratio with denominator compatible with zero is flagged.
    Pixel errors are independent and isotropic in this diagnostic.
    """
    times = np.asarray(times, dtype=float)
    pixels = np.asarray(pixels, dtype=float)
    if (degree < 2 or len(times) < degree + 1 or pixels.shape != (len(times), 2)
            or np.any(np.diff(times) <= 0) or sigma_px < 0):
        raise ValueError("Need a positive time span, enough points, and a nonnegative noise scale")
    half = (times[-1] - times[0]) / 2
    relative = (times - (times[0] + half)) / half
    weights = np.linalg.pinv(np.polynomial.polynomial.polyvander(relative, degree))[:3]
    weights[1] /= half
    weights[2] *= 2 / half**2

    def components(uv):
        _, rays = camera.rays(uv)
        ray, velocity, acceleration = weights @ rays
        normal = np.cross(ray, velocity)
        return np.array([-GRAVITY * normal[2], normal @ acceleration])

    numerator, denominator = components(pixels)
    _, rays = camera.rays(pixels)
    ray, velocity, acceleration = weights @ rays
    # Gradient of det(ray, velocity, acceleration) w.r.t. each input unit ray.
    ray_gradient = weights.T @ np.stack([np.cross(velocity, acceleration),
                                         np.cross(acceleration, ray), np.cross(ray, velocity)])
    pixel_gradient = []
    for delta in np.eye(2) * 0.001:
        dr = (camera.rays(pixels + delta)[1] - camera.rays(pixels - delta)[1]) / 0.002
        pixel_gradient.append(np.sum(ray_gradient * dr, axis=1))
    sd = sigma_px * np.linalg.norm(pixel_gradient)
    depth = numerator / denominator if abs(denominator) > 1e-13 else np.nan
    resolved = bool(np.isfinite(depth) and depth > 0 and abs(denominator) > max(1e-13, 1.96 * sd))
    return depth, denominator, sd, resolved
