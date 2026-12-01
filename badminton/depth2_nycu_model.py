"""Research flight model with speed-dependent drag, correlated left errors and optional scale factors."""

from functools import lru_cache

import numpy as np
from scipy.integrate import odeint

from .flight import GRAVITY
from .posterior import PosteriorModel, flight_states, soft_l1_residual


def displacements(v, times, k, gamma, wind_xy=(0.0, 0.0), accel_xy=(0.0, 0.0)):
    wind = np.r_[wind_xy, 0.0]
    gravity = np.r_[accel_xy, -GRAVITY]

    def rhs(y, _):
        vel = y[3:]
        relative = vel - wind
        speed = max(np.linalg.norm(relative), 1e-8)
        out = np.empty(6)
        out[:3] = vel
        out[3:] = -k * speed * (speed / 5.0) ** gamma * relative + gravity
        return out

    return odeint(rhs, np.r_[np.zeros(3), v], times, rtol=2e-9, atol=3e-11)


def states(theta, times, k, gamma=0.0, wind_xy=(0.0, 0.0), accel_xy=(0.0, 0.0)):
    if gamma == 0.0 and not any(wind_xy) and not any(accel_xy):
        return flight_states(theta, times, k)
    grid, idx = np.unique(np.r_[0.0, times], return_inverse=True)
    x = displacements(theta[3:], grid, k, gamma, wind_xy, accel_xy)[idx[1:]]
    x[:, :3] += theta[:3]
    return x


def viewing(states_array, camera):
    rays = states_array[:, :3] - camera.center
    depth = np.linalg.norm(rays, axis=1)
    vel = states_array[:, 3:]
    cosine = np.sum(rays * vel, axis=1) / (
        depth * np.maximum(np.linalg.norm(vel, axis=1), 1e-8)
    )
    return depth, 1 - cosine**2


class DepthModel(PosteriorModel):
    def __init__(
        self,
        *args,
        gamma=0.0,
        rho=0.0,
        end_height=None,
        size=None,
        wind_xy=(0.0, 0.0),
        accel_xy=(0.0, 0.0),
        **kwargs
    ):
        super().__init__(*args, robust_scale=None, **kwargs)
        self.gamma, self.rho, self.end_height, self.size = gamma, rho, end_height, size
        self.wind_xy, self.accel_xy = wind_xy, accel_xy
        if gamma or any(wind_xy) or any(accel_xy):
            self._states = lru_cache(maxsize=32)(
                lambda vx, vy, vz, k: displacements(
                    np.array([vx, vy, vz]), self.grid, k, gamma, wind_xy, accel_xy
                )
            )
        self.ar = rho ** (np.diff(self.times) * 120)

    def _evaluate(self, x, strict):
        result = super()._evaluate(x, strict)
        if result is None:
            return None
        n = len(self.times)
        r = result[: 2 * n].reshape(n, 2)
        if self.rho:
            r[1:] = (r[1:] - self.ar[:, None] * r[:-1]) / np.sqrt(
                1 - self.ar[:, None] ** 2
            )
        result[: 2 * n] = soft_l1_residual(r.ravel(), 2.0)
        parts = [result]
        if self.end_height is not None:
            mean, sd = self.end_height
            parts.append([(self.final_height(x) - mean) / sd])
        if self.size is not None:
            theta, k = self.unpack(x)
            state = self._states(*theta[3:], k)[self.indices].copy()
            state[:, :3] += theta[:3]
            depth, tilt = viewing(state, self.camera)
            if np.any(depth < 0.01):
                depth = np.maximum(depth, 0.01)
            # The same pixel area response occurs across neighboring frames. Treat block means as
            # correlated measurements, estimated from whole training flights, instead of n anchors.
            blocks, observed_log_extent, coefficients, whiten = self.size
            rows = (
                np.log(depth)
                + observed_log_extent
                - coefficients[0]
                - coefficients[1] * tilt
            )
            parts.append(whiten @ (blocks @ rows))
        return np.concatenate(parts)
