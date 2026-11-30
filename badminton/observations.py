"""Timestamped monocular shuttle detections and candidate contacts in one video clock.

Supply image coordinates in the calibrated camera's pixel space. Times may be
frame timestamps or absolute video PTS in seconds. Sources identify the upstream
annotator or detector. Missing detections are pairs of NaNs. The caller supplies
the training split separately so event classification never reschedules heldouts.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .court import DOUBLES_HALF_WIDTH, net_height
from .flight import DEFAULT_DRAG
from .posterior import PosteriorModel


PIXEL_SD = 2.5  # Default per-coordinate localization scale in pixels.
FOOT_SD = 1.0  # Foot-to-contact proxy accounts for stance, reach and timing.


class StrokeModel(PosteriorModel):
    """A free-flight segment ending airborne, optionally at the next racket contact.

    confirmed_crossing adds soft evidence of passage above and between the net
    posts. It uses the probe's 0.10 m half-court margins (0.15 m scale), the
    post-width excess (0.15 m), and the local net-top shortfall (0.08 m).
    No contact height or in-bounds landing measurement is added.
    """

    def __init__(self, camera, times, pixels, *, horizon, player, receiver, fixed_k, sigma_px=PIXEL_SD,
                 R=None, robust_scale=None, confirmed_crossing=False):
        constraints = {} if player is None else {"player_xy": (player, FOOT_SD)}
        super().__init__(
            camera, times, pixels, sigma_px=sigma_px, fixed_k=fixed_k, constraints=constraints,
            R=R, robust_scale=robust_scale
        )
        if not np.isfinite(horizon) or horizon < self.times[-1]:
            raise ValueError("The next contact must be at or after the last trusted detection")
        if receiver is not None and (np.shape(receiver) != (2,) or not np.isfinite(receiver).all()):
            raise ValueError("Expected a finite receiver foot proxy in court coordinates")
        self.receiver = receiver
        self.airborne_until = horizon
        self.confirmed_crossing = confirmed_crossing
        if confirmed_crossing:
            # Opposing feet indicate direction. Missing or coincident proxies
            # leave both directions admissible.
            hitter_x = 0. if player is None else player[0]
            receiver_x = 0. if receiver is None else receiver[0]
            self.hitter_side = np.sign(hitter_x - receiver_x)
        # A fixed grid keeps the optional crossing calculation smooth as the
        # crossing time moves between fitted frames. x is monotone under drag.
        crossing_grid = np.arange(0., horizon, 1/240.) if confirmed_crossing else []
        self.grid = np.unique(np.r_[self.grid, crossing_grid, horizon])
        self.indices = np.searchsorted(self.grid, self.times)
        self.end_index = np.searchsorted(self.grid, horizon)

    def end_position(self, x):
        theta, k = self.unpack(x)
        return theta[:3] + self._states(*theta[3:], k)[self.end_index, :3]

    def final_height(self, x):
        return self.end_position(x)[2]

    def _evaluate(self, x, strict):
        r = super()._evaluate(x, strict)
        if r is None:
            return None
        end = self.end_position(x)
        if strict and end[2] < -1e-9:
            return None
        if self.receiver is not None:
            r = np.r_[r, (end[:2] - self.receiver) / FOOT_SD]
        if self.confirmed_crossing:
            theta, k = self.unpack(x)
            path = self._states(*theta[3:], k)[:, :3] + theta[:3]
            if path[0, 0] > path[-1, 0]:
                path = path[::-1]
            # If the path misses the net plane, score its nearest endpoint.
            # The conditional measurement then remains continuous at first crossing.
            nearest_x = np.clip(0., path[0, 0], path[-1, 0])
            y = np.interp(nearest_x, path[:, 0], path[:, 1])
            z = np.interp(nearest_x, path[:, 0], path[:, 2])
            post_y = np.clip(y, -DOUBLES_HALF_WIDTH, DOUBLES_HALF_WIDTH)
            side = self.hitter_side or (1. if theta[0] >= end[0] else -1.)
            r = np.r_[r, min(side*theta[0]-.10, 0.)/.15, min(-side*end[0]-.10, 0.)/.15,
                      (y-post_y)/.15, min(z-net_height(post_y), 0.)/.08]
        return r


@dataclass(frozen=True)
class ContactWindow:
    """Nominal contact and closed plausible interval on the observation clock."""

    time_s: float
    earliest_s: float
    latest_s: float
    source: str

    def __post_init__(self):
        if (not np.isfinite([self.earliest_s, self.time_s, self.latest_s]).all()
                or not self.earliest_s <= self.time_s <= self.latest_s):
            raise ValueError("Contact interval must be finite and contain its nominal time")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("Record the source of the contact candidate")

    @classmethod
    def from_frames(cls, time_s, radius_frames, fps, source):
        """Convert the stated plus/minus annotation radius from frames to seconds."""
        if not (np.isfinite(fps) and fps > 0 and np.isfinite(radius_frames) and radius_frames >= 0):
            raise ValueError("Expected positive frame rate and nonnegative finite contact radius")
        radius = radius_frames / fps
        return cls(time_s, time_s-radius, time_s+radius, source)


def _clock_tolerance(t):
    # Equivalent source frame arithmetic can differ by a few floating-point ULPs.
    return 4 * np.spacing(max(1., abs(t)))


@dataclass
class StrokeObservations:
    """All scheduled frames; both event windows survive masking and fitting.

    stop is the next racket contact, or None for an open-ended segment. A receiver
    proxy is meaningful only at a recorded next contact. Unit of covariance_px2
    is square pixels (2x2, or N x 2 x 2 in the same order as times_s).
    """

    times_s: np.ndarray
    uv: np.ndarray
    start: ContactWindow
    stop: Optional[ContactWindow] = None
    source: str = field(kw_only=True)
    covariance_px2: Optional[np.ndarray] = field(default=None, kw_only=True)

    def __post_init__(self):
        self.times_s = np.asarray(self.times_s, dtype=float)
        self.uv = np.asarray(self.uv, dtype=float)
        if (self.times_s.ndim != 1 or not np.isfinite(self.times_s).all()
                or np.any(np.diff(self.times_s) <= 0) or self.uv.shape != (len(self.times_s), 2)):
            raise ValueError("Expected ordered distinct frame times and one pixel pair per frame")
        if not (np.isfinite(self.uv).all(axis=1) | np.isnan(self.uv).all(axis=1)).all():
            raise ValueError("Use two finite coordinates or a pair of NaNs for each detection")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("Record the source of the pixel observations")
        if self.stop is not None and self.stop.time_s <= self.start.time_s:
            raise ValueError("The next contact must be later than the launch")
        if self.covariance_px2 is not None:
            cov = np.asarray(self.covariance_px2, dtype=float)
            if cov.shape not in ((2, 2), (len(self.times_s), 2, 2)):
                raise ValueError("Pixel covariance must be 2 x 2 or N x 2 x 2")
            self.covariance_px2 = np.broadcast_to(cov, (len(self.times_s), 2, 2))

    def free_flight_mask(self):
        """True only strictly between the closed uncertainty intervals of both contacts."""
        left = self.start.latest_s
        mask = self.times_s > left + _clock_tolerance(left)
        if self.stop is not None:
            right = self.stop.earliest_s
            mask &= self.times_s < right - _clock_tolerance(right)
        return mask

    def fit_model(self, camera, fit_mask, *, boundary=True, robust=True, player=None,
                  receiver=None, confirmed_crossing=False, fixed_k=DEFAULT_DRAG, sigma_px=PIXEL_SD):
        """Construct the common target for fit_map and sample_posterior.

        With boundary disabled, ownership follows nominal half-open segments.
        The horizon for a known next contact always uses its nominal event time.
        Without one it extends to the last fitted detection. The optional net
        information asserts a crossing inside this modeled time interval.
        """
        fit_mask = np.asarray(fit_mask)
        if fit_mask.dtype != bool or fit_mask.shape != self.times_s.shape:
            raise ValueError("fit_mask must be one boolean per scheduled frame")
        if self.stop is None and receiver is not None:
            raise ValueError("A receiver proxy requires a next contact time")
        if boundary:
            eligible = self.free_flight_mask()
        else:
            left = self.start.time_s
            eligible = self.times_s >= left - _clock_tolerance(left)
            if self.stop is not None:
                right = self.stop.time_s
                eligible &= self.times_s < right - _clock_tolerance(right)
        used = fit_mask & eligible & np.isfinite(self.uv).all(axis=1)
        if used.sum() < 3:
            raise ValueError(f"Only {used.sum()} fitted detections remain; at least three are required")
        elapsed = np.maximum(self.times_s[used]-self.start.time_s, 0.)
        horizon = elapsed[-1] if self.stop is None else self.stop.time_s-self.start.time_s
        cov = None if self.covariance_px2 is None else self.covariance_px2[used]
        sigma = np.asarray(sigma_px, dtype=float)
        if sigma.shape in (self.times_s.shape, self.uv.shape):
            sigma = sigma[used]
        model = StrokeModel(camera, elapsed, self.uv[used], horizon=horizon, player=player,
                            receiver=receiver, fixed_k=fixed_k, R=cov, sigma_px=sigma,
                            robust_scale=2. if robust else None, confirmed_crossing=confirmed_crossing)
        model.fit_mask = used
        model.start, model.stop = self.start, self.stop
        return model
