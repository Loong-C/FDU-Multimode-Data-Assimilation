"""Regression checks for event ownership, pixel density and posterior support."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from badminton.camera import Camera
from badminton.flight import DEFAULT_DRAG, GRAVITY
from badminton.observations import ContactWindow, StrokeObservations
from badminton.posterior import PosteriorModel, fit_map
from badminton.real_study import StrokeModel


def reference_positions(theta, times, k):
    def rhs(t, s):
        return np.r_[s[3:], -k*np.linalg.norm(s[3:])*s[3:] - [0., 0., GRAVITY]]

    solution = solve_ivp(rhs, (0., max(times)), theta, dense_output=True, method="DOP853",
                         rtol=1e-12, atol=1e-13)
    return solution.sol(times)[:3].T


class ObservationModelTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera((640, 480), 750., [[0, -1, 0], [0, 0, -1], [1, 0, 0]], [0, 2, 12])
        self.theta = np.array([-3., .5, 2.3, 15., -1.5, 4.])
        self.times = np.arange(14)/25
        self.source = "synthetic fixture"
        self.start = ContactWindow.from_frames(3., 2, 25., self.source)
        self.stop = ContactWindow.from_frames(3.48, 1, 25., self.source)
        self.world = reference_positions(self.theta, self.times, DEFAULT_DRAG)
        self.uv = self.camera.project(self.world)
        self.mask = np.ones(len(self.uv), dtype=bool)
        self.mask[6] = False

    def test_time_membership_and_heldout_isolation(self):
        obs = StrokeObservations(3. + self.times, self.uv.copy(), self.start, self.stop, source=self.source)
        expected = (np.arange(14) >= 3) & (np.arange(14) <= 10)
        np.testing.assert_array_equal(obs.free_flight_mask(), expected)
        model = obs.fit_model(self.camera, self.mask)
        np.testing.assert_array_equal(model.fit_mask, expected & self.mask)
        self.assertEqual(model.start, self.start)
        self.assertEqual(model.stop, self.stop)
        self.assertAlmostEqual(model.airborne_until, .48)
        cost = model.log_prob(self.theta)
        obs.uv[~model.fit_mask] = [123456., 987654.]
        self.assertEqual(obs.fit_model(self.camera, self.mask).log_prob(self.theta), cost)
        obs.uv[model.fit_mask] = np.nan
        with self.assertRaisesRegex(ValueError, "at least three"):
            obs.fit_model(self.camera, self.mask)

    def test_absolute_nonuniform_timestamps_and_open_end(self):
        off = 130.124
        times = off + np.array([.011, .014, .015, .016, .036, .071, .084, .121])
        start = ContactWindow(off+.012, off-.02, off+.015, self.source)
        obs = StrokeObservations(times, self.uv[:len(times)], start, source=self.source)
        train = np.array([True]*7 + [False])
        model = obs.fit_model(self.camera, train)
        np.testing.assert_array_equal(np.flatnonzero(model.fit_mask), [3, 4, 5, 6])
        self.assertAlmostEqual(model.airborne_until, times[-2]-start.time_s)
        with self.assertRaisesRegex(ValueError, "next contact"):
            obs.fit_model(self.camera, train, receiver=[2., 0.])

    def test_density_includes_unmodified_gaussian_information(self):
        noise = np.c_[.8*np.arange(14), -1.3*np.arange(14)]
        noise[7] = [-81., 35.]
        uv = self.uv + noise
        uv[8] = np.nan
        cov = np.array([[[1.+i, .4], [.4, 5.]] for i in range(14)])
        obs = StrokeObservations(3.+self.times, uv, self.start, self.stop, source=self.source,
                                 covariance_px2=cov)
        player, receiver = np.array([-5., -.2]), np.array([2.6, 1.9])
        for robust in [False, True]:
            model = obs.fit_model(self.camera, self.mask, player=player, receiver=receiver, robust=robust)
            used = model.fit_mask
            white = np.stack([np.linalg.solve(np.linalg.cholesky(R), e) for R, e in zip(cov[used], noise[used])])
            pixels = np.sum(4*(np.sqrt(1.+(white/2.)**2)-1.)) if robust else .5*np.sum(white**2)
            priors = .5*np.sum(((self.theta-model.mean)/model.std)**2)
            feet = .5*(np.sum((self.theta[:2]-player)**2) + np.sum((self.world[12, :2]-receiver)**2))
            self.assertAlmostEqual(-model.log_prob(self.theta), pixels + priors + feet, places=5)
            r = model.residual(self.theta)
            self.assertAlmostEqual(-model.log_prob(self.theta), .5*r@r, places=10)
        with self.assertRaisesRegex(ValueError, "positive definite"):
            StrokeObservations(3.+self.times, self.uv, self.start, source=self.source,
                               covariance_px2=[[1., 2.], [2., 1.]]).fit_model(self.camera, self.mask)

    def test_nominal_model_reproduces_baseline_and_map_target(self):
        obs = StrokeObservations(3.+self.times, self.uv, self.start, self.stop, source=self.source)
        mask = self.mask & (np.arange(14) < 12)
        baseline = StrokeModel(self.camera, self.times[mask], self.uv[mask], horizon=.48,
                               player=[-3, .5], receiver=[1.4, 0], fixed_k=DEFAULT_DRAG)
        model = obs.fit_model(self.camera, self.mask, boundary=False, robust=False, player=[-3, .5],
                              receiver=[1.4, 0])
        np.testing.assert_allclose(model.residual(self.theta), baseline.residual(self.theta), atol=1e-8)
        for robust in [False, True]:
            model = obs.fit_model(self.camera, self.mask, robust=robust)
            fit = fit_map(model)
            self.assertTrue(any(m.success for m in fit.starts))
            self.assertAlmostEqual(min(m.cost for m in fit.starts if m.success), -model.log_prob(fit.x))
            self.assertTrue(np.isfinite(model.log_prob(fit.x)))
            grounded = self.theta.copy()
            grounded[2], grounded[5] = .1, -4.
            self.assertEqual(model.log_prob(grounded), -np.inf)
            outside = self.theta.copy()
            outside[0] = model.upper[0]+.01
            self.assertEqual(model.log_prob(outside), -np.inf)
        # Check positive-depth and invertible radial projection support separately.
        for shift, k1 in [(-50., 0.), (8., -50.)]:
            cam = Camera((640, 480), 750., self.camera.R, [0., 2., shift], k1)
            model = obs.fit_model(cam, self.mask)
            self.assertEqual(model.log_prob(self.theta), -np.inf)

    def test_robust_pixels_preserve_existing_joint_log_drag_prior(self):
        params = np.r_[self.theta, np.log(DEFAULT_DRAG)]
        dobs = dict(constraints={"height": (.2, .1)}, robust_scale=2.)
        fixed = PosteriorModel(self.camera, self.times, self.uv, fixed_k=DEFAULT_DRAG, **dobs)
        joint = PosteriorModel(self.camera, self.times, self.uv, k_prior_median=DEFAULT_DRAG*2,
                               log_k_sd=.35, **dobs)
        extra = .5 * (np.log(2.)/.35)**2
        self.assertAlmostEqual(joint.log_prob(params), fixed.log_prob(self.theta)-extra, places=6)
        self.assertAlmostEqual(joint.residual(params)[-1], (self.theta[2]-.2)/.1)

    def test_conditional_net_measurement(self):
        obs = StrokeObservations(3.+self.times, self.uv, self.start, self.stop, source=self.source)
        base = obs.fit_model(self.camera, self.mask, player=[-3, .5], receiver=[3, 0])
        net = obs.fit_model(self.camera, self.mask, player=[-3, .5], receiver=[3, 0], confirmed_crossing=True)
        np.testing.assert_allclose(net.residual(self.theta)[-4:], 0., atol=1e-10)
        low = np.array([-.5, 0., .8, 6., 0., 4.])
        self.assertGreater(np.linalg.norm(net.residual(low)[-4:]), 1.)
        station = np.array([0., 0., 2., 0., .1, 2.])
        self.assertGreater(np.linalg.norm(net.residual(station)[-4:]), 0.)
        self.assertTrue(np.isfinite(base.log_prob(station)))
        # Move the same path through an endpoint crossing and compare new terms.
        grazing = low.copy()
        grazing[0] -= net.end_position(low)[0]
        before, after = grazing.copy(), grazing.copy()
        before[0] -= 1e-5
        after[0] += 1e-5
        np.testing.assert_allclose(net.residual(before)[-4:], net.residual(after)[-4:], atol=1e-3)
        wide = self.theta.copy()
        wide[1] = 4.
        self.assertGreater(net.residual(wide)[-2], 1.)
        for theta in (self.theta, low, station, grazing, wide):
            if np.isfinite(net.log_prob(theta)):
                self.assertAlmostEqual(-net.log_prob(theta), .5*np.sum(net.residual(theta)**2), places=8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
