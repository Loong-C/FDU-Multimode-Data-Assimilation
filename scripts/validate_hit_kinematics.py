"""Regression tests for native-clock feature invariance under source offsets."""

import unittest

import numpy as np

from badminton.hit_kinematics import clean_shuttle_track, kinematic_features


class KinematicClockTest(unittest.TestCase):
    def test_pre_serve_window_extends_hidden_contact_candidates(self):
        clock = np.arange(90, dtype=float) / 30
        xy = np.column_stack((640 + 20 * clock, 250 + 15 * clock))
        xy[:45] = np.nan
        _, default_mask, _ = kinematic_features(clock, xy, (1280, 720))
        _, extended_mask, _ = kinematic_features(clock, xy, (1280, 720), pre_serve_window_s=1.0)
        self.assertFalse(default_mask[24])
        self.assertTrue(extended_mask[24])
        self.assertFalse(extended_mask[12])
        np.testing.assert_array_equal(default_mask[45:], extended_mask[45:])

    def track(self, clock):
        elapsed = clock - clock[0]
        xy = np.column_stack((640. + 140. * np.sin(elapsed * 2.),
                              200. + 190. * np.abs(np.sin(elapsed * 3.))))
        xy[:7] = np.nan
        xy[80:95] = np.nan
        xy[210:276] = np.nan
        xy[320:] = np.nan
        # A false detection far from the smooth trajectory exercises the cleaner.
        xy[140:143] = [1100., 10.]
        return xy

    def assert_origin_invariance(self, clock):
        xy = self.track(clock)
        for window in (.5, 1.):
            original = kinematic_features(clock, xy, (1280, 720), pre_serve_window_s=window)
            shifted = kinematic_features(clock + 10000., xy, (1280, 720), pre_serve_window_s=window)
            for actual, expected in zip(shifted, original):
                np.testing.assert_array_equal(actual, expected)
        cleaned = clean_shuttle_track(clock, xy, (1280, 720))
        shifted_cleaned = clean_shuttle_track(clock + 10000., xy, (1280, 720))
        for actual, expected in zip(shifted_cleaned, cleaned):
            np.testing.assert_array_equal(actual, expected)

    def test_constant_native_rates(self):
        for fps in (25., 30000. / 1001., 30., 60.):
            with self.subTest(fps=fps):
                self.assert_origin_invariance(np.arange(350, dtype=float) / fps)

    def test_variable_native_frame_intervals(self):
        clock = np.r_[0., np.cumsum(np.resize([.031, .033, .039], 349))]
        self.assert_origin_invariance(clock)

    def test_macro_segment_features_do_not_depend_on_source_frame_phase(self):
        clock = np.arange(350, dtype=float) / 30.
        xy = self.track(clock)
        xy[:30] = np.nan
        expected = kinematic_features(clock, xy, (1280, 720))
        for prefix_frames in (1, 2):
            with self.subTest(prefix_frames=prefix_frames):
                padded_xy = np.pad(xy, ((prefix_frames, 0), (0, 0)), constant_values=np.nan)
                source_clock = np.arange(len(padded_xy), dtype=float) / 30.
                actual = kinematic_features(source_clock, padded_xy, (1280, 720))
                for full, cropped in zip(actual, expected):
                    np.testing.assert_array_equal(full[prefix_frames:], cropped)

    def test_invalid_source_clock_still_rejected(self):
        for clock in ([0., 0., .1], [0., float("nan"), .1], [.1, .05, .2]):
            with self.subTest(clock=clock), self.assertRaises(ValueError):
                kinematic_features(clock, np.ones((3, 2)), (1280, 720))


if __name__ == "__main__":
    unittest.main()
