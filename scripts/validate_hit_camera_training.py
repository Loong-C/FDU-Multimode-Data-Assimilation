"""Check that camera-cut augmentation preserves labels without using them to select cuts."""

import unittest

import numpy as np

from scripts.train_hit_rally import build_sequence_targets
from scripts.train_hit_raw_adaptation import random_camera_views


class CameraTargetTests(unittest.TestCase):
    def test_partial_views_preserve_native_clock_serve_and_live_targets(self):
        times = 17 + np.arange(300) / 30
        record = dict(id="fixture", times_s=times, xy_px=np.column_stack((times, times)),
                      hits_s=times[[10, 100, 200, 290]], bounces_s=times[[295]])
        alternate = dict(record, hits_s=times[[2, 60, 130, 150, 260]], bounces_s=times[[280]])
        views = random_camera_views(record, np.random.default_rng(253), 30)
        other = random_camera_views(alternate, np.random.default_rng(253), 30)
        original = build_sequence_targets(times, record["hits_s"], record["bounces_s"])
        has_left_cut = has_right_cut = False
        for view, different_labels in zip(views, other):
            np.testing.assert_array_equal(view["times_s"], different_labels["times_s"])
            indices = np.searchsorted(times, view["times_s"])
            np.testing.assert_array_equal(view["xy_px"], record["xy_px"][indices])
            target = build_sequence_targets(view["times_s"], view["hits_s"], view["bounces_s"])
            np.testing.assert_array_equal(target, original[indices])
            has_left_cut |= indices[0] > 100
            has_right_cut |= indices[-1] < 200
        self.assertTrue(has_left_cut and has_right_cut)
        self.assertEqual(random_camera_views(record, np.random.default_rng(1), 0), [])
        with self.assertRaises(ValueError):
            random_camera_views(record, np.random.default_rng(1), -1)


if __name__ == "__main__":
    unittest.main()
