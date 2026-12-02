"""Check that camera-cut augmentation preserves labels without using them to select cuts."""

import unittest
from unittest.mock import patch

import numpy as np

from scripts.train_hit_rally import build_sequence_targets
from scripts.train_hit_raw_adaptation import camera_sequence_targets, encode_record, random_camera_views
from badminton import hit_kinematics as kin, hit_rally_model as rhm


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

    def test_v2_keeps_crop_rng_clock_and_original_record(self):
        t = 17 + np.arange(100) / 25
        record = dict(id="fixture", times_s=t, xy_px=np.column_stack((t, t)),
                      hits_s=t[[2, 20, 80]], bounces_s=t[[88]])
        original = {key: value.copy() for key, value in record.items() if isinstance(value, np.ndarray)}
        rng1, rng2 = np.random.default_rng(7916), np.random.default_rng(7916)
        old = random_camera_views(record, rng1, 20)
        new = random_camera_views(record, rng2, 20, target_policy="visible-events-v2")
        self.assertEqual(rng1.bit_generator.state, rng2.bit_generator.state)
        for first, second in zip(old, new):
            self.assertNotIn("camera_target_policy", first)
            self.assertEqual(second["camera_target_policy"], "visible-events-v2")
            for key in ("times_s", "xy_px", "hits_s", "bounces_s"):
                np.testing.assert_array_equal(first[key], second[key])
        for key, value in original.items():
            np.testing.assert_array_equal(record[key], value)
        self.assertNotIn("camera_target_policy", record)

    def test_later_contact_never_becomes_serve_and_live_keeps_full_rally(self):
        clock = np.arange(1., 2.01, .1)
        hits = np.array([.2, 1.5, 2.5])
        y = camera_sequence_targets(clock, hits, np.array([]), "visible-events-v2")
        self.assertEqual(y[5, 0], 1)
        self.assertTrue((y[:, 1] == 0).all())
        self.assertTrue((y[:, 3] == 1).all())
        between = camera_sequence_targets(np.array([.8, .9, 1.]), hits, np.array([]), "visible-events-v2")
        self.assertTrue((between[:, [0, 1, 2, 4, 5]] == 0).all())
        self.assertTrue((between[:, 3] == 1).all())

    def test_25fps_outside_gaussians_removed_without_rounding_to_frames(self):
        clock = 17 + np.arange(8) / 25
        hits = np.array([clock[0] - 1/75, clock[-1] + 1/75])
        bounces = np.array([clock[-1] + .02])
        old = camera_sequence_targets(clock, hits, bounces)
        new = camera_sequence_targets(clock, hits, bounces, "visible-events-v2")
        self.assertTrue((old[[0, -1], 0] > .45).all())
        self.assertGreater(old[-1, 2], .45)
        self.assertTrue((new[:, [0, 1, 2, 4, 5]] == 0).all())
        np.testing.assert_array_equal(new[:, 3], old[:, 3])
        # Contacts exactly on either supplied endpoint remain present; a later
        # retained contact still does not replace the original, outside serve.
        both = camera_sequence_targets(clock, np.array([hits[0], clock[0], clock[-1]]),
                                       np.array([clock[-1]]), "visible-events-v2")
        np.testing.assert_array_equal(both[[0, -1], 0], np.ones(2))
        self.assertEqual(both[-1, 2], 1)
        self.assertTrue((both[:, 1] == 0).all())
        serve = camera_sequence_targets(clock, np.array([clock[0], clock[-1]]), np.array([]), "visible-events-v2")
        self.assertEqual(serve[0, 1], 1)

    def test_encoded_macro_clock_controls_v2_but_unmarked_record_keeps_v1(self):
        t = 17 + np.arange(16) / 30
        record = dict(times_s=t, xy_px=np.zeros((len(t), 2)), image_size=(1280, 720),
                      hits_s=t[[0, 5, 8, 14]], bounces_s=t[[8]])
        indices = np.arange(4, 8)
        clock = t[indices]
        features = np.zeros((len(clock), kin.FEATURE_COUNT))
        norm = dict(center=np.zeros(kin.FEATURE_COUNT), scale=np.ones(kin.FEATURE_COUNT), pre_serve_window_s=.5)
        original_hits = record["hits_s"].copy()
        with patch.object(rhm, "macro_runs", return_value=[(indices, clock, features, None)]):
            old, _ = encode_record(record, norm)
            new, _ = encode_record(dict(record, camera_target_policy="visible-events-v2"), norm)
        np.testing.assert_array_equal(old[0][1].numpy()[:, :6], build_sequence_targets(clock, record["hits_s"], record["bounces_s"]))
        np.testing.assert_array_equal(new[0][0].numpy(), old[0][0].numpy())
        self.assertGreater(old[0][1][-1, 0], .45)
        self.assertLess(new[0][1][-1, 0], .1)
        self.assertEqual(new[0][1][1, 0], 1)
        self.assertTrue((new[0][1][:, 1].numpy() == 0).all())
        self.assertTrue((new[0][1][:, 2].numpy() == 0).all())
        np.testing.assert_array_equal(new[0][1][:, 3].numpy(), old[0][1][:, 3].numpy())
        np.testing.assert_array_equal(record["hits_s"], original_hits)


if __name__ == "__main__":
    unittest.main()
