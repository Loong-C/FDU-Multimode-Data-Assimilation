"""Regression checks for missing observations and the frame/time contract of the frozen detector."""

import unittest

import numpy as np

from badminton.hit_tcn import detect, load_model
from badminton.hit_timing import apply
from scripts.evaluate_hit_video import read
from scripts.stage75_real import output_file


class HitDetectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        obs = read(output_file("match1_1_01_00", "deployment"))
        cls.times = np.asarray(obs["times_s"])
        cls.xy = np.asarray(obs["uv"], dtype=float)
        cls.size = obs["camera"]["image_size"]
        cls.model = load_model()

    def predict(self, clock, xy):
        return detect(clock, xy, self.size, model=self.model)

    def test_no_track_or_isolated_point(self):
        xy = np.full_like(self.xy, np.nan)
        self.assertEqual(self.predict(self.times, xy), [])
        xy[100] = [300, 250]
        self.assertEqual(self.predict(self.times, xy), [])
        self.assertEqual(self.predict(self.times[:0], xy[:0]), [])

    def test_source_clock_and_temporal_gap(self):
        # Include irregular frame intervals as well as a large unsupported section.
        intervals = np.resize([.031, .033, .039], len(self.times) - 1)
        clock = 17.0 + np.r_[0., np.cumsum(intervals)]
        xy = self.xy.copy()
        xy[390:465] = np.nan
        events = self.predict(clock, xy)
        self.assertTrue(events)
        frames = [e["frame"] for e in events]
        self.assertEqual(frames, sorted(set(frames)))
        self.assertFalse(any(390 <= i < 465 for i in frames))
        self.assertEqual([e["time_s"] for e in events], list(clock[frames]))
        self.assertTrue(all(0 < e["score"] <= 1 for e in events))
        self.assertTrue(np.all(np.diff(clock[frames]) >= float(self.model["separation_s"]) - 1e-12))

    def test_invalid_clock(self):
        with self.assertRaises(ValueError):
            self.predict([0, 0, .1], self.xy[:3])
        with self.assertRaises(ValueError):
            self.predict([0, float("nan"), .1], self.xy[:3])

    def test_visual_timing_keeps_peak_and_respects_observation_gaps(self):
        clock = np.array([0., .04, .08, .11, .4, .44, .48])
        xy = np.ones((len(clock), 2))
        xy[3] = np.nan
        events = [dict(frame=i, time_s=clock[i], score=.8) for i in (2, 4)]
        corrected = apply(clock, xy, events, -.040)
        self.assertEqual([e["frame"] for e in corrected], [1, 4])
        self.assertEqual([e["peak_time_s"] for e in corrected], list(clock[[2, 4]]))
        self.assertEqual(corrected, apply(clock, xy, corrected, -.04))


if __name__ == "__main__":
    unittest.main()
