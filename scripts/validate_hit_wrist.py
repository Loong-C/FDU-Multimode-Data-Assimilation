"""Regression checks for source-clock wrist rescue and cache identity."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from badminton import hit_wrist as wrist


def empty_pose(times):
    n = len(times)
    return dict(
        times=times.copy(),
        xy=np.full((n, 2, 6, 2), np.nan, dtype=np.float32),
        height=np.full((n, 2), np.nan, dtype=np.float32),
        quality=np.zeros((n, 2, 6), dtype=np.float32),
    )


class WristFlightTest(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(30) / 25
        self.f = 12
        self.xy = np.column_stack((20 + 200 * self.t, np.full(len(self.t), 100.0)))
        self.xy[9:16] = np.nan
        self.view = np.ones(len(self.t), dtype=bool)
        self.pose = empty_pose(self.t)
        self.pose["xy"][self.f, 0, 2] = [90.0, 100.0]
        self.pose["xy"][self.f, 0, 4] = [110.0, 100.0]
        self.pose["height"][self.f, 0] = 100
        self.signals = np.zeros((len(self.t), 2, 2, 4))
        self.signals[self.f, 0, 0, 0] = 4
        self.sides = np.zeros((len(self.t), 2))
        self.sides[self.f, 0] = 4
        self.peaks = np.array([self.f])

    def rescue(self, existing=(), probability=None):
        observed_motion = self.signals, self.sides, self.sides.max(axis=1), self.peaks
        with patch.object(wrist, "wrist_motion", return_value=observed_motion):
            return wrist.rescue_events(
                self.t, self.xy, self.view, self.pose, existing, network_hit_scores=probability
            )

    def test_flight_addition_preserves_network_score_and_native_time(self):
        first = dict(frame=1, time_s=self.t[1], score=0.90)
        last = dict(frame=24, time_s=self.t[24], score=0.87)
        found = self.rescue([first, last], np.full(len(self.t), 0.03))
        self.assertEqual(found[0], first)
        self.assertEqual(found[2], last)
        cue = found[1]
        self.assertEqual((cue["frame"], cue["time_s"], cue["player_side"]), (self.f, self.t[self.f], "far"))
        self.assertEqual(cue["network_hit_probability"], 0.03)
        self.assertEqual(cue["source"], "wrist_flight")
        self.assertAlmostEqual(cue["score"], 1 / (1 + cue["flight_distance_body_heights"]))
        self.assertLessEqual(cue["score"], 1)

    def test_no_rescue_over_camera_cut(self):
        self.view[10] = False
        self.assertEqual(self.rescue(), [])

    def test_gap_without_moving_shuttle_support(self):
        self.xy[np.isfinite(self.xy).all(axis=1)] = [50, 50]
        self.assertEqual(self.rescue(), [])
        self.xy[:] = np.nan
        self.assertEqual(self.rescue(), [])

    def test_single_existing_event_is_never_duplicated(self):
        original = [dict(frame=13, time_s=self.t[13], score=0.77)]
        self.assertEqual(self.rescue(original), original)
        self.assertEqual(wrist.separated_additions(self.t, [], [11, 12, 22], [2, 4, 3]), [12, 22])

    def test_native_clock_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            self.rescue([dict(frame=1, time_s=self.t[2])])
        self.pose["times"] = self.t + 0.015
        with self.assertRaises(ValueError):
            self.rescue()

    def test_missing_pose_and_short_clip(self):
        for n in (0, 1, 4):
            t = self.t[:n]
            pose = empty_pose(t)
            self.assertEqual(wrist.rescue_events(t, self.xy[:n], self.view[:n], pose, []), [])


class PoseCacheTest(unittest.TestCase):
    def test_shape_source_and_box_identity(self):
        with TemporaryDirectory() as temporary:
            cache = Path(temporary)
            video = cache / "synthetic-source"
            video.write_bytes(b"source identity")
            cues = dict(boxes_px=np.zeros((4, 2, 4)), main_view=np.ones(4, dtype=bool))
            pose = empty_pose(np.arange(4) / 25)
            with patch.object(wrist, "prepare_weights", return_value=cache / "weights"), patch.object(
                wrist, "_infer_pose", return_value=pose
            ) as infer:
                opts = dict(cache_dir=cache, player_cues_sha256="detector-A")
                first = wrist.extract_wrist_pose(video, cues, **opts)
                second = wrist.extract_wrist_pose(video, cues, **opts)
                self.assertEqual(infer.call_count, 1)
                self.assertEqual(first["metadata"], second["metadata"])
                self.assertEqual(first["metadata"]["pose_sha256"], wrist.MODEL_SHA256)
                self.assertEqual(first["metadata"]["frames"], 4)
                with (cache / "wrist_pose.npz").open("wb") as stream:
                    broken = dict(pose, xy=pose["xy"][:-1])
                    np.savez_compressed(stream, metadata=json.dumps(first["metadata"]), **broken)
                wrist.extract_wrist_pose(video, cues, **opts)
                self.assertEqual(infer.call_count, 2)
                cues["boxes_px"][0, 0, 0] += 1
                wrist.extract_wrist_pose(video, cues, **opts)
                self.assertEqual(infer.call_count, 3)
                wrist.extract_wrist_pose(video, cues, cache_dir=cache, player_cues_sha256="detector-B")
                self.assertEqual(infer.call_count, 4)
                archive = cache / "wrist_pose.npz"
                archive.write_bytes(archive.read_bytes()[:-80])
                wrist.extract_wrist_pose(video, cues, cache_dir=cache, player_cues_sha256="detector-B")
                self.assertEqual(infer.call_count, 5)
                with self.assertRaises(ValueError):
                    wrist.extract_wrist_pose(video, cues, expected_video_sha256="another movie")


if __name__ == "__main__":
    unittest.main()
