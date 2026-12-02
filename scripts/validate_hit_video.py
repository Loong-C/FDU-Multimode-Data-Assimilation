"""Regression checks for model dispatch and verified raw-video cache consumption."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from badminton import hit_video
from scripts.stage7_fetch_tracknet import digest


class HitVideoTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.video = self.root / "video.mp4"
        self.video.write_bytes(b"source video fixture")
        self.output = self.root / "hits.json"
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.track = self.cache / "shuttle.csv"
        self.track.write_bytes(b"verified automatic track fixture")
        self.heatmaps = self.cache / "shuttle-heatmaps.npz"
        self.heatmaps.write_bytes(b"verified automatic heatmap fixture")
        self.model = self.root / "model.npz"
        np.savez(self.model, version=2)
        self.times = np.array([0.0, 0.04, 0.081, 0.12, 0.16])
        self.xy = np.array([[320, 300], [320, 290], [320, 275], [320, 295], [320, 310]], float)
        self.events = [dict(frame=2, time_s=0.081, score=0.9, peak_frame=3, peak_time_s=0.12)]
        self.meta = dict(frames=5, width=640, height=360, fps=25,
                         source="automatic_raw_TrackNetV3", time_source="decoded PTS relative to first frame",
                         cache_key=dict(video_sha256=digest(self.video)),
                         output_sha256={"shuttle.csv": digest(self.track),
                                        "shuttle-heatmaps.npz": digest(self.heatmaps)})
        self.shuttle = self.start_patch("detect_shuttle", return_value=self.meta)
        self.start_patch("read_shuttle", return_value=(self.times, self.xy, None))
        self.legacy_load = self.start_patch("load_model", return_value={"legacy": True})
        self.legacy_detect = self.start_patch("detect", return_value=self.events)
        self.rally_load = self.start_patch("rally.load_model", return_value={"native": True})
        self.rally_detect = self.start_patch("rally.detect", return_value=self.events)

    def start_patch(self, name, **kwargs):
        patcher = patch("badminton.hit_video." + name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def predict(self, **kwargs):
        return hit_video.predict_video(self.video, self.output, cache_dir=self.cache,
                                       model_path=self.model, **kwargs)

    def make_cues(self, *, video_sha=None, main_view=None):
        main_view = np.ones(5, dtype=bool) if main_view is None else main_view
        np.savez(self.cache / "player_swing_cues.npz", main_view=main_view,
                 image_size=np.array([640, 360]), swing_z=np.ones((5, 2)))
        (self.cache / "player_swing_cues.json").write_text(
            json.dumps(dict(version=hit_video.multimodal.CUE_CACHE_VERSION,
                            video_sha256=video_sha or digest(self.video))), encoding="utf-8")
        self.start_patch("multimodal.extract_player_and_swing_cues", return_value={})
        self.start_patch("multimodal.enhance_shuttle_from_heatmaps",
                         return_value=(self.xy, np.ones(5), np.zeros(5, dtype=bool)))
        self.start_patch("multimodal.reach_and_swing_alignment",
                         return_value=(np.ones((5, 2)), np.zeros(5)))

    def test_native_visual_dispatch_preserves_decoded_timestamps(self):
        report = self.predict()
        self.legacy_load.assert_not_called()
        self.legacy_detect.assert_not_called()
        self.assertEqual(report["contact_model_family"], "RallyHitNet")
        self.assertEqual(report["events"][0]["time_s"], self.times[2])
        self.assertIs(self.rally_detect.call_args.args[0], self.times)
        self.assertEqual(self.rally_detect.call_args.kwargs["timing"], "visual")
        self.assertNotIn("timing_offset_s", report)
        self.assertEqual(json.loads(self.output.read_text())["events"], self.events)

    def test_pose_mode_supplies_original_unfilled_track_and_model_scores(self):
        self.make_cues()
        self.xy[1] = np.nan
        pose = {"metadata": {"pose_sha256": "fixture"}}
        extract = self.start_patch("hit_wrist.extract_wrist_pose", return_value=pose)
        scores = np.array([.0, .1, .9, .1, .0])
        self.start_patch("rally.score_track", return_value={"p_hit": scores})
        rescue = self.start_patch("hit_wrist.rescue_events", return_value=self.events)
        report = self.predict(mode="pose")
        self.assertTrue(np.isnan(rescue.call_args.args[1][1]).all())
        self.assertIs(rescue.call_args.kwargs["network_hit_scores"], scores)
        self.assertEqual(extract.call_args.kwargs["expected_video_sha256"], digest(self.video))
        self.assertNotIn("extra_boost", self.rally_detect.call_args.kwargs)
        self.assertEqual(report["wrist_pose"], pose["metadata"])

    def test_pose_mode_rejects_mixed_peak_clock_before_tracking(self):
        with self.assertRaisesRegex(ValueError, "visual source-frame"):
            self.predict(mode="pose", timing="peak")
        self.shuttle.assert_not_called()

    def test_legacy_peak_dispatch(self):
        np.savez(self.model, version=1)
        report = self.predict(timing="peak")
        self.legacy_detect.assert_called_once()
        self.rally_load.assert_not_called()
        self.rally_detect.assert_not_called()
        self.assertEqual(report["contact_model_family"], "ContactTCN")

    def test_legacy_visual_uses_matching_calibration(self):
        np.savez(self.model, version=1)
        calibration = self.root / "calibration.json"
        calibration.write_text(json.dumps(dict(model_sha256=digest(self.model), offset_s=-0.033)))
        self.start_patch("DEFAULT_CALIBRATION", new=calibration)
        apply = self.start_patch("apply", return_value=self.events)
        report = self.predict()
        self.assertEqual(apply.call_args.args[-1], -0.033)
        self.assertEqual(report["timing_offset_s"], -0.033)

    def test_legacy_rejects_heatmap_mode_before_running_tracker(self):
        np.savez(self.model, version=1)
        with self.assertRaisesRegex(ValueError, "require a RallyHitNet"):
            self.predict(mode="heatmap")
        self.shuttle.assert_not_called()

    def test_output_cannot_replace_cue_metadata(self):
        self.output = self.cache / "player_swing_cues.json"
        self.output.write_text("original metadata")
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.predict()
        self.assertEqual(self.output.read_text(), "original metadata")

    def test_cache_change_preserves_previous_output(self):
        self.output.write_text("previous result")
        self.track.write_bytes(b"replacement cache from concurrent run")
        with self.assertRaisesRegex(ValueError, "Shuttle cache changed"):
            self.predict()
        self.assertEqual(self.output.read_text(), "previous result")
        self.rally_detect.assert_not_called()

    def test_heatmap_hash_is_checked_before_consumption(self):
        enhance = self.start_patch("multimodal.enhance_shuttle_from_heatmaps")
        self.heatmaps.write_bytes(b"replacement heatmaps")
        with self.assertRaisesRegex(ValueError, "Heatmap cache changed"):
            self.predict(mode="heatmap")
        enhance.assert_not_called()

    def test_multimodal_passes_reach_and_excludes_cutaway_events(self):
        self.make_cues(main_view=np.array([True, True, True, False, True]))
        report = self.predict(mode="multimodal")
        self.assertIn("reach", self.rally_detect.call_args.kwargs)
        self.assertEqual(report["event_count"], 0)
        self.assertEqual(report["excluded_camera_frames"], 1)
        self.assertEqual(report["heatmap_sha256"], digest(self.heatmaps))
        self.assertEqual(report["player_cues_sha256"], digest(self.cache / "player_swing_cues.npz"))

    def test_wrong_video_cue_cache_is_rejected(self):
        self.make_cues(video_sha="another video")
        with self.assertRaisesRegex(ValueError, "Player cue cache changed"):
            self.predict(mode="multimodal")

    def test_wrong_source_frame_count_is_rejected(self):
        self.meta["frames"] = 6
        with self.assertRaisesRegex(ValueError, "source frame count"):
            self.predict()


if __name__ == "__main__":
    unittest.main()
