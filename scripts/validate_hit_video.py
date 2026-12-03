"""Regression checks for model dispatch and verified raw-video cache consumption."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import cv2
import torch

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

    def make_cues(self, *, video_sha=None, main_view=None, flight_rejected=()):
        main_view = np.ones(5, dtype=bool) if main_view is None else main_view
        np.savez(self.cache / "player_swing_cues.npz", main_view=main_view,
                 image_size=np.array([640, 360]), swing_z=np.ones((5, 2)))
        (self.cache / "player_swing_cues.json").write_text(
            json.dumps(dict(version=hit_video.multimodal.CUE_CACHE_VERSION,
                            video_sha256=video_sha or digest(self.video),
                            player_cues_sha256=digest(self.cache / "player_swing_cues.npz"))), encoding="utf-8")
        self.start_patch("multimodal.extract_player_and_swing_cues", return_value={})
        enhanced = self.xy.copy()
        enhanced[np.asarray(flight_rejected, dtype=int)] = np.nan
        self.start_patch("multimodal.enhance_shuttle_from_heatmaps",
                         return_value=(enhanced, np.ones(5), np.zeros(5, dtype=bool),
                                       dict(enabled=True, rule_version="fixture", rejected_frames=list(flight_rejected), evidence=[])))
        self.start_patch("multimodal.reach_and_swing_alignment",
                         return_value=(np.ones((5, 2)), np.zeros(5)))

    def test_version_three_visual_dispatch_preserves_scope_and_clock(self):
        np.savez(self.model, version=3, norm_scope="frame")
        self.make_cues()
        report = self.predict(mode="heatmap")
        self.legacy_load.assert_not_called()
        self.rally_load.assert_called_once()
        self.assertEqual((report["temporal_model_version"], report["norm_scope"]), (3, "frame"))
        self.assertEqual(report["events"], self.events)

    def test_native_visual_dispatch_preserves_decoded_timestamps(self):
        report = self.predict()
        self.assertEqual((report["temporal_model_version"], report["norm_scope"]), (2, "temporal"))
        self.legacy_load.assert_not_called()
        self.legacy_detect.assert_not_called()
        self.assertEqual(report["contact_model_family"], "RallyHitNet")
        self.assertEqual(report["events"][0]["time_s"], self.times[2])
        self.assertIs(self.rally_detect.call_args.args[0], self.times)
        self.assertEqual(self.rally_detect.call_args.kwargs["timing"], "visual")
        self.assertNotIn("timing_offset_s", report)
        self.assertEqual(json.loads(self.output.read_text())["events"], self.events)

    def test_pose_mode_supplies_clean_unfilled_track_and_model_scores(self):
        self.make_cues(flight_rejected=[3])
        self.xy[1] = np.nan
        pose = dict(metadata={"pose_sha256": "fixture"}, times=self.times, xy=np.zeros((5, 2, 6, 2)),
                    quality=np.zeros((5, 2, 6)), height=np.zeros((5, 2)))
        extract = self.start_patch("hit_wrist.extract_wrist_pose", return_value=pose)
        scores = np.array([.0, .1, .9, .1, .0])
        self.start_patch("rally.score_track", return_value={"p_hit": scores})
        rescue = self.start_patch("hit_wrist.rescue_events", return_value=self.events)
        report = self.predict(mode="pose")
        self.assertTrue(np.isnan(rescue.call_args.args[1][1]).all())
        self.assertTrue(np.isnan(rescue.call_args.args[1][3]).all())
        self.assertTrue(np.isfinite(self.xy[3]).all())
        self.assertEqual(report["stationary_flight_filter"]["rejected_frames"], [3])
        self.assertIs(rescue.call_args.kwargs["network_hit_scores"], scores)
        self.assertEqual(extract.call_args.kwargs["expected_video_sha256"], digest(self.video))
        self.assertNotIn("extra_boost", self.rally_detect.call_args.kwargs)
        self.assertEqual(report["wrist_pose"], pose["metadata"])

    def test_pose_mode_rejects_mixed_peak_clock_before_tracking(self):
        with self.assertRaisesRegex(ValueError, "visual source-frame"):
            self.predict(mode="pose", timing="peak")
        self.shuttle.assert_not_called()

    def test_trajectory_package_dispatch_and_provenance(self):
        self.make_cues()
        pose = dict(metadata={'pose_sha256': 'fixture'}, times=self.times)
        self.start_patch('hit_wrist.extract_wrist_pose', return_value=pose)
        selected = dict(networks=[None, None], mode='trajectory_arm', strength=1., score_cutoff=.65,
                        training_epoch=33, training_plan_sha256='b' * 64,
                        **hit_video.hit_trajectory_package.FEATURE_VERSIONS)
        path = self.root / 'fusion.npz'; path.write_bytes(b'package fixture')
        loader = self.start_patch('hit_trajectory_package.load_model', return_value=selected)
        contacts = self.start_patch('hit_trajectory_package.video_contacts', return_value=self.events)
        report = self.predict(mode='pose', fusion_model_path=path, device='cpu')
        loader.assert_called_once_with(path, expected_base_sha256=digest(self.model), device='cpu')
        self.assertIs(contacts.call_args.args[-1], selected)
        self.assertIs(contacts.call_args.args[-3], pose)
        self.assertEqual(report['events'], self.events)
        self.assertEqual(report['trajectory_fusion']['score_cutoff'], .65)
        self.assertEqual(report['trajectory_fusion']['model_sha256'], digest(path))
        self.assertEqual(report['trajectory_fusion']['base_model_sha256'], digest(self.model))
        self.assertEqual(report['trajectory_fusion']['ensemble_size'], 2)
        self.assertNotIn('arm_fusion', report)

    def test_trajectory_package_loading_failure_precedes_tracking(self):
        path = self.root / 'fusion.npz'; path.write_bytes(b'package fixture')
        self.start_patch('hit_trajectory_package.load_model', side_effect=ValueError('different base'))
        with self.assertRaisesRegex(ValueError, 'different base'):
            self.predict(mode='pose', fusion_model_path=path)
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
        self.rally_detect.return_value = [dict(frame=1, peak_frame=2, time_s=.04, peak_time_s=.081, score=.9)]
        report = self.predict(mode="multimodal")
        self.assertIn("reach", self.rally_detect.call_args.kwargs)
        self.assertEqual(len(self.rally_detect.call_args.kwargs["reach"]), 3)
        self.assertEqual(report["event_count"], 1)
        self.assertEqual(report["excluded_camera_frames"], 1)
        self.assertEqual(report["heatmap_sha256"], digest(self.heatmaps))
        self.assertEqual(report["player_cues_sha256"], digest(self.cache / "player_swing_cues.npz"))

    def test_pose_duplicates_and_multimodal_nms_never_cross_cut(self):
        n = 24
        t = np.arange(n) / 25
        xy = np.column_stack((np.arange(n), np.arange(n)))
        view = np.ones(n, bool)
        view[10:13] = False
        cues = dict(main_view=view, swing_z=xy.copy())
        pose = dict(times=t, xy=np.zeros((n, 2, 6, 2)), quality=np.zeros((n, 2, 6)), height=np.zeros((n, 2)))
        self.start_patch("multimodal.reach_and_swing_alignment", return_value=(xy.copy(), np.arange(n)))
        self.start_patch("rally.score_track", side_effect=lambda local, *args: {"p_hit": local})
        def decode(local, local_xy, size, **kwargs):
            frames = np.rint(local * 25).astype(int)
            np.testing.assert_equal(local_xy[:, 0], frames)
            if "reach" in kwargs:
                for name in ("reach", "swing_z"):
                    np.testing.assert_equal(kwargs[name][:, 0], frames)
                np.testing.assert_equal(kwargs["extra_boost"], frames)
            scores = np.select((frames == 8, frames == 11, frames == 13), (.8, .99, .79), default=0.)
            return hit_video.rally.decode_events(
                local, scores, dict(eligible=np.ones(len(local), bool), offset_s=np.zeros(len(local))),
                separation_s=.24)
        self.rally_detect.side_effect = decode
        def rescue(local, raw, mask, local_pose, events, *, network_hit_scores):
            np.testing.assert_array_equal(local_pose["times"], local)
            np.testing.assert_array_equal(network_hit_scores, local)
            np.testing.assert_array_equal(raw[:, 0], np.rint(local * 25))
            self.assertTrue(mask.all())
            return events
        supplemented = self.start_patch("hit_wrist.rescue_events", side_effect=rescue)
        for arm in (None, pose):
            events = hit_video._main_view_contacts(t, xy, xy, (320, 180), cues, {}, "visual", arm)
            self.assertEqual([e["frame"] for e in events], [8, 13])
            self.assertEqual([e["peak_frame"] for e in events], [8, 13])
            for e in events:
                self.assertEqual((e["time_s"], e["peak_time_s"]), (t[e["frame"]], t[e["peak_frame"]]))
        self.assertEqual(supplemented.call_count, 2)

    def test_proximity_extrapolation_stays_within_one_camera_shot(self):
        n = 18
        t = np.arange(n) / 25
        xy = np.full((n, 2), np.nan)
        xy[13:] = np.column_stack((100 + 2 * np.arange(5), np.full(5, 65)))
        view = np.ones(n, bool)
        view[8:12] = False
        boxes = np.tile([[65, 60, 120, 140], [180, 120, 210, 170]], (n, 1, 1))
        cues = dict(main_view=view, boxes_px=boxes, player_conf=np.ones((n, 2)),
                    swing_z=np.zeros((n, 2)), image_size=[320, 180])
        reach, boost = hit_video.multimodal.reach_and_swing_alignment(t, xy, cues)
        np.testing.assert_equal(reach[:12], 0.)
        np.testing.assert_equal(boost[8:12], -8.)
        self.assertGreater(reach[12, 0], 0.9)

    def test_second_camera_shot_cannot_enable_first_shot_heatmap_recovery(self):
        mm = hit_video.multimodal
        t = np.arange(8) / 25
        view = np.array([True, True, True, False, True, True, True, True])
        raw = np.full((8, 2), np.nan)
        raw[[0, 2, 4, 5, 6, 7]] = [100., 100.]
        heatmaps = np.zeros((8, mm.HM_H, mm.HM_W), dtype=np.float32)
        heatmaps[1, 100, 100] = .40
        with patch.object(mm, "_load_heatmaps", return_value=heatmaps):
            combined, _, recovered = mm.enhance_shuttle_from_heatmaps(
                t, raw, "fixture", (mm.HM_W, mm.HM_H), main_view=view)
        with patch.object(mm, "_load_heatmaps", return_value=heatmaps[:3]):
            first, _, _ = mm.enhance_shuttle_from_heatmaps(t[:3], raw[:3], "fixture", (mm.HM_W, mm.HM_H))
        np.testing.assert_equal(combined[:3], first)
        self.assertFalse(recovered.any())

    def test_wrong_video_cue_cache_is_rejected(self):
        self.make_cues(video_sha="another video")
        with self.assertRaisesRegex(ValueError, "Player cue cache changed"):
            self.predict(mode="multimodal")

    def test_unsealed_swapped_or_truncated_cues_are_recomputed(self):
        video = self.root / "synthetic.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
        self.assertTrue(writer.isOpened())
        for i in range(6):
            writer.write(np.full((48, 64, 3), i*20, np.uint8))
        writer.release()
        def no_people(batch):
            return [dict(boxes=torch.empty(0, 4), labels=torch.empty(0), scores=torch.empty(0)) for _ in batch]
        mm = hit_video.multimodal
        with patch.object(mm, "prepare_weights"), patch.object(mm, "_person_detector",
                return_value=(no_people, torch.device("cpu"))) as detector:
            result = mm.extract_player_and_swing_cues(video, cache_dir=self.cache)
            cue = self.cache / "player_swing_cues.npz"
            sidecar = self.cache / "player_swing_cues.json"
            original = cue.read_bytes()
            metadata = json.loads(sidecar.read_bytes())
            self.assertEqual(metadata["player_cues_sha256"], digest(cue))
            self.assertEqual(mm.read_player_cue_cache(self.cache, digest(video))[1], digest(cue))
            for failure in ("no_digest", "swapped", "truncated"):
                with self.subTest(failure=failure):
                    new_meta = metadata.copy()
                    if failure == "no_digest":
                        del new_meta["player_cues_sha256"]
                    elif failure == "swapped":
                        np.savez_compressed(cue, **(result | {"main_view": ~result["main_view"]}))
                    else:
                        cue.write_bytes(original[:-100])
                        new_meta["player_cues_sha256"] = digest(cue)
                    sidecar.write_text(json.dumps(new_meta), encoding="utf-8")
                    recovered = mm.extract_player_and_swing_cues(video, cache_dir=self.cache)
                    np.testing.assert_equal(recovered["main_view"], result["main_view"])
                    self.assertEqual(json.loads(sidecar.read_bytes())["player_cues_sha256"], digest(cue))
            self.assertEqual(detector.call_count, 4)

    def test_wrong_source_frame_count_is_rejected(self):
        self.meta["frames"] = 6
        with self.assertRaisesRegex(ValueError, "source frame count"):
            self.predict()


if __name__ == "__main__":
    unittest.main()
