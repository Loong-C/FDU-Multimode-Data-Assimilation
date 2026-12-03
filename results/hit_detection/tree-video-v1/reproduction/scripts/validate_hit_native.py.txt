"""Synthetic native-clock and freeze checks. No detector or real match is used."""

import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from scripts import evaluate_hit_native as native
from scripts.stage7_fetch_tracknet import digest


def clip_at(times, *, points=(), intervals=(), uncertain=()):
    return dict(
        id="fixture",
        video="fixture.avi",
        decoded_frames=len(times),
        fps=25,
        contacts=[dict(frame=f) for f in points],
        interval_only_contacts=[dict(range_inclusive=list(r)) for r in intervals],
        uncertain_contacts=[dict(range_inclusive=list(r)) for r in uncertain],
    )


def predictions(times, frames):
    return dict(
        source_frames=len(times),
        fps=25,
        frame_index_origin=0,
        events=[dict(frame=f, time_s=float(times[f])) for f in frames],
    )


class NativeScoreTests(unittest.TestCase):
    def test_irregular_pts_and_closed_tolerances(self):
        times = np.array([0, 0.004, 0.100, 0.150, 0.23, 0.51])
        clip = clip_at(times, points=(1, 4))
        scored = native.score_clip(clip, predictions(times, [2, 3]), times)["scores"]
        self.assertEqual((scored["100ms"]["tp"], scored["50ms"]["tp"]), (2, 0))
        self.assertEqual(scored["100ms"]["point_matches"][0]["detected_frame"], 2)
        closed = native.score_clip(clip_at(times, points=(2,)), predictions(times, [3]), times)
        self.assertEqual(closed["scores"]["50ms"]["tp"], 1)

    def test_missing_interval_counts_even_when_point_f1_is_perfect(self):
        times = np.arange(30) / 25
        clip = clip_at(times, points=(5,), intervals=((15, 17),))
        scored = native.score_clip(clip, predictions(times, [5]), times)
        summary = native.aggregate([scored])["100ms"]
        self.assertEqual(summary["point_timing"]["f1"], 1)
        self.assertEqual(summary["interval_only"], dict(found=0, missed=1, total=1))
        self.assertEqual(summary["all_confirmed"]["fn"], 1)
        self.assertEqual(summary["all_confirmed"]["f1"], 2 / 3)
        self.assertEqual(summary["exact_clips"], 0)

    def test_interval_competition_and_uncertain_fp(self):
        times = np.arange(100) / 50
        # Greedily giving the first interval f15 would needlessly miss the second.
        clip = clip_at(times, points=(2,), intervals=((13, 14), (16, 17)), uncertain=((30, 32),))
        scored = native.score_clip(clip, predictions(times, [2, 10, 15, 32]), times)
        result = scored["scores"]["100ms"]
        self.assertEqual([m["detected_frame"] for m in result["interval_matches"]], [10, 15])
        self.assertEqual(result["extra_detected_frames"], [32])
        self.assertEqual(result["all_confirmed"]["fp"], 1)
        observed = scored["reviewed_windows"]["uncertain_contacts"][0]
        self.assertEqual(observed["false_positive_frames"]["100ms"], [32])

    def test_no_duplicate_credit_between_point_and_interval_or_two_intervals(self):
        times = np.arange(20) / 25
        clip = clip_at(times, points=(3,), intervals=((5, 5), (7, 7)))
        result = native.score_clip(clip, predictions(times, [4, 6]), times)["scores"]["100ms"]
        self.assertEqual(
            (result["tp"], result["interval_only_found"], result["interval_only_missed"]), (1, 1, 1)
        )
        self.assertFalse(result["all_confirmed"]["exact"])

    def test_wrong_native_prediction_and_negative_frame_rejected(self):
        times = np.arange(20) / 25
        clip = clip_at(times, points=(3,))
        pred = predictions(times, [3])
        pred["events"][0]["time_s"] += 0.001
        with self.assertRaisesRegex(ValueError, "native source clock"):
            native.score_clip(clip, pred, times)
        with self.assertRaisesRegex(ValueError, "zero-based"):
            native.score_clip(clip_at(times, points=(-1,)), predictions(times, []), times)

    def test_frozen_manifest_model_video_and_fps_before_prediction(self):
        with TemporaryDirectory() as work:
            directory = Path(work)
            video, manifest, model = (directory / s for s in ("fixture.avi", "manifest.json", "model.npz"))
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (32, 24))
            self.assertTrue(writer.isOpened())
            for i in range(12):
                writer.write(np.full((24, 32, 3), 15 * i, np.uint8))
            writer.release()
            model.write_bytes(b"fixed fake model")
            times = np.arange(12) / 25
            reference = dict(clip_at(times, points=(4,)), video=str(video), video_sha256=digest(video))
            manifest.write_text(json.dumps(dict(clips=[reference])), encoding="utf-8")
            args = Namespace(
                manifest=manifest,
                model=model,
                mode="pose",
                output=directory / "report.json",
                cache_root=directory / "cache",
                device="cpu",
                expect_code_sha256=None,
                expect_model_sha256=digest(model),
                expect_manifest_sha256=digest(manifest),
            )
            metadata = dict(
                predictions(times, [4]),
                video_sha256=digest(video),
                temporal_model_sha256=digest(model),
                mode="pose",
                timing="visual",
            )
            with patch.object(native, "predict_video", return_value=metadata) as detector, patch.object(
                native, "read_clock", return_value=times
            ):
                report = native.evaluate(args)
                self.assertTrue(report["summary"]["100ms"]["all_confirmed"]["exact"])
                self.assertEqual(json.loads(args.output.read_bytes()), report)
                self.assertEqual(detector.call_count, 1)
                for field in ("expect_model_sha256", "expect_manifest_sha256", "expect_code_sha256"):
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        native.evaluate(Namespace(**(vars(args) | {field: "0" * 64})))
                for overwrite, message in ((dict(fps=30), "FPS"), (dict(video_sha256="0" * 64), "video")):
                    manifest.write_text(json.dumps(dict(clips=[reference | overwrite])), encoding="utf-8")
                    args.expect_manifest_sha256 = digest(manifest)
                    with self.assertRaisesRegex(ValueError, message):
                        native.evaluate(args)
                self.assertEqual(detector.call_count, 1)


class NativeFusionFreezeTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.video = self.root / 'source.avi'
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*'MJPG'), 25, (32, 24))
        self.assertTrue(writer.isOpened())
        for i in range(12): writer.write(np.full((24, 32, 3), 10*i, np.uint8))
        writer.release()
        self.base = self.root / 'base.npz'; self.base.write_bytes(b'base fixture')
        self.fusion = self.root / 'fusion.npz'; self.fusion.write_bytes(b'fusion fixture')
        self.clock = np.arange(12)/25
        self.reference = dict(clip_at(self.clock, points=(4,)), video=str(self.video), video_sha256=digest(self.video))
        self.manifest = self.root / 'references.json'
        self.manifest.write_text(json.dumps(dict(clips=[self.reference])), encoding='utf-8')
        self.args = Namespace(manifest=self.manifest, model=self.base, mode='pose', output=self.root/'scores.json',
            cache_root=self.root/'cache', device='cpu', expect_code_sha256=None,
            expect_model_sha256=digest(self.base), expect_manifest_sha256=digest(self.manifest),
            fusion_model=self.fusion, expect_fusion_model_sha256=digest(self.fusion))
        self.prediction = dict(predictions(self.clock, [4]), video_sha256=digest(self.video),
            temporal_model_sha256=digest(self.base), mode='pose', timing='visual',
            trajectory_fusion=dict(model_sha256=digest(self.fusion), base_model_sha256=digest(self.base)))

    def test_fusion_and_arm_bindings_dispatched_and_recorded(self):
        for name, key in [('fusion', 'trajectory_fusion'), ('arm', 'arm_fusion')]:
            args = Namespace(**(vars(self.args) | dict(fusion_model=None, expect_fusion_model_sha256=None)
                | {name+'_model': self.fusion, 'expect_'+name+'_model_sha256': digest(self.fusion)}))
            prediction = dict(self.prediction); prediction[key] = prediction.pop('trajectory_fusion')
            with patch.object(native, 'predict_video', return_value=prediction) as detector, \
                 patch.object(native, 'read_clock', return_value=self.clock):
                report = native.evaluate(args)
            self.assertEqual(detector.call_args.kwargs[name+'_model_path'], self.fusion)
            self.assertEqual(report['freeze'][name+'_model_sha256'], digest(self.fusion))
            self.assertTrue(report['summary']['100ms']['all_confirmed']['exact'])
            self.assertEqual(report, json.loads(args.output.read_bytes()))

    def test_bad_hash_or_orphan_hash_or_wrong_mode_rejected_before_prediction(self):
        protected = self.root/'fusion.json'; protected.write_bytes(b'protected weights')
        cases = [dict(expect_fusion_model_sha256=None), dict(fusion_model=None),
                 dict(expect_fusion_model_sha256='0'*64), dict(mode='track'),
                 dict(arm_model=self.fusion, expect_arm_model_sha256=digest(self.fusion)),
                 dict(output=protected, fusion_model=protected, expect_fusion_model_sha256=digest(protected))]
        with patch.object(native, 'predict_video') as detector:
            for changes in cases:
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    native.evaluate(Namespace(**(vars(self.args) | changes)))
            detector.assert_not_called()

    def test_prediction_binding_must_match_and_mutation_cannot_publish_report(self):
        for binding in ({}, dict(model_sha256='0'*64, base_model_sha256=digest(self.base)),
                        dict(model_sha256=digest(self.fusion), base_model_sha256='0'*64)):
            with patch.object(native, 'predict_video', return_value=dict(self.prediction, trajectory_fusion=binding)), \
                 patch.object(native, 'read_clock', return_value=self.clock):
                with self.assertRaisesRegex(ValueError, 'provenance'): native.evaluate(self.args)
            self.assertFalse(self.args.output.exists())
        def mutate(*args, **kwargs):
            self.fusion.write_bytes(b'changed during prediction')
            return self.prediction
        with patch.object(native, 'predict_video', side_effect=mutate), patch.object(native, 'read_clock', return_value=self.clock):
            with self.assertRaisesRegex(ValueError, 'changed during'): native.evaluate(self.args)
        self.assertFalse(self.args.output.exists())

    def tree_fixture(self):
        tree=self.root/'trees.npz';tree.write_bytes(b'tree fixture')
        args=Namespace(**(vars(self.args)|dict(tree_model=tree,expect_tree_model_sha256=digest(tree))))
        prediction=dict(self.prediction,event_trees=dict(model_sha256=digest(tree),
            base_model_sha256=digest(self.base),fusion_model_sha256=digest(self.fusion)))
        return tree,args,prediction

    def test_tree_and_bound_fusion_dispatched_and_recorded(self):
        tree,args,prediction=self.tree_fixture()
        with patch.object(native,'predict_video',return_value=prediction) as detector, \
             patch.object(native,'read_clock',return_value=self.clock):
            report=native.evaluate(args)
        self.assertEqual(detector.call_args.kwargs['tree_model_path'],tree)
        self.assertEqual(detector.call_args.kwargs['fusion_model_path'],self.fusion)
        self.assertEqual(report['freeze']['tree_model_sha256'],digest(tree))
        self.assertTrue(report['summary']['100ms']['all_confirmed']['exact'])

    def test_tree_requires_fusion_hash_pair_and_protects_output(self):
        tree,args,prediction=self.tree_fixture()
        protected=self.root/'trees.json';protected.write_bytes(tree.read_bytes())
        cases=[dict(fusion_model=None,expect_fusion_model_sha256=None),dict(tree_model=None),
               dict(expect_tree_model_sha256=None),dict(expect_tree_model_sha256='0'*64),
               dict(output=protected,tree_model=protected)]
        with patch.object(native,'predict_video') as detector:
            for changes in cases:
                with self.subTest(changes=changes),self.assertRaises(ValueError):native.evaluate(Namespace(**(vars(args)|changes)))
            detector.assert_not_called()
        wrong=dict(prediction,event_trees=prediction['event_trees']|dict(fusion_model_sha256='0'*64))
        with patch.object(native,'predict_video',return_value=wrong),patch.object(native,'read_clock',return_value=self.clock):
            with self.assertRaisesRegex(ValueError,'fusion binding'):native.evaluate(args)
        self.assertFalse(args.output.exists())

    def test_tree_mutation_during_prediction_cannot_publish(self):
        tree,args,prediction=self.tree_fixture()
        def mutate(*a,**kw):
            tree.write_bytes(b'changed tree');return prediction
        with patch.object(native,'predict_video',side_effect=mutate),patch.object(native,'read_clock',return_value=self.clock):
            with self.assertRaisesRegex(ValueError,'changed during'):native.evaluate(args)
        self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main()
