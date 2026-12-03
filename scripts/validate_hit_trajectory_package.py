"""Portable calibrated models must preserve predictions and reject bad inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import torch
from badminton import hit_trajectory_package as package, hit_trajectory_fusion as fusion, hit_video


class TrajectoryPackageTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(); self.addCleanup(folder.cleanup)
        self.root = Path(folder.name); self.path = self.root / 'fusion.npz'
        self.base = 'a' * 64; self.plan = 'b' * 64

    def export(self, mode='trajectory_arm', **kwargs):
        nets = [fusion.TrajectoryFusion(mode).eval(), fusion.TrajectoryFusion(mode).eval()]
        with torch.no_grad():
            nets[0].trajectory[-1].bias.fill_(.4)
            nets[1].trajectory[-1].bias.fill_(-.1)
        options = dict(strength=1., score_cutoff=.8, base_sha256=self.base,
                       training_plan_sha256=self.plan, training_epoch=50)
        package.save_model(self.path, nets, **dict(options, **kwargs))
        return nets

    def test_all_modes_preserve_weights_outputs_and_selected_cutoff(self):
        rng = np.random.default_rng(62)
        x = torch.from_numpy(rng.normal(size=(23, fusion.INPUT_WIDTH)).astype(np.float32))
        pose = torch.from_numpy(rng.normal(size=(23, fusion.POSE_WIDTH)).astype(np.float32))
        gate = torch.arange(23) % 3 == 0
        for mode in fusion.MODES:
            nets = self.export(mode)
            model = package.load_model(self.path, expected_base_sha256=self.base)
            self.assertEqual((model['strength'], model['score_cutoff'], model['training_epoch']), (1., .8, 50))
            self.assertEqual(model['training_plan_sha256'], self.plan)
            for expected, actual in zip(nets, model['networks']):
                self.assertFalse(actual.training)
                for key, value in expected.state_dict().items():
                    self.assertTrue(torch.equal(value, actual.state_dict()[key]))
                self.assertTrue(torch.equal(expected(x, pose, gate), actual(x, pose, gate)))

    def test_base_binding_and_invalid_export_metadata(self):
        self.export()
        for base in ('c' * 64, 'bad'):
            with self.assertRaises(ValueError): package.load_model(self.path, expected_base_sha256=base)
        for options in (dict(score_cutoff=0), dict(score_cutoff=np.nan), dict(strength=2.),
                        dict(training_epoch=True), dict(training_epoch=-1), dict(training_plan_sha256='bad')):
            with self.assertRaises(ValueError): self.export(**options)

    def test_malformed_metadata_and_weights_rejected(self):
        self.export()
        with np.load(self.path, allow_pickle=False) as z: original = dict(z)
        mutations = dict(version=9, kind='wrong', fusion_version='other', context_version='other',
                         motion_version='other', ensemble_size=17, score_cutoff=1., strength=np.inf,
                         mode='bad', training_plan_sha256='bad', training_epoch=-1)
        mutations.update({'m0_trajectory.0.weight': np.full_like(original['m0_trajectory.0.weight'], np.nan)})
        for key, value in mutations.items():
            with self.subTest(field=key):
                np.savez(self.root / 'bad.npz', **dict(original, **{key: value}))
                with self.assertRaises(ValueError): package.load_model(self.root / 'bad.npz', expected_base_sha256=self.base)
        for key, value in [('score_cutoff', [.8]), ('score_cutoff', 1), ('ensemble_size', True),
                           ('m0_trajectory.0.weight', original['m0_trajectory.0.weight'][:-1]),
                           ('m0_trajectory.0.weight', original['m0_trajectory.0.weight'].astype(np.float64)),
                           ('m1_arm.0.weight', None)]:
            damaged = dict(original)
            if value is None: del damaged[key]
            else: damaged[key] = value
            np.savez(self.root / 'bad.npz', **damaged)
            with self.assertRaises(ValueError): package.load_model(self.root / 'bad.npz', expected_base_sha256=self.base)

    def test_video_guards_reject_before_tracker(self):
        with patch.object(hit_video, 'detect_shuttle') as tracker:
            common = dict(cache_dir=self.root / 'cache', fusion_model_path=self.path)
            for options in (dict(), dict(mode='pose', timing='peak'),
                            dict(mode='pose', arm_model_path=self.root / 'arm.npz')):
                with self.assertRaises(ValueError):
                    hit_video.predict_video(self.root / 'source.mp4', self.root / 'out.json', **common, **options)
            with self.assertRaisesRegex(ValueError, 'distinct'):
                hit_video.predict_video(self.root / 'source.mp4', self.root / 'model.json', mode='pose',
                                        cache_dir=self.root / 'cache', fusion_model_path=self.root / 'model.json')
            tracker.assert_not_called()

    def test_decoder_uses_selected_cutoff_and_preserves_source_clock_across_cuts(self):
        times = np.arange(12) / 25
        view = np.array([True] * 5 + [False] * 2 + [True] * 5)
        xy = np.ones((12, 2)); pose = dict(times=times, xy=xy, quality=xy, height=xy)
        preds = {key: np.ones(12, dtype=bool if key in ('eligible', 'clean_seen') else float)
                 for key in package.PRED_KEYS}
        scores = np.zeros(12); scores[[2, 9]] = .7
        model = dict(networks=[], strength=1., score_cutoff=.65)
        base = dict(score_cutoff=.8, separation_s=.22, offset_gain=0)
        with patch.object(package, 'video_features', return_value=(preds, None, None, None, None)), \
             patch.object(fusion, 'calibrated_scores', return_value=(scores, preds)) as calibrated, \
             patch.object(package.hit_wrist, 'rescue_events', side_effect=lambda t, raw, v, p, e, **kw: e):
            events = package.video_contacts(times, xy, xy, (640, 360), view, pose, base, model)
        self.assertEqual([e['frame'] for e in events], [1, 8])
        self.assertEqual([e['peak_frame'] for e in events], [2, 9])
        for e in events:
            self.assertEqual(e['time_s'], times[e['frame']])
            self.assertEqual(e['peak_time_s'], times[e['peak_frame']])
        calibrated.assert_called_once()
        self.assertEqual(base['score_cutoff'], .8)


if __name__ == '__main__': unittest.main()
