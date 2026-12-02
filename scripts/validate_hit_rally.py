"""Regression tests for native-clock contact inference and variable-length training."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from badminton.hit_rally_model import RallyHitNet, _masked_group_norm, align_visual_contacts
from badminton import hit_rally_model as rally_module
from scripts.train_hit_rally import augment_raw_domain, pad_missing_context
from scripts.train_hit_raw_adaptation import encode_record


class RallyHitTest(unittest.TestCase):
    def test_long_serve_augmentation_preserves_other_random_draws(self):
        clock = np.arange(100) / 30.
        record = dict(id="synthetic", match="train", image_size=(1280, 720), times_s=clock,
                      xy_px=np.column_stack((300. + 100. * clock, 400. - 50. * clock)),
                      hits_s=np.array([.6, 1.6, 2.6]), bounces_s=np.array([3.]))
        changed = 0
        for seed in range(40):
            base_rng = np.random.default_rng(seed)
            long_rng = np.random.default_rng(seed)
            baseline = augment_raw_domain(record, base_rng)
            extended = augment_raw_domain(record, long_rng, max_serve_delay_s=1.,
                                          long_serve_delay_probability=.5)
            self.assertEqual(base_rng.bit_generator.state, long_rng.bit_generator.state)
            np.testing.assert_array_equal(baseline["times_s"], extended["times_s"])
            np.testing.assert_array_equal(baseline["hits_s"], extended["hits_s"])
            later = baseline["times_s"] > baseline["hits_s"][0] + 1.
            np.testing.assert_array_equal(baseline["xy_px"][later], extended["xy_px"][later])
            changed += not np.array_equal(baseline["xy_px"], extended["xy_px"], equal_nan=True)
        self.assertGreater(changed, 0)

    def test_saved_pre_serve_window_reaches_scoring(self):
        legacy = rally_module.load_model()
        self.assertEqual(legacy["pre_serve_window_s"], .5)
        with np.load(rally_module.DEFAULT_MODEL, allow_pickle=False) as source:
            payload = {key: source[key] for key in source.files}
        payload["pre_serve_window_s"] = 1.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wide.npz"
            np.savez_compressed(path, **payload)
            restored = rally_module.load_model(path)
        self.assertEqual(restored["pre_serve_window_s"], 1.)
        with patch.object(rally_module, "macro_runs", return_value=iter(())) as macro:
            rally_module.score_track(np.arange(3) / 30., np.ones((3, 2)), (1280, 720), restored)
        self.assertEqual(macro.call_args.kwargs["pre_serve_window_s"], 1.)

    def test_raw_adaptation_inherits_extended_candidates(self):
        clock = np.arange(60) / 30.
        xy = np.column_stack((np.linspace(400., 600., 60), np.linspace(400., 200., 60)))
        xy[:30] = np.nan
        record = dict(times_s=clock, xy_px=xy, image_size=(1280, 720),
                      hits_s=np.array([.3]), bounces_s=np.array([]))
        norm = dict(center=np.zeros(104), scale=np.ones(104), pre_serve_window_s=.5)
        short, _ = encode_record(record, norm)
        norm["pre_serve_window_s"] = 1.
        wide, _ = encode_record(record, norm)
        self.assertEqual(len(wide[0][0]) - len(short[0][0]), 15)

    def test_batch_padding_does_not_change_valid_predictions(self):
        torch.manual_seed(23)
        torch.set_num_threads(2)
        net = RallyHitNet().eval()
        short = torch.randn(1, 17, 210)
        batch = torch.zeros(2, 51, 210)
        batch[0, :17] = short[0]
        batch[1] = torch.randn(51, 210)
        with torch.inference_mode():
            alone = net(short, torch.tensor([17]))[0]
            padded = net(batch, torch.tensor([17, 51]))[0, :17]
        torch.testing.assert_close(alone, padded, atol=2e-6, rtol=2e-5)

    def test_masked_normalization_matches_standard_forward_and_gradients(self):
        torch.manual_seed(12)
        norm = torch.nn.GroupNorm(2, 8).double()
        short = torch.randn(1, 8, 7, dtype=torch.float64, requires_grad=True)
        padded = torch.randn(2, 8, 13, dtype=torch.float64)
        padded[0, :, :7] = short.detach()[0]
        padded.requires_grad_()
        mask = (torch.arange(13)[None, None, :] < torch.tensor([7, 13])[:, None, None]).double()
        weights = torch.randn_like(short)
        expected = norm(short)
        (expected * weights).sum().backward()
        expected_weight_grad = norm.weight.grad.clone()
        expected_bias_grad = norm.bias.grad.clone()
        norm.zero_grad(set_to_none=True)
        actual = _masked_group_norm(padded, mask, norm)[0:1, :, :7]
        (actual * weights).sum().backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(padded.grad[0:1, :, :7], short.grad)
        torch.testing.assert_close(norm.weight.grad, expected_weight_grad)
        torch.testing.assert_close(norm.bias.grad, expected_bias_grad)
        self.assertEqual(int(torch.count_nonzero(padded.grad[0, :, 7:])), 0)
        self.assertEqual(int(torch.count_nonzero(padded.grad[1])), 0)

    def test_batch_padding_preserves_model_gradients(self):
        torch.manual_seed(29)
        torch.set_num_threads(2)
        # Evaluation mode disables dropout while retaining autograd. GroupNorm
        # uses the same statistics in training and evaluation modes.
        net = RallyHitNet().eval()
        short = torch.randn(1, 17, 210, requires_grad=True)
        batch = torch.randn(2, 51, 210)
        batch[0, :17] = short.detach()[0]
        batch.requires_grad_()
        weights = torch.randn(1, 17, 5)
        (net(short, torch.tensor([17])) * weights).sum().backward()
        expected = {name: param.grad.clone() for name, param in net.named_parameters()}
        net.zero_grad(set_to_none=True)
        (net(batch, torch.tensor([17, 51]))[0:1, :17] * weights).sum().backward()
        for name, param in net.named_parameters():
            with self.subTest(parameter=name):
                torch.testing.assert_close(param.grad, expected[name], atol=5e-6, rtol=5e-5)
        torch.testing.assert_close(batch.grad[0:1, :17], short.grad, atol=5e-6, rtol=5e-5)
        self.assertEqual(int(torch.count_nonzero(batch.grad[0, 17:])), 0)
        self.assertEqual(int(torch.count_nonzero(batch.grad[1])), 0)

    def test_missing_context_keeps_tracks_and_targets_aligned(self):
        clock = 17. + np.r_[0., np.cumsum([.031, .033, .039, .031])]
        xy = np.arange(10, dtype=float).reshape(5, 2)
        record = dict(times_s=clock, xy_px=xy, hits_s=clock[[1, 3]], bounces_s=clock[[4]])
        padded = pad_missing_context(record, before_s=.10, after_s=.06)
        before = int(round(.10 / np.median(np.diff(clock))))
        after = int(round(.06 / np.median(np.diff(clock))))
        shift = padded["times_s"][before] - clock[0]
        np.testing.assert_array_equal(padded["xy_px"][before:before + len(clock)], xy)
        self.assertTrue(np.isnan(padded["xy_px"][:before]).all())
        self.assertTrue(np.isnan(padded["xy_px"][-after:]).all())
        np.testing.assert_allclose(padded["times_s"][before:before + len(clock)] - shift, clock)
        np.testing.assert_allclose(padded["hits_s"] - shift, record["hits_s"])
        np.testing.assert_allclose(padded["bounces_s"] - shift, record["bounces_s"])
        self.assertTrue(np.all(np.diff(padded["times_s"]) > 0))
        unchanged = pad_missing_context(record, before_s=0., after_s=0.)
        for key in record:
            np.testing.assert_array_equal(unchanged[key], record[key])

    def test_hidden_contact_uses_reachable_player(self):
        clock = np.arange(12) / 25
        seen = np.zeros(12, dtype=bool)
        swings = np.zeros((12, 2))
        swings[3, 0] = 5
        swings[6, 1] = 2
        reach = np.tile([.1, .8], (12, 1))
        events = [dict(frame=5, time_s=clock[5], score=.8)]
        aligned = align_visual_contacts(clock, seen, events, swing_z=swings, reach=reach)
        self.assertEqual(aligned[0]["frame"], 6)
        self.assertEqual(aligned[0]["peak_frame"], 5)
        reach[:] = .5
        ambiguous = align_visual_contacts(clock, seen, events, swing_z=swings, reach=reach)
        self.assertEqual(ambiguous[0]["frame"], 5)

    def test_visible_contact_moves_one_source_frame(self):
        for fps in (25, 29.97, 30, 60):
            clock = 17 + np.arange(12) / fps
            events = [dict(frame=5, time_s=clock[5], score=.8)]
            aligned = align_visual_contacts(clock, np.ones(12, dtype=bool), events)
            self.assertEqual(aligned[0]["frame"], 4)
            self.assertEqual(aligned[0]["time_s"], clock[4])


if __name__ == "__main__":
    unittest.main()
