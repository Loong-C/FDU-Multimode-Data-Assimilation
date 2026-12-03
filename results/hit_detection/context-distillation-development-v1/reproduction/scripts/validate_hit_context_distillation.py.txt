"""Source-clock isolation and independent gradient checks for soft crop targets."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import hit_context_distillation as distill


class ContextDistillationTests(unittest.TestCase):
    def test_bernoulli_formula_and_gradient(self):
        z = torch.tensor([[[1.2, -.7, 0., 4.], [-2., .5, .1, -.3]]], dtype=torch.float64, requires_grad=True)
        q = torch.tensor([[[1., 0., .3, .8], [.5, .2, .4, .6]]], dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[1., 0.]], dtype=torch.float64)
        loss = distill.distillation_loss(z, q, mask)
        p = 1 / (1 + np.exp(-z.detach().numpy()[0, 0]))
        target = q.detach().numpy()[0, 0]
        terms = []
        for qi, pi in zip(target, p):
            terms.append((qi * np.log(qi / pi) if qi else 0) + ((1-qi)*np.log((1-qi)/(1-pi)) if qi != 1 else 0))
        self.assertAlmostEqual(loss.item(), float(np.mean(terms)), places=12)
        loss.backward()
        np.testing.assert_allclose(z.grad.numpy()[0, 0], (p-target)/4, atol=1e-14)
        self.assertFalse(z.grad[0, 1].any())
        self.assertIsNone(q.grad)

    def test_empty_mask_zero_loss_and_gradient(self):
        z = torch.randn(2, 3, 4, requires_grad=True)
        loss = distill.distillation_loss(z, torch.rand_like(z), torch.zeros(2, 3))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertFalse(z.grad.any())

    def test_padding_and_batch_replication_do_not_change_mean(self):
        z = torch.tensor([[[.3, .4, -.1, .8]]], dtype=torch.float64)
        q = torch.full_like(z, .4)
        base = distill.distillation_loss(z, q, torch.ones(1, 1))
        padded = torch.cat([z, torch.zeros_like(z)], dim=1)
        target = torch.cat([q, torch.ones_like(q)], dim=1)
        self.assertEqual(base, distill.distillation_loss(padded.repeat(3,1,1), target.repeat(3,1,1), torch.tensor([[1.,0.]]).repeat(3,1)))

    def test_invalid_shapes_probabilities_masks_and_nan_rejected(self):
        z = torch.zeros(2, 4)
        for q, m in ((torch.zeros(2,3), torch.ones(2)), (torch.full((2,4), 1.1), torch.ones(2)),
                     (torch.zeros(2,4), torch.tensor([1.,.5])), (torch.full((2,4), float('nan')),torch.ones(2))):
            with self.assertRaises(ValueError):
                distill.distillation_loss(z, q, m)

    def test_only_crop_inputs_but_full_native_clock_targets(self):
        t = np.array([8., 8.03, 8.09, 8.12, 8.17, 8.21, 8.3])
        xy = np.column_stack([np.arange(7), -np.arange(7)]).astype(float)
        seen = []
        def score(clock, points, size, model):
            seen.append((clock.copy(), points.copy()))
            eligible = np.ones(len(clock), bool)
            if len(clock) == 7:
                eligible[3] = False
            return dict(eligible=eligible, **{k: np.full(len(clock), len(clock)/10 + j/100) for j,k in enumerate(distill.HEADS)})
        def runs(clock, points, size, **kwargs):
            yield np.array([0,1,2]), clock[:3], points[:3], points[:3]
        def encode(clock, features, model):
            return np.column_stack([clock, features]).astype(np.float32)
        with patch.object(distill.rally,'score_track',side_effect=score), patch.object(distill.rally,'macro_runs',side_effect=runs), patch.object(distill.rally,'encode_inputs',side_effect=encode):
            [row] = list(distill.encode_teacher_views(t, xy, (20,20), {'pre_serve_window_s':.5}, [(2,6)]))
        np.testing.assert_array_equal(row['source_frames'], [2,3,4])
        np.testing.assert_array_equal(row['times'], t[2:5])
        np.testing.assert_array_equal(row['inputs'], encode(t[2:5], xy[2:5], {}))
        np.testing.assert_array_equal(row['mask'], [1,0,1])
        np.testing.assert_allclose(row['full_targets'][0], [.7,.71,.72,.73])
        np.testing.assert_allclose(row['local_targets'][0], [.4,.41,.42,.43])
        np.testing.assert_array_equal(seen[1][0], t[2:6])
        np.testing.assert_array_equal(seen[1][1], xy[2:6])

    def test_bad_clocks_and_ranges_fail_before_inference(self):
        for t, windows in (([0.,0.,1.],[(0,3)]), ([0.,1.,2.],[(-1,2)]), ([0.,1.,2.],[(0,4)])):
            with patch.object(distill.rally,'score_track') as predict:
                with self.assertRaises(ValueError):
                    list(distill.encode_teacher_views(t, np.zeros((3,2)), (2,2), {}, windows))
                predict.assert_not_called()

    def test_full_teacher_respects_automatic_camera_cuts(self):
        t = np.arange(9, dtype=float) * .04 + 30
        xy = np.zeros((9,2)); view = np.array([1,1,1,0,0,1,1,1,1],bool)
        calls = []
        def score(clock, points, size, model):
            calls.append(clock.copy())
            return dict(eligible=np.ones(len(clock),bool), **{key:np.ones(len(clock))*.5 for key in distill.HEADS})
        with patch.object(distill.rally,'score_track',side_effect=score), patch.object(distill.rally,'macro_runs',return_value=[]):
            list(distill.encode_teacher_views(t,xy,(2,2),{'pre_serve_window_s':.5},[(5,8)],main_view=view))
        self.assertEqual(len(calls),3)
        for actual, expected in zip(calls,(t[:3],t[5:],t[5:8])):
            np.testing.assert_array_equal(actual,expected)
        with self.assertRaises(ValueError):
            list(distill.encode_teacher_views(t,xy,(2,2),{},[(2,6)],main_view=view))


if __name__ == '__main__':
    unittest.main()
