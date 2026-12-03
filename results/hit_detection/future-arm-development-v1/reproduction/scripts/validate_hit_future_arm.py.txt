"""Check true observation identities, source boundaries and matched pose controls."""
import unittest
import numpy as np
import torch
from badminton import hit_future_arm as future, hit_free_arm as free, hit_trajectory_fusion as trajectory


def enumerate_indices(t, gate, view):
    out = np.full((len(t), 4, 4), -1, np.int64)
    for i in range(len(t)):
        if not view[i]: continue
        stop = i
        while stop+1 < len(t) and view[stop+1] and t[stop+1]-t[stop] <= .050000001: stop += 1
        for hand in range(4):
            if gate[i, hand]: out[i, 0, hand] = i
            for slot, (lo, hi) in enumerate(zip(future.HORIZONS_S[:-1], future.HORIZONS_S[1:]), 1):
                choices = [j for j in range(i+1, stop+1) if gate[j, hand]
                           and t[j] >= t[i]+lo+1e-9 and t[j] <= t[i]+hi+1e-9]
                if choices: out[i, slot, hand] = choices[0]
    return out.reshape(len(t), future.TOKENS)


class FutureArmTests(unittest.TestCase):
    def test_real_observations_and_ages_match_independent_native_clock_search(self):
        rng = np.random.default_rng(214)
        t = np.r_[0., np.cumsum(rng.uniform(.025, .043, 149))]; t[93:] += .8
        arms = rng.normal(size=(len(t), 4, free.FEATURE_WIDTH)).astype(np.float32)
        gate = rng.random((len(t), 4)) > .4; view = np.ones(len(t), bool); view[49:54] = False
        features, reliable, ids = future.observed_context(t, arms, gate, view)
        expected = enumerate_indices(t, gate, view)
        np.testing.assert_array_equal(ids, expected)
        np.testing.assert_array_equal(reliable, expected >= 0)
        for i, token in zip(*np.nonzero(reliable)):
            source = ids[i, token]; hand = token % 4
            np.testing.assert_array_equal(features[i, token, :-1], arms[source, hand])
            self.assertEqual(features[i, token, -1], np.float32((t[source]-t[i])/.8))
        self.assertTrue((features[~reliable] == 0).all())
        translated = future.observed_context(t+500, arms, gate, view)
        np.testing.assert_array_equal(translated[2], ids)
        np.testing.assert_allclose(translated[0], features, atol=1e-7, rtol=0)

    def test_future_bins_do_not_clamp_outside_horizon_or_cross_cuts(self):
        t = np.arange(31)/25; arms = np.ones((len(t), 4, free.FEATURE_WIDTH), np.float32)
        gate = np.zeros((len(t), 4), bool); gate[[5, 10, 20, 21], 0] = True
        _, _, ids = future.observed_context(t, arms, gate)
        self.assertEqual(ids[0, 4], 5)
        self.assertEqual(ids[0, 8], 10)
        self.assertEqual(ids[0, 12], 20)
        view = np.ones(len(t), bool); view[7] = False
        _, _, cut = future.observed_context(t, arms, gate, view)
        self.assertEqual(cut[0, 4], 5)
        self.assertEqual(cut[0, 8], -1)
        self.assertEqual(cut[0, 12], -1)
        self.assertTrue((cut[7] == -1).all())

    def test_empty_and_invalid_inputs(self):
        output = future.observed_context(np.array([]), np.zeros((0, 4, free.FEATURE_WIDTH)), np.zeros((0, 4), bool))
        self.assertEqual(output[0].shape, (0, future.TOKENS, future.TOKEN_WIDTH))
        t = np.arange(4)/30; arms = np.ones((4, 4, free.FEATURE_WIDTH)); gate = np.ones((4, 4), bool)
        for clock, features, gates, view in [(np.zeros(4), arms, gate, None), (t, arms*np.nan, gate, None),
                                             (t, arms, gate.astype(int), None), (t, arms, gate, np.ones(4))]:
            with self.assertRaises(ValueError): future.observed_context(clock, features, gates, view)

    def test_controls_preserve_base_at_start_and_reject_unused_values(self):
        torch.manual_seed(19)
        x = torch.randn(19, trajectory.INPUT_WIDTH); pose = torch.randn(19, trajectory.POSE_WIDTH)
        gate = torch.arange(19) % 2 == 0
        observed = torch.randn(19, future.TOKENS, future.TOKEN_WIDTH)
        reliable = torch.rand(19, future.TOKENS) > .25; reliable[0] = False
        sizes = []
        for mode in future.MODES:
            net = future.FutureArmFusion(mode).eval()
            with torch.no_grad(): net.base.trajectory[-1].bias.fill_(.2)
            original = net.base(x, pose, gate)
            self.assertTrue(torch.equal(original, net(x, pose, gate, observed, reliable)))
            sizes.append(sum(p.numel() for p in net.parameters()))
            with torch.no_grad(): net.correction[-1].weight.fill_(.4)
            changed = observed.clone()
            if mode == 'current_motion': changed[:, 4:] += 8
            elif mode == 'future_static': changed[:, :, free.STATIC_WIDTH:-1] += 8
            elif mode == 'future_head': changed[:, :, :-1] += 8
            else: continue
            self.assertTrue(torch.equal(net(x, pose, gate, observed, reliable), net(x, pose, gate, changed, reliable)))
            self.assertEqual(net(x, pose, gate, observed, reliable)[0], original[0])
        self.assertEqual(len(set(sizes)), 1)

    def test_future_branch_is_arm_permutation_invariant_and_can_backpropagate(self):
        torch.manual_seed(21)
        net = future.FutureArmFusion('future_motion')
        with torch.no_grad(): net.correction[-1].weight.fill_(.3)
        x = torch.randn(11, trajectory.INPUT_WIDTH); pose = torch.randn(11, trajectory.POSE_WIDTH)
        gate = torch.zeros(11, dtype=torch.bool)
        observed = torch.randn(11, future.TOKENS, future.TOKEN_WIDTH); reliable = torch.rand(11, future.TOKENS) > .4
        perm = torch.tensor([3, 0, 2, 1, 7, 4, 6, 5, 11, 8, 10, 9, 15, 12, 14, 13])
        expected = net(x, pose, gate, observed, reliable)
        actual = net(x, pose, gate, observed[:, perm], reliable[:, perm])
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        expected.square().mean().backward()
        self.assertTrue(torch.isfinite(net.encoder[0].weight.grad).all())
        self.assertGreater(float(net.encoder[0].weight.grad.abs().sum()), 0)


if __name__ == '__main__': unittest.main()
