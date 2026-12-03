"""Check real-time bins, missing evidence, camera isolation and matched controls."""
import unittest
import numpy as np
import torch
from badminton import hit_pooled_context as pooled, hit_temporal_calibration as context
from badminton import hit_trajectory_fusion as trajectory


def brute(times, preds, view):
    p = np.clip(np.column_stack([preds[k] for k in context.HEADS]), 1e-6, 1 - 1e-6)
    h = (np.clip(np.log(p / (1 - p)), -8, 8) / 4).astype(np.float32)
    out = np.zeros((len(times), pooled.WIDTH), np.float32)
    for i in np.flatnonzero(view):
        start = stop = i
        while start > 0 and view[start-1] and times[start]-times[start-1] <= .050000001: start -= 1
        while stop+1 < len(times) and view[stop+1] and times[stop+1]-times[stop] <= .050000001: stop += 1
        for b, (lo, hi) in enumerate(zip(pooled.EDGES_S[:-1], pooled.EDGES_S[1:])):
            ids = [j for j in range(start, stop+1) if times[j] >= times[i]+lo-1e-9 and times[j] < times[i]+hi-1e-9]
            if ids:
                out[i, b*8:b*8+4] = h[ids].max(axis=0)
                out[i, b*8+4:b*8+8] = h[ids].mean(axis=0, dtype=float)
    return out


class PooledContextTests(unittest.TestCase):
    def test_irregular_clock_bins_equal_independent_enumeration(self):
        rng = np.random.default_rng(817)
        t = np.r_[0., np.cumsum(rng.uniform(.023, .043, 179))]
        t[90:] += .4
        view = np.ones(len(t), bool); view[60:67] = False
        preds = {k: rng.random(len(t)) for k in context.HEADS}
        actual = pooled.pooled_heads(t, preds, view)
        np.testing.assert_array_equal(actual, brute(t, preds, view))
        np.testing.assert_array_equal(actual, pooled.pooled_heads(t+1350, preds, view))

    def test_camera_cut_and_clock_gap_prevent_cross_segment_evidence(self):
        t = np.arange(30) / 30
        view = np.ones(30, bool); view[10] = False
        preds = {k: np.full(30, .2) for k in context.HEADS}
        before = pooled.pooled_heads(t, preds, view)
        changed = {k: v.copy() for k, v in preds.items()}
        for v in changed.values(): v[11:] = .99
        after = pooled.pooled_heads(t, changed, view)
        np.testing.assert_array_equal(before[:11], after[:11])
        self.assertTrue((after[10] == 0).all())
        t[11:] += 1
        np.testing.assert_array_equal(pooled.pooled_heads(t, changed)[:11], pooled.pooled_heads(t, preds)[:11])

    def test_exact_boundaries_and_empty_bins(self):
        t = np.arange(121) / 30
        preds = {k: np.linspace(0, 1, len(t)) for k in context.HEADS}
        np.testing.assert_array_equal(pooled.pooled_heads(t, preds), brute(t, preds, np.ones(len(t), bool)))
        self.assertEqual(pooled.pooled_heads(np.array([]), {k: np.array([]) for k in context.HEADS}).shape, (0, pooled.WIDTH))
        self.assertTrue((pooled.pooled_heads(t, preds, np.zeros(len(t), bool)) == 0).all())

    def test_invalid_probabilities_clocks_and_camera_flags_rejected(self):
        preds = {k: np.ones(3) / 2 for k in context.HEADS}
        for t, p, view in [(np.array([0., 0., .03]), preds, None),
                            (np.arange(3)/30, dict(preds, p_hit=np.ones(3)*1.01), None),
                            (np.arange(3)/30, preds, np.ones(3)),
                            (np.arange(3)/30, dict(preds, p_live=np.array([0., np.nan, .2])), None)]:
            with self.assertRaises(ValueError): pooled.pooled_heads(t, p, view)

    def test_zero_branch_preserves_base_and_controls_exclude_unavailable_inputs(self):
        torch.manual_seed(54)
        x = torch.randn(23, trajectory.INPUT_WIDTH); p = torch.randn(23, trajectory.POSE_WIDTH)
        gate = torch.arange(23) % 2 == 0; extra = torch.randn(23, pooled.WIDTH)
        sizes = []
        for mode in pooled.MODES:
            net = pooled.PooledContextFusion(mode).eval()
            with torch.no_grad(): net.base.trajectory[-1].bias.fill_(.2)
            self.assertTrue(torch.equal(net(x, p, gate, extra), net.base(x, p, gate)))
            sizes.append(sum(v.numel() for v in net.parameters()))
            with torch.no_grad(): net.context[-1].weight.fill_(.4)
            changed = extra.clone()
            if mode == 'points': changed += 12
            elif mode == 'near': changed[:, ~net.near_mask] += 12
            else: continue
            self.assertTrue(torch.equal(net(x, p, gate, extra), net(x, p, gate, changed)))
        self.assertEqual(len(set(sizes)), 1)


if __name__ == '__main__': unittest.main()
