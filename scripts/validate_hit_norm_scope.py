"""Regression checks for archival normalization semantics, gradients and training scopes."""

from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from badminton import hit_rally_model as rally
from scripts import evaluate_hit_bfmd, train_hit_rally as fresh, train_hit_raw_adaptation as warm


POLICY = dict(
    score_cutoff=0.45,
    separation_s=0.22,
    bounce_weight=0.4,
    live_weight=0.25,
    serve_boost=0.25,
    offset_gain=0.65,
    objective=0.4,
)
NORM = dict(
    center=np.zeros(rally.kin.FEATURE_COUNT), scale=np.ones(rally.kin.FEATURE_COUNT), pre_serve_window_s=0.75
)


class NormScopeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(95)

    def test_distant_suffix_preserves_all_stem_and_interior_convolution_frames(self):
        orig = torch.randn(1, 60, 10)
        extended = torch.cat((orig, 4 * torch.randn(1, 32, 10) + 5), dim=1)

        def encoded(net, x):
            mask = torch.ones(1, 1, x.shape[1])
            h = net.stem[2](
                rally._group_norm(net.stem[0](x.transpose(1, 2)), mask, net.stem[1], net.norm_scope)
            )
            stem = h
            for block in net.blocks:
                h = block(h, mask, net.norm_scope)
            return stem, h

        net = rally.RallyHitNet(in_dim=10, channels=16, hidden=8, norm_scope="frame").eval()
        stem, h = encoded(net, orig)
        ext, full = encoded(net, extended)
        torch.testing.assert_close(stem, ext[:, :, :60], rtol=0, atol=2e-6)
        torch.testing.assert_close(h[:, :, :45], full[:, :, :45], rtol=0, atol=2e-6)
        net.set_norm_scope("temporal")
        a, _ = encoded(net, orig)
        b, _ = encoded(net, extended)
        self.assertGreater((a[:, :, 30] - b[:, :, 30]).abs().max().item(), 0.01)

    def test_frame_norm_matches_independent_unpadded_autograd(self):
        z = torch.randn(2, 16, 12, dtype=torch.float64, requires_grad=True)
        norm = torch.nn.GroupNorm(4, 16).double()
        weights = torch.randn_like(z)
        mask = (torch.arange(12)[None, None, :] < torch.tensor([8, 12])[:, None, None]).double()
        actual = rally._group_norm(z, mask, norm, "frame") * mask
        ref_loss = 0
        for i, length in enumerate((8, 12)):
            expected = F.group_norm(z[i, :, :length].T[:, :, None], 4, norm.weight, norm.bias, norm.eps)[
                :, :, 0
            ].T
            torch.testing.assert_close(actual[i, :, :length], expected, rtol=1e-12, atol=1e-12)
            ref_loss += (expected * weights[i, :, :length]).sum()
        grads = torch.autograd.grad((actual * weights).sum(), (z, norm.weight, norm.bias))
        expected = torch.autograd.grad(ref_loss, (z, norm.weight, norm.bias))
        for a, b in zip(grads, expected):
            torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-11)
        self.assertEqual(grads[0][0, :, 8:].count_nonzero(), 0)

    def test_end_to_end_frame_model_excludes_padding(self):
        net = rally.RallyHitNet(in_dim=8, channels=16, hidden=8, norm_scope="frame").double().eval()
        x = torch.randn(1, 20, 8, dtype=torch.float64, requires_grad=True)
        sibling = torch.randn(1, 37, 8, dtype=torch.float64)
        padded = torch.cat((x, torch.full((1, 17, 8), -18.0, dtype=torch.float64)), 1)
        al = net(x, torch.tensor([20]))
        batch = net(torch.cat((padded, sibling)), torch.tensor([20, 37]))
        torch.testing.assert_close(al, batch[:1, :20], rtol=1e-11, atol=1e-11)
        self.assertEqual(batch[0, 20:].count_nonzero(), 0)
        params = (x, *net.parameters())
        g1 = torch.autograd.grad(al.square().sum(), params)
        g2 = torch.autograd.grad(batch[:1, :20].square().sum(), params)
        for a, b in zip(g1, g2):
            torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-9)

    def test_archive_pairs_and_bfmd_dispatch(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            x = torch.randn(1, 14, 2 * rally.kin.FEATURE_COUNT + 2)
            for scope, version in rally.NORM_VERSIONS.items():
                with self.subTest(scope=scope):
                    member = rally.RallyHitNet(norm_scope=scope).eval()
                    rally.save_model(path, [member], NORM, POLICY)
                    with np.load(path, allow_pickle=False) as archive:
                        self.assertEqual(int(archive["version"]), version)
                        self.assertEqual("norm_scope" in archive, scope == "frame")
                    model, detector, family = evaluate_hit_bfmd.load_detector(path)
                    self.assertIs(detector, rally.detect)
                    self.assertEqual(
                        (family, model["version"], model["norm_scope"]), ("RallyHitNet", version, scope)
                    )
                    with torch.no_grad():
                        a = member(x, torch.tensor([14]))
                        b = model["networks"][0](x, torch.tensor([14]))
                    self.assertTrue(torch.equal(a, b))
            with self.assertRaisesRegex(ValueError, "one shared"):
                rally.save_model(path, [rally.RallyHitNet(), member], NORM, POLICY)
            for version, marker in (
                (3, None),
                (2, "frame"),
                (3, "temporal"),
                (3, "other"),
                (2, ["temporal"]),
                (9, "frame"),
            ):
                np.savez(path, version=version, **({} if marker is None else {"norm_scope": marker}))
                with self.assertRaisesRegex(ValueError, "archive version|norm_scope"):
                    rally.load_model(path)
            self.assertEqual(rally.archive_norm_scope({"version": 2, "norm_scope": "temporal"}), "temporal")
            with self.assertRaisesRegex(ValueError, "Unknown RallyHitNet"):
                rally.RallyHitNet(norm_scope="typo")

    def test_warm_export_is_independent_of_teacher_targets_and_inherits_parent_by_default(self):
        with TemporaryDirectory() as directory:
            parent = Path(directory) / "parent.npz"
            dest = Path(directory) / "student.npz"
            for original, flag, expected in (
                ("temporal", None, "temporal"),
                ("temporal", "frame", "frame"),
                ("frame", None, "frame"),
                ("frame", "temporal", "temporal"),
            ):
                with self.subTest(parent=original, flag=flag), ExitStack() as ctx:
                    teacher_net = rally.RallyHitNet(norm_scope=original).eval()
                    rally.save_model(parent, [teacher_net], NORM, POLICY)
                    parent_model = rally.load_model(parent)
                    argv = [
                        "warm",
                        "--model",
                        str(parent),
                        "--output",
                        str(dest),
                        "--epochs",
                        "0",
                        "--device",
                        "cpu",
                    ]
                    if flag:
                        argv += ["--norm-scope", flag]

                    def stub(obj, name, **kw):
                        return ctx.enter_context(patch.object(obj, name, **kw))

                    stub(sys, "argv", new=argv)
                    stub(warm.rhm, "load_model", return_value=parent_model)
                    stub(
                        warm,
                        "training_serve_visibility",
                        return_value={"long_probability_within_delayed_augmentation": 0},
                    )
                    stub(warm, "load_raw_training", return_value=([], []))
                    stub(warm, "raw_metrics", return_value={})
                    data = stub(warm, "build_dataset", return_value=([], {}, []))
                    stub(fresh, "iter_rich_rallies", return_value=[])
                    validation = stub(fresh, "score_validation_groups", return_value=[[], [], []])
                    stub(fresh, "evaluate_policy_grid", return_value=POLICY)
                    stub(fresh, "detailed_dev_metrics", return_value={})
                    with redirect_stdout(io.StringIO()):
                        warm.main()
                    self.assertIs(data.call_args.args[2], parent_model)
                    self.assertEqual(parent_model["networks"][0].norm_scope, original)
                    for call in validation.call_args_list:
                        candidate = call.args[1]
                        self.assertEqual(candidate["norm_scope"], expected)
                        self.assertEqual(candidate["networks"][0].norm_scope, expected)
                        self.assertIsNot(candidate["networks"][0], parent_model["networks"][0])
                    with np.load(dest, allow_pickle=False) as archive:
                        self.assertEqual(rally.archive_norm_scope(archive), expected)
                    meta = json.loads(dest.with_suffix(".validation.json").read_bytes())
                    self.assertEqual((meta["parent_norm_scope"], meta["norm_scope"]), (original, expected))

    def test_scratch_export_uses_requested_scope_and_defaults_to_temporal(self):
        with TemporaryDirectory() as directory:
            dest = Path(directory) / "new.npz"
            for flag in (None, "frame"):
                with self.subTest(scope=flag), ExitStack() as ctx:

                    def stub(obj, name, **kw):
                        return ctx.enter_context(patch.object(obj, name, **kw))

                    argv = ["trainer", "--output", str(dest), "--device", "cpu"] + (
                        [] if not flag else ["--norm-scope", flag]
                    )
                    stub(sys, "argv", new=argv)
                    stub(fresh, "iter_rich_rallies", return_value=[])
                    stub(fresh, "build_training_dataset", return_value=([], NORM))
                    stub(fresh, "ENSEMBLE_SEEDS", new=(17,))

                    def no_training(*args, norm_scope, gru_training_backend):
                        return rally.RallyHitNet(norm_scope=norm_scope,
                                                 gru_training_backend=gru_training_backend), 0, {}

                    stub(fresh, "train_single_member", side_effect=no_training)
                    stub(fresh, "score_validation_groups", return_value=[[], [], []])
                    stub(fresh, "evaluate_policy_grid", return_value=POLICY)
                    stub(fresh, "detailed_dev_metrics", return_value={})
                    with redirect_stdout(io.StringIO()):
                        fresh.main()
                    self.assertEqual(rally.load_model(dest)["norm_scope"], flag or "temporal")


if __name__ == "__main__":
    unittest.main()
