"""Isolate temporal normalization and recurrent context on identical encoded inputs.

Uses only the 102 previously opened camera windows and real rallies from the
five training matches. The counterfactual per-frame normalization reuses the
old parameters; its logits are diagnostic, not an accuracy comparison.
"""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from badminton import hit_kinematics as kin, hit_multimodal as visual, hit_rally_model as rally
from badminton.video_rally import read_shuttle
from scripts.hit_training_data import iter_matches
from scripts.stage7_fetch_tracknet import digest


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "results/hit_detection/rally_hit_camera_visible.npz"
MODEL_SHA = "5c85407398218d1fac1653c54f880e223536548f284a5a41e1571e9821f6c3eb"
WINDOWS = ROOT / "results/hit_detection/camera-visible-window-comparison.json"
LENGTH = 60
CONTEXT = 32


def encode(t, xy, size, model):
    features, eligible, _ = kin.kinematic_features(
        t, xy, size, pre_serve_window_s=model["pre_serve_window_s"]
    )
    return rally.encode_inputs(t, features, model), eligible


def raw_windows(model):
    opened = json.loads(WINDOWS.read_bytes())
    baseline = opened["full_reports"]["baseline"]
    grid = next(iter(baseline["models"].values()))["variants"]["raw"]["rows"]
    sources = opened["source_selection"]
    inputs = []
    for tag, identity in sources.items():
        cache = ROOT / "data/work/hit_cut_validation" / tag
        if digest(cache / "shuttle.csv") != identity["cache_sha256"]["shuttle.csv"]:
            raise ValueError(f"Track mismatch for {tag}")
        cue, checksum = visual.read_player_cue_cache(cache, identity["video_sha256"])
        if checksum != identity["cues_sha256"]:
            raise ValueError(f"Main-view mismatch for {tag}")
        t, xy, _ = read_shuttle(cache / "shuttle.csv")
        for shot in visual.main_view_runs(cue["main_view"]):
            relevant = [
                (r["window"][0], r["window"][1])
                for r in grid
                if r["clip"] == tag and shot.start <= r["window"][0] and r["window"][1] <= shot.stop
            ]
            if relevant:
                x, eligible = encode(t[shot], xy[shot], cue["image_size"], model)
            for start, stop in relevant:
                if stop - start != LENGTH:
                    raise ValueError("Unexpected archived window length")
                inputs.append((f"{tag}/{start}", "nine_opened", x, eligible, start - shot.start))
    if len(inputs) != 102:
        raise ValueError("Expected 102 distinct opened camera windows")
    return inputs


def train_windows(model):
    inputs = []
    for match in iter_matches("train"):
        # Earliest three complete rallies long enough for a 60-frame center
        # plus 32 frames on each side, without inspecting hit labels.
        rallies = [
            r
            for r in match["rallies"]
            if r["source_end_frame_exclusive"] - r["source_start_frame"] >= LENGTH + 2 * CONTEXT
        ][:3]
        for r in rallies:
            a, b = r["source_start_frame"], r["source_end_frame_exclusive"]
            t = np.arange(a, b) / match["fps"]
            x, eligible = encode(t, match["xy_px"][a:b], match["image_size"], model)
            inputs.append((r["id"], "bfmd_train", x, eligible, (len(t) - LENGTH) // 2))
    if len(inputs) != 15 or len({r[0].split("/")[0] for r in inputs}) != 5:
        raise ValueError("Expected three real rallies from each of five training matches")
    return inputs


def normalize(x, norm, scope, external=None):
    batch, channels, length = x.shape
    grouped = x.reshape(batch, norm.num_groups, channels // norm.num_groups, length)
    dimensions = (2, 3) if scope == "sequence" else (2,)
    if external is None:
        var, mean = torch.var_mean(grouped, dim=dimensions, keepdim=True, unbiased=False)
        stats = (mean, torch.rsqrt(var + norm.eps))
    else:
        stats = external
    mean, inv = stats
    if scope == "sequence" and external is None:
        # Use production's exact no-batch-padding path.
        return norm(x), stats
    z = ((grouped - mean) * inv).reshape_as(x)
    return z * norm.weight[None, :, None] + norm.bias[None, :, None], stats


def encoder(net, x, scope, fixed_stats=None):
    pre = net.stem[0](x.transpose(1, 2))
    h, stats = normalize(pre, net.stem[1], scope, None if fixed_stats is None else fixed_stats[0])
    h = net.stem[2](h)
    layers, all_stats = [pre, h], [stats]
    for i, block in enumerate(net.blocks, 1):
        residual = block.drop(block.conv2(F.silu(block.conv1(h))))
        h, stats = normalize(h + residual, block.norm, scope, None if fixed_stats is None else fixed_stats[i])
        layers.append(h)
        all_stats.append(stats)
    return layers, all_stats


def recur(net, c):
    x = c.transpose(1, 2)
    lengths = torch.full((len(x),), x.shape[1], dtype=torch.long)
    packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    h, _ = net.gru(packed)
    h, _ = pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
    return net.head(torch.cat((x, h), dim=-1)), h


def region_means(delta):
    return (
        torch.stack(
            (delta[:, LENGTH // 2], delta[:, :3].mean(1), delta[:, -3:].mean(1), delta[:, 15:-15].mean(1)), 1
        )
        .cpu()
        .numpy()
    )


@torch.inference_mode()
def contrasts(net, x, start, scope):
    """Full = short + normalization + convolution boundary + recurrent context."""
    cut = slice(start, start + LENGTH)
    short, _ = encoder(net, x[:, cut], scope)
    full, stats = encoder(net, x, scope)
    # Sequence statistics from the extended sequence, imposed at every layer
    # of the short encoder. Framewise statistics need no intervention.
    fixed = encoder(net, x[:, cut], scope, stats)[0] if scope == "sequence" else short
    short_log, short_h = recur(net, short[-1])
    fixed_log, _ = recur(net, fixed[-1])
    cropped_log, crop_h = recur(net, full[-1][:, :, cut])
    full_log, full_h = recur(net, full[-1])
    full_log = full_log[:, cut]
    fields = {}
    for name, a, b in zip(("stem_pre", "stem", "block1", "block2", "block3", "block4"), short, full):
        fields[name + "_rms"] = region_means((b[:, :, cut] - a).square().mean(1).sqrt())
    fields["fixed_stats_block4_rms"] = region_means((full[-1][:, :, cut] - fixed[-1]).square().mean(1).sqrt())
    fields["gru_hidden_fixed_inputs_rms"] = region_means((full_h[:, cut] - crop_h).square().mean(-1).sqrt())
    diffs = dict(
        normalization=fixed_log - short_log,
        convolution=cropped_log - fixed_log,
        recurrence=full_log - cropped_log,
        total=full_log - short_log,
    )
    residual = diffs["normalization"] + diffs["convolution"] + diffs["recurrence"] - diffs["total"]
    if residual.abs().max() > 1e-5:
        raise AssertionError("Context accounting does not close")
    for name, diff in diffs.items():
        fields[name + "_hit_logit_abs"] = region_means(diff[:, :, 0].abs())
    fields["total_hit_prob_abs"] = region_means(
        (full_log[:, :, 0].sigmoid() - short_log[:, :, 0].sigmoid()).abs()
    )
    return fields


def invariants(net, in_dim):
    rng = torch.Generator().manual_seed(83)
    short = torch.randn(2, LENGTH, in_dim, generator=rng)
    full = torch.cat((short, 4 + 2 * torch.randn(2, 32, in_dim, generator=rng)), 1)
    with torch.inference_mode():
        baseline = net(short, torch.tensor([LENGTH, LENGTH]))
        encoded, _ = encoder(net, short, "sequence")
        equal = (recur(net, encoded[-1])[0] - baseline).abs().max().item()
        if equal > 2e-5:
            raise AssertionError("Probe forward differs from the production model")
        result = dict(production_forward_max_error=equal)
        for scope in ("sequence", "frame"):
            s, _ = encoder(net, short, scope)
            f, _ = encoder(net, full, scope)
            deltas = [(a[:, :, 30] - b[:, :, 30]).abs().max().item() for a, b in zip(s, f)]
            result[scope + "_distant_suffix_center_max"] = deltas
            if scope == "frame" and max(deltas) > 2e-5:
                raise AssertionError("An unrelated distant suffix changed a framewise center")
            if scope == "sequence" and deltas[1] < 0.01:
                raise AssertionError("Synthetic control did not perturb global stem statistics")
        # Equal reference result with a different unpadded sibling's frames.
        other = torch.cat((short[:1], -6 * short[1:]), 0)
        a, _ = encoder(net, short, "frame")
        b, _ = encoder(net, other, "frame")
        result["frame_cross_sample_error"] = (a[-1][0] - b[-1][0]).abs().max().item()
        if result["frame_cross_sample_error"] > 2e-5:
            raise AssertionError("A different sample changed frame-normalized features")
    # Frame-normalized activations and parameter gradients with arbitrary padded
    # slots must agree with independently normalized, unpadded valid samples.
    norm = net.stem[1]
    c = norm.num_channels
    z = torch.randn(2, c, 17, generator=rng, requires_grad=True)
    mask = (torch.arange(17)[None, None, :] < torch.tensor([9, 17])[:, None, None]).float()
    values, _ = normalize(z, norm, "frame")
    reference = (
        F.group_norm(z.transpose(1, 2).reshape(-1, c, 1), norm.num_groups, norm.weight, norm.bias, norm.eps)
        .reshape(2, 17, c)
        .transpose(1, 2)
    )
    refs = [
        F.group_norm(z[i, :, :length].T[:, :, None], norm.num_groups, norm.weight, norm.bias, norm.eps)
        for i, length in enumerate((9, 17))
    ]
    # Non-uniform valid weights exercise gradients of the affine parameters as well.
    weights = torch.randn(2, c, 17, generator=rng)
    grads = torch.autograd.grad((values * mask * weights).sum(), (z, norm.weight, norm.bias))
    ref_loss = sum((part[:, :, 0].T * weights[i, :, : part.shape[0]]).sum() for i, part in enumerate(refs))
    control = torch.autograd.grad(ref_loss, (z, norm.weight, norm.bias))
    result["frame_pytorch_reference_max_error"] = (values - reference).abs().max().item()
    result["frame_padding_gradient_max_error"] = max(
        (a - b).abs().max().item() for a, b in zip(grads, control)
    )
    result["frame_pad_gradient_absmax"] = grads[0][0, :, 9:].abs().max().item()
    if (
        max(
            result[k]
            for k in (
                "frame_pytorch_reference_max_error",
                "frame_padding_gradient_max_error",
                "frame_pad_gradient_absmax",
            )
        )
        > 2e-5
    ):
        raise AssertionError("Framewise group normalization differs from independent unpadded samples")
    return result


def summary(rows):
    result = {}
    for name in rows[0]["values"]:
        a = np.array([r["values"][name] for r in rows])
        result[name] = {
            k: v.tolist()
            for k, v in (
                ("mean", a.mean(0)),
                ("median", np.median(a, 0)),
                ("p90", np.quantile(a, 0.9, axis=0)),
                ("max", a.max(0)),
            )
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "data/work/hit_norm_scope/development.json")
    args = p.parse_args()
    if digest(MODEL) != MODEL_SHA:
        raise ValueError("Expected the pinned camera-visible model")
    torch.set_num_threads(1)
    model = rally.load_model(MODEL, device="cpu")
    inputs = raw_windows(model) + train_windows(model)
    records = []
    for direction in ("prefix", "suffix", "both"):
        buckets = defaultdict(list)
        for tag, group, x, eligible, start in inputs:
            left = min(CONTEXT, start) if direction != "suffix" else 0
            right = min(CONTEXT, len(x) - start - LENGTH) if direction != "prefix" else 0
            if left == right == 0:
                continue
            sl = slice(start - left, start + LENGTH + right)
            buckets[left, right].append(
                (tag, group, x[sl], bool(eligible[sl].all()), bool(eligible[start + 30]))
            )
        for (left, right), bucket in buckets.items():
            for k in range(0, len(bucket), 16):
                sub = bucket[k : k + 16]
                x = torch.from_numpy(np.stack([r[2] for r in sub]))
                for member, net in enumerate(model["networks"]):
                    for scope in ("sequence", "frame"):
                        values = contrasts(net, x, left, scope)
                        for i, (tag, group, _, eligible, center_eligible) in enumerate(sub):
                            records.append(
                                dict(
                                    tag=tag,
                                    group=group,
                                    direction=direction,
                                    left=left,
                                    right=right,
                                    member=member,
                                    scope=scope,
                                    eligible=eligible,
                                    center_eligible=center_eligible,
                                    values={name: v[i].tolist() for name, v in values.items()},
                                )
                            )
        print(direction, "complete", flush=True)
    groups = defaultdict(list)
    for r in records:
        groups["/".join((r["group"], r["direction"], r["scope"]))].append(r)
        if r["eligible"]:
            groups["/".join((r["group"], r["direction"], r["scope"], "all_eligible"))].append(r)
    groups = {
        name: dict(member_windows=len(rows), windows=len({r["tag"] for r in rows}), values=summary(rows))
        for name, rows in groups.items()
    }
    info = dict(
        model_sha256=MODEL_SHA,
        window_report_sha256=digest(WINDOWS),
        source_lf_sha256={
            s: hashlib.sha256((ROOT / s).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for s in (
                "badminton/hit_rally_model.py",
                "badminton/hit_kinematics.py",
                "scripts/probe_hit_norm_scope.py",
            )
        },
        torch_version=str(torch.__version__),
        device="cpu",
        members=len(model["networks"]),
        input_protocol="One native encoded tensor per parent continuous main camera shot or BFMD rally. "
        "All contrasted inputs are exact tensor slices. Up to 32 real frames added on "
        "each named side. No kinematic-feature recomputation or event scoring. "
        "Raw windows can include ineligible frames; all_eligible subsets are separate.",
        path="short -> short with extended-sequence GN statistics -> extended encoder cropped + short "
        "GRU -> full extended encoder+GRU cropped. Magnitudes are path-dependent and not additive.",
        regions=["center_frame30", "first_three", "last_three", "interior_frames15_through44"],
        layer_order=["pre_norm_stem", "stem", "dilation1", "dilation2", "dilation4", "dilation8"],
        checks=[invariants(net, net.stem[0].in_channels) for net in model["networks"]],
        groups=groups,
        rows=records,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(info, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if args.output.suffix == ".gz":
        payload = gzip.compress(payload, mtime=0)
    args.output.write_bytes(payload)


if __name__ == "__main__":
    main()
