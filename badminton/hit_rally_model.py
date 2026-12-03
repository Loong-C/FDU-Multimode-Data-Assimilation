"""Multi-task native-clock BiGRU + Dilated-TCN contact detector and sequence decoder.

Operates directly on native video timestamps without lossy 30 Hz resampling:
- Supports portable single-model or K-member ensemble weights in one .npz archive.
- Predicts per-frame hit probability, serve-onset probability, bounce/net-fault
  probability, active-rally probability, and continuous sub-frame timing offset.
- Provides departure-to-visual contact frame alignment (accounting for BFMD's
  post-impact departure frame convention vs raw-video visual contact frames).
"""

from pathlib import Path
import sys
import numpy as np
from scipy.signal import find_peaks
import torch
from torch import nn
from torch.nn import functional as F

from . import hit_kinematics as kin


MODEL_VERSION = 2
FRAME_NORM_MODEL_VERSION = 3
NORM_VERSIONS = {"temporal": MODEL_VERSION, "frame": FRAME_NORM_MODEL_VERSION}
SUPPORTED_MODEL_VERSIONS = tuple(NORM_VERSIONS.values())
GRU_TRAINING_BACKENDS = ("auto", "cudnn")
GRU_TRAINING_BACKEND_POLICY = "windows-cuda-training-dropout-native-v1"
CHANNELS = 96
GRU_HIDDEN = 96
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "results/hit_detection/rally_hit_v2.npz"


def _masked_group_norm(x, mask, norm):
    """Exclude batch padding from temporal normalization statistics."""
    if bool(torch.all(mask == 1)):
        return norm(x)
    batch, channels, length = x.shape
    grouped = x.reshape(batch, norm.num_groups, channels // norm.num_groups, length)
    valid = mask[:, :, None, :]
    count = valid.sum(dim=(2, 3), keepdim=True) * (channels // norm.num_groups)
    mean = (grouped * valid).sum(dim=(2, 3), keepdim=True) / count.clamp_min(1)
    variance = ((grouped - mean).square() * valid).sum(dim=(2, 3), keepdim=True) / count.clamp_min(1)
    normalized = ((grouped - mean) * torch.rsqrt(variance + norm.eps)).reshape_as(x)
    return normalized * norm.weight[None, :, None] + norm.bias[None, :, None]


def _group_norm(x, mask, norm, scope):
    if scope == "temporal":
        return _masked_group_norm(x, mask, norm)
    if scope != "frame":
        raise ValueError(f"Unknown RallyHitNet normalization scope: {scope!r}")
    # Group only the channels of one source frame. Callers zero padded
    # activations before subsequent convolutions or the packed GRU.
    batch, channels, frames = x.shape
    grouped = x.reshape(batch, norm.num_groups, channels // norm.num_groups, frames)
    variance, mean = torch.var_mean(grouped, dim=2, unbiased=False, keepdim=True)
    normalized = ((grouped - mean) * torch.rsqrt(variance + norm.eps)).reshape_as(x)
    return normalized * norm.weight[None, :, None] + norm.bias[None, :, None]


class _DilatedResBlock(nn.Module):
    def __init__(self, channels, dilation, dropout=0.18):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, dilation=dilation, padding=dilation)
        self.conv2 = nn.Conv1d(channels, channels, 1)
        self.norm = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, norm_scope="temporal"):
        h = F.silu(self.conv1(x * mask))
        h = self.drop(self.conv2(h))
        return _group_norm(x + h, mask, self.norm, norm_scope) * mask


class RallyHitNet(nn.Module):
    """Multi-scale dilated Conv1d + 2-layer BiGRU predicting 5 per-frame heads."""

    def __init__(self, in_dim=2 * kin.FEATURE_COUNT + 2, channels=CHANNELS, hidden=GRU_HIDDEN,
                 dropout=0.20, *, norm_scope="temporal", gru_training_backend="auto"):
        super().__init__()
        self.set_norm_scope(norm_scope)
        self.set_gru_training_backend(gru_training_backend)
        self.stem = nn.Sequential(
            nn.Conv1d(in_dim, channels, 1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            _DilatedResBlock(channels, d, dropout=dropout) for d in (1, 2, 4, 8)
        )
        self.gru = nn.GRU(
            input_size=channels,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        fused_dim = channels + 2 * hidden
        self.head = nn.Sequential(
            nn.Linear(fused_dim, channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(channels, 5),
        )

    def set_norm_scope(self, scope):
        if scope not in NORM_VERSIONS:
            raise ValueError(f"Unknown RallyHitNet normalization scope: {scope!r}")
        self.norm_scope = scope

    def set_gru_training_backend(self, backend):
        """Set a runtime training policy; state_dict and archive format are unchanged."""
        if backend not in GRU_TRAINING_BACKENDS:
            raise ValueError(f"Unknown GRU training backend: {backend!r}")
        self.gru_training_backend = backend

    def _native_gru_training(self, device, training=None):
        active = self.training and self.gru.training if training is None else bool(training)
        return (self.gru_training_backend == "auto" and sys.platform == "win32"
                and torch.device(device).type == "cuda" and active and self.gru.dropout > 0)

    def gru_backend_info(self, device=None, *, training=True):
        """Describe training policy even after eval(); pass training=None for current mode.

        An explicit training boolean describes the recursive net.train(mode)
        setting. This metadata is runtime provenance, not a serialized weight.
        """
        device = next(self.parameters()).device if device is None else torch.device(device)
        native = self._native_gru_training(device, training)
        return dict(policy=GRU_TRAINING_BACKEND_POLICY, requested=self.gru_training_backend,
                    effective="native_cuda" if native else "default",
                    platform=sys.platform, device=str(device),
                    training=bool(self.training and self.gru.training) if training is None else bool(training),
                    gru_dropout=float(self.gru.dropout),
                    cudnn_disabled_only_inside_gru=native)

    def forward(self, x, lengths):
        """x: (B, L, C_in), lengths: (B,) -> out: (B, L, 5)."""
        _, seq_len, _ = x.shape
        dev_lengths = lengths.to(x.device)
        mask = (torch.arange(seq_len, device=x.device)[None, :] < dev_lengths[:, None]).float()
        c = self.stem[0](x.transpose(1, 2))
        c = self.stem[2](_group_norm(c, mask[:, None, :], self.stem[1], self.norm_scope)) * mask[:, None, :]
        for blk in self.blocks:
            c = blk(c, mask[:, None, :], self.norm_scope)
        packed = nn.utils.rnn.pack_padded_sequence(
            c.transpose(1, 2), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        # On the installed Windows CUDA runtime, cuDNN GRU training with
        # dropout can fail-fast during interpreter shutdown after normal return.
        # Keep dropout and cuDNN convolutions; scope the fallback to this GRU.
        # CPU and eval calls retain their original path. "cudnn" is an explicit
        # historical-policy override for controlled comparisons/diagnostics.
        if self._native_gru_training(x.device):
            with torch.backends.cudnn.flags(enabled=False):
                gru_out, _ = self.gru(packed)
        else:
            gru_out, _ = self.gru(packed)
        g, _ = nn.utils.rnn.pad_packed_sequence(gru_out, batch_first=True, total_length=seq_len)
        fused = torch.cat([c.transpose(1, 2), g], dim=-1)
        out = self.head(fused)
        return out * mask[:, :, None]


def encode_inputs(times_s, raw_features, norm):
    """Build (L, 2*F + 2) float32 tensor input for one contiguous candidate run."""
    t = np.asarray(times_s, dtype=float)
    obs = np.isfinite(raw_features)
    centered = np.clip((raw_features - norm["center"]) / norm["scale"], -8.0, 8.0)
    vals = np.where(obs, centered, 0.0).astype(np.float32)
    dt_prev = np.r_[0.033, np.diff(t)].clip(0.0, 0.25)[:, None].astype(np.float32)
    dt_next = np.r_[np.diff(t), 0.033].clip(0.0, 0.25)[:, None].astype(np.float32)
    return np.concatenate([vals, obs.astype(np.float32), dt_prev, dt_next], axis=1)


def macro_runs(times_s, xy_px, image_size, *, pre_serve_window_s=kin.PRE_SERVE_WINDOW_S):
    """Yield (indices, times_sub, raw_features_sub, clean_xy_sub) for each active macro-segment."""
    t = np.asarray(times_s, dtype=float)
    features, eligible, clean_xy = kin.kinematic_features(
        t, xy_px, image_size, pre_serve_window_s=pre_serve_window_s)
    rows = np.flatnonzero(eligible)
    if not len(rows):
        return
    splits = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > kin.MACRO_GAP_S)) + 1
    for run in np.split(rows, splits):
        if len(run) >= 3:
            yield run, t[run], features[run], clean_xy[run]


def archive_norm_scope(archive):
    version = np.asarray(archive["version"])
    if version.shape != () or not np.issubdtype(version.dtype, np.integer):
        raise ValueError("Expected a scalar integer RallyHitNet archive version")
    version = int(version)
    if version not in SUPPORTED_MODEL_VERSIONS:
        raise ValueError(f"Incompatible RallyHitNet archive version {version}")
    if "norm_scope" not in archive:
        if version == MODEL_VERSION:
            return "temporal"
        raise ValueError("Frame-normalized RallyHitNet archive requires norm_scope='frame'")
    marker = np.asarray(archive["norm_scope"])
    if marker.shape != () or marker.dtype.kind != "U" or NORM_VERSIONS.get(marker.item()) != version:
        raise ValueError(f"Incompatible RallyHitNet norm_scope for archive version {version}")
    return marker.item()


def save_model(path, members, norm, policy):
    """Export exactly the normalization semantics of the trained ensemble members."""
    if not members or len({net.norm_scope for net in members}) != 1:
        raise ValueError("Expected an ensemble with one shared normalization scope")
    scope = members[0].norm_scope
    marker = {"norm_scope": scope} if scope == "frame" else {}
    parameters = {f"m{i}_param_{key}": value.detach().cpu().numpy()
                  for i, net in enumerate(members) for key, value in net.state_dict().items()}
    np.savez_compressed(path, version=NORM_VERSIONS[scope], **marker, feature_count=kin.FEATURE_COUNT,
                        ensemble_size=len(members), center=norm["center"], scale=norm["scale"],
                        pre_serve_window_s=norm["pre_serve_window_s"],
                        **{k: policy[k] for k in ("score_cutoff", "separation_s", "bounce_weight",
                                                  "live_weight", "serve_boost", "offset_gain")}, **parameters)


def load_model(path=DEFAULT_MODEL, device="cpu"):
    with np.load(path, allow_pickle=False) as src:
        scope = archive_norm_scope(src)
        if int(src["feature_count"]) != kin.FEATURE_COUNT:
            raise ValueError("Incompatible RallyHitNet feature count")
        meta = {
            k: src[k]
            for k in (
                "center", "scale", "score_cutoff", "separation_s",
                "bounce_weight", "live_weight", "serve_boost", "offset_gain",
            )
        }
        meta["pre_serve_window_s"] = float(src["pre_serve_window_s"]) if "pre_serve_window_s" in src.files else kin.PRE_SERVE_WINDOW_S
        n_members = int(src["ensemble_size"]) if "ensemble_size" in src.files else 1
        networks = []
        for m in range(n_members):
            net = RallyHitNet(norm_scope=scope)
            prefix = f"m{m}_param_" if "ensemble_size" in src.files else "param_"
            state = {k: torch.from_numpy(src[prefix + k]) for k in net.state_dict()}
            net.load_state_dict(state, strict=True)
            networks.append(net.to(device).eval())
    meta.update(networks=networks, norm_scope=scope, version=NORM_VERSIONS[scope])
    return meta


@torch.inference_mode()
def score_track(times_s, xy_px, image_size, model):
    """Return per-frame predictions dict on the full source timeline."""
    t = np.asarray(times_s, dtype=float)
    n = len(t)
    p_hit = np.zeros(n, dtype=float)
    p_serve = np.zeros(n, dtype=float)
    p_bounce = np.zeros(n, dtype=float)
    p_live = np.zeros(n, dtype=float)
    offset_s = np.zeros(n, dtype=float)
    eligible = np.zeros(n, dtype=bool)
    clean_seen = np.zeros(n, dtype=bool)

    networks = model["networks"]
    device = next(networks[0].parameters()).device

    for run, t_sub, raw_sub, cxy_sub in macro_runs(
        t, xy_px, image_size, pre_serve_window_s=float(model.get("pre_serve_window_s", kin.PRE_SERVE_WINDOW_S))
    ):
        x = torch.from_numpy(encode_inputs(t_sub, raw_sub, model)).unsqueeze(0).to(device)
        lengths = torch.tensor([len(run)], dtype=torch.long)
        logits_sum = None
        for net in networks:
            out = net(x, lengths)[0].cpu().numpy()
            logits_sum = out if logits_sum is None else (logits_sum + out)
        out_avg = logits_sum / len(networks)
        p_hit[run] = 1.0 / (1.0 + np.exp(-np.clip(out_avg[:, 0], -30, 30)))
        p_serve[run] = 1.0 / (1.0 + np.exp(-np.clip(out_avg[:, 1], -30, 30)))
        p_bounce[run] = 1.0 / (1.0 + np.exp(-np.clip(out_avg[:, 2], -30, 30)))
        p_live[run] = 1.0 / (1.0 + np.exp(-np.clip(out_avg[:, 3], -30, 30)))
        offset_s[run] = 0.08 * np.tanh(out_avg[:, 4])
        eligible[run] = True
        clean_seen[run] = np.isfinite(cxy_sub).all(axis=1)

    return dict(
        p_hit=p_hit,
        p_serve=p_serve,
        p_bounce=p_bounce,
        p_live=p_live,
        offset_s=offset_s,
        eligible=eligible,
        clean_seen=clean_seen,
    )


def composite_scores(preds, *, bounce_weight=0.45, live_weight=0.25, serve_boost=0.25, extra_boost=None):
    """Combine multi-task heads (plus optional raw-video multimodal cues) into [0, 1] contact score."""
    eps = 1e-6
    hit_p = np.clip(preds["p_hit"], eps, 1.0 - eps)
    logit = np.log(hit_p / (1.0 - hit_p))
    serve_p = np.clip(preds["p_serve"], 0.0, 1.0)
    logit = logit + serve_boost * serve_p * (1.0 + np.maximum(0.0, 0.5 - hit_p))
    bounce_p = np.clip(preds["p_bounce"], 0.0, 1.0)
    logit = logit - bounce_weight * bounce_p / np.maximum(1.0 - bounce_p, 0.15)
    live_eff = np.maximum(preds["p_live"], serve_p)
    logit = logit + live_weight * np.log(np.clip(live_eff, 0.03, 1.0))
    if extra_boost is not None:
        logit = logit + extra_boost
    return np.where(preds["eligible"], 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30))), 0.0)


def decode_events(times_s, scores, preds, *, score_cutoff=0.48, separation_s=0.24,
                  offset_gain=0.65, serve_cutoff=None, serve_probability_min=0.30):
    """Decode chronological contact events on native source timestamps."""
    t = np.asarray(times_s, dtype=float)
    if not len(t):
        return []
    elig = preds["eligible"]
    if not np.any(elig):
        return []

    rows = np.flatnonzero(elig)
    splits = np.flatnonzero((np.diff(rows) > 1) | (np.diff(t[rows]) > kin.MACRO_GAP_S)) + 1
    runs = np.split(rows, splits)

    events = []
    for run in runs:
        if len(run) < 3:
            continue
        sub_s = scores[run]
        tie_s = sub_s.copy()
        if len(sub_s) >= 3:
            tie_s[1:-1] += 1e-4 * (sub_s[:-2] + sub_s[2:])
        p_local = find_peaks(np.r_[-1.0, tie_s, -1.0], height=1e-6)[0] - 1
        peaks = run[p_local]
        accepted = scores[peaks] >= score_cutoff
        if serve_cutoff is not None:
            # Only rescue a serve before the first regular contact in a macro-run.
            # The learned serve head supplies onset evidence without rally labels.
            first_regular = peaks[accepted][0] if np.any(accepted) else run[-1] + 1
            accepted |= ((peaks < first_regular)
                         & (scores[peaks] >= serve_cutoff)
                         & (preds["p_serve"][peaks] >= serve_probability_min))
        peaks = peaks[accepted]
        if not len(peaks):
            continue

        order = peaks[np.argsort(-scores[peaks], kind="stable")]
        kept = []
        for idx in order:
            if all(abs(t[idx] - t[k]) >= separation_s - 1e-9 for k in kept):
                kept.append(int(idx))
        kept.sort()

        lo_bound, hi_bound = int(run[0]), int(run[-1])
        prev_frame = lo_bound - 1
        for k_pos, peak_idx in enumerate(kept):
            next_limit = kept[k_pos + 1] - 1 if k_pos + 1 < len(kept) else hi_bound
            lo_f = max(lo_bound, prev_frame + 1, peak_idx - 2)
            hi_f = min(hi_bound, next_limit, peak_idx + 2)
            target_t = t[peak_idx] + offset_gain * float(preds["offset_s"][peak_idx])
            if lo_f <= hi_f:
                cand_f = np.arange(lo_f, hi_f + 1)
                best_f = int(cand_f[np.argmin(np.abs(t[cand_f] - target_t))])
            else:
                best_f = int(peak_idx)
            prev_frame = best_f
            events.append(
                dict(
                    frame=best_f,
                    time_s=float(t[best_f]),
                    score=float(scores[peak_idx]),
                    peak_frame=int(peak_idx),
                    peak_time_s=float(t[peak_idx]),
                )
            )
    return events


def align_visual_contacts(times_s, clean_seen, events, *, swing_z=None, reach=None, min_swing_z=1.0):
    """Convert BFMD departure-frame convention to visual racket-contact frames.

    BFMD manual 'hit' marks the first post-impact departure frame (+1 frame after
    racket contact) when the shuttle is visible. When an event falls on a visible
    shuttle frame, advancing by 1 source frame recovers the visual impact frame
    across any frame rate (25, 29.97, 30, 60 fps). When an event falls inside an
    unseen occlusion gap, continuous interpolation has no +1 departure lag, and
    optional RGB player swing_z refines the hidden contact within +/-2 frames.
    """
    t = np.asarray(times_s, dtype=float)
    n = len(t)
    aligned = []
    prev_f = -1
    for k, ev in enumerate(events):
        f = int(ev["frame"])
        next_f = int(events[k + 1]["frame"]) if k + 1 < len(events) else n
        if clean_seen[f]:
            f_vis = max(prev_f + 1, f - 1)
        else:
            f_vis = max(prev_f + 1, f)
            if swing_z is not None and reach is not None:
                lo = max(prev_f + 1, f - 2)
                hi = min(next_f - 1, n - 1, f + 2)
                side = int(np.argmax(reach[f]))
                side_reliable = reach[f, side] >= 0.30 and abs(np.diff(reach[f])[0]) >= 0.10
                if lo <= hi and side_reliable:
                    cand = np.arange(lo, hi + 1)
                    sw_peak = swing_z[cand, side]
                    best_c = int(cand[int(np.argmax(sw_peak))])
                    if float(sw_peak.max()) >= min_swing_z:
                        f_vis = best_c
        prev_f = f_vis
        aligned.append(
            dict(
                ev,
                frame=int(f_vis),
                time_s=float(t[f_vis]),
                peak_frame=int(ev.get("peak_frame", f)),
                peak_time_s=float(ev.get("peak_time_s", t[f])),
            )
        )
    return aligned


def detect(times_s, xy_px, image_size, *, model=None, extra_boost=None, timing="bfmd", swing_z=None,
           reach=None):
    """Detect racket contacts on native clock. timing='bfmd' (peak) or 'visual'."""
    if model is None:
        model = load_model()
    preds = score_track(times_s, xy_px, image_size, model)
    scores = composite_scores(
        preds,
        bounce_weight=float(model["bounce_weight"]),
        live_weight=float(model["live_weight"]),
        serve_boost=float(model["serve_boost"]),
        extra_boost=extra_boost,
    )
    events = decode_events(
        times_s,
        scores,
        preds,
        score_cutoff=float(model["score_cutoff"]),
        separation_s=float(model["separation_s"]),
        offset_gain=float(model["offset_gain"]),
    )
    if timing == "visual":
        events = align_visual_contacts(times_s, preds["clean_seen"], events, swing_z=swing_z, reach=reach)
    elif timing != "bfmd" and timing != "peak":
        raise ValueError("Expected timing in {'bfmd', 'peak', 'visual'}")
    return events
