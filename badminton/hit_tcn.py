"""Temporal-convolution contact detector operating separately on supported track segments."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import hit_detector


RATE = 30.
CHANNELS = 48
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "results/hit_detection/temporal_conv.npz"


class ContactTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Conv1d(2 * hit_detector.FEATURE_COUNT, CHANNELS, 1)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv1d(CHANNELS, CHANNELS, 3, dilation=dilation, padding=dilation),
            nn.SiLU(), nn.Conv1d(CHANNELS, CHANNELS, 1),
        ) for dilation in (1, 2, 4))
        self.output = nn.Conv1d(CHANNELS, 1, 1)

    def forward(self, x, mask):
        x = torch.nn.functional.silu(self.project(x)) * mask
        for block in self.blocks:
            x = torch.nn.functional.silu(x + block(x)) * mask
        return self.output(x).squeeze(1)


def segments(times, xy, size):
    """Resample each locally observed run to 30 Hz using the nearest source-frame features."""
    times = np.asarray(times, dtype=float)
    features, eligible = hit_detector.temporal_features(times, xy, size)
    rows = np.flatnonzero(np.isfinite(features[:, 0]))
    gaps = (np.diff(rows) > 1) | (np.diff(times[rows]) > hit_detector.MAX_GAP_S)
    for run in np.split(rows, np.flatnonzero(gaps) + 1):
        if not len(run):
            continue
        local = times[run] - times[run[0]]
        # Preserve both endpoints; never include a sample beyond this run.
        grid = np.linspace(0, local[-1], max(2, int(round(local[-1] * RATE)) + 1))
        index = np.searchsorted(local, grid).clip(1, len(run) - 1)
        nearest = index - (grid - local[index - 1] < local[index] - grid)
        yield run, local, grid, features[run[nearest]], eligible[run], eligible[run[nearest]]


def normalized(features, model):
    observed = np.isfinite(features)
    centered = np.clip((features - model["center"]) / model["scale"], -8., 8.)
    return np.concatenate([np.where(observed, centered, 0.), observed], axis=1).astype(np.float32)


def load_model(path=DEFAULT_MODEL, device="cpu"):
    with np.load(path, allow_pickle=False) as source:
        if int(source["version"]) != 1 or int(source["feature_count"]) != hit_detector.FEATURE_COUNT:
            raise ValueError("Incompatible contact-convolution feature schema")
        model = {key: source[key] for key in ("center", "scale", "separation_s", "score_cutoff")}
        network = ContactTCN()
        network.load_state_dict({key: torch.from_numpy(source["param_" + key]) for key in network.state_dict()})
    model["network"] = network.to(device).eval()
    return model


@torch.inference_mode()
def score_segments(times, runs, model):
    scores = np.zeros(len(times))
    network = model["network"]
    device = next(network.parameters()).device
    for run, local, grid, raw, eligible, _ in runs:
        inp = torch.from_numpy(normalized(raw, model).T.copy()).unsqueeze(0).to(device)
        mask = inp.new_ones((1, 1, len(grid)))
        values = network(inp, mask).sigmoid().cpu().numpy()[0]
        scores[run] = np.where(eligible, np.interp(local, grid, values), 0.)
    return scores


def detect(times_s, xy_px, image_size, *, model=None):
    if model is None:
        model = load_model()
    times = np.asarray(times_s, dtype=float)
    scores = score_segments(times, segments(times, xy_px, image_size), model)
    peaks = hit_detector.ranked_peaks(times, scores, float(model["separation_s"]))
    return [dict(frame=i, time_s=float(times[i]), score=float(scores[i]))
            for i in sorted(peaks) if scores[i] >= float(model["score_cutoff"])]
