"""Compare the original 12-epoch policy on the two discrepant validation groups."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from badminton import hit_rally_model as rally
from badminton.event_scores import event_metrics
from scripts import train_hit_rally as training
from scripts.probe_hit_decoder_grid import KEYS, ROOT, WEIGHTS
from scripts.stage7_fetch_tracknet import digest
from scripts.train_hit_detector import STRESS_SEED, perturb_track


def run():
    filename, expected = WEIGHTS["frame12"]
    path = ROOT / "results/hit_detection" / filename
    assert digest(path) == expected and torch.cuda.is_available()
    torch.set_num_threads(2)
    models = {d: rally.load_model(path, device=d) for d in ("cpu", "cuda")}
    policy = {k: float(models["cpu"][k]) for k in KEYS}
    records = [
        training.pad_missing_context(r, before_s=models["cpu"]["pre_serve_window_s"] + 0.25)
        for r in training.iter_rich_rallies("validation")
    ]
    rng = np.random.default_rng(STRESS_SEED)
    groups = {
        "native": [r for r in records if r["match"] == "china_wang_antonsen"],
        "stress": [
            s
            for s in (dict(r, xy_px=perturb_track(r, rng)) for r in records)
            if s["match"] == "malaysia_shi_antonsen"
        ],
    }
    keys = ("p_hit", "p_serve", "p_bounce", "p_live", "offset_s", "composite")
    output = dict(
        model_sha256=expected,
        policy=policy,
        torch_version=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        groups={},
        matmul_precision=torch.get_float32_matmul_precision(),
        script_lf_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    )
    for group, rows in groups.items():
        deltas = {k: 0.0 for k in keys}
        diffs, totals = [], {d: {ms: np.zeros(3, int) for ms in (50, 100)} for d in models}
        for record in rows:
            times = record["times_s"]
            heads, events = {}, {}
            for d, model in models.items():
                h = rally.score_track(times, record["xy_px"], record["image_size"], model)
                h["composite"] = rally.composite_scores(
                    h, **{k: policy[k] for k in ("bounce_weight", "live_weight", "serve_boost")}
                )
                heads[d] = h
                events[d] = rally.decode_events(
                    times,
                    h["composite"],
                    h,
                    **{k: policy[k] for k in ("score_cutoff", "separation_s", "offset_gain")}
                )
                for ms in totals[d]:
                    m = event_metrics(record["hits_s"], [e["time_s"] for e in events[d]], ms / 1000.0)
                    totals[d][ms] += [m[k] for k in ("tp", "fp", "fn")]
            assert np.array_equal(heads["cpu"]["eligible"], heads["cuda"]["eligible"])
            for k in keys:
                deltas[k] = max(deltas[k], float(np.max(np.abs(heads["cpu"][k] - heads["cuda"][k]))))
            pairs = {d: {(e["frame"], e["peak_frame"]) for e in ev} for d, ev in events.items()}
            changed = sorted(pairs["cpu"] ^ pairs["cuda"])
            if changed:
                discrepancies = []
                for f, peak in changed:
                    discrepancies.append(
                        dict(
                            frame=f,
                            peak=peak,
                            peak_time_s=float(times[peak]),
                            present_on=[d for d in pairs if (f, peak) in pairs[d]],
                            peak_heads={d: {k: float(h[k][peak]) for k in keys} for d, h in heads.items()},
                            nearest_reference_time_s=float(
                                min(record["hits_s"], key=lambda rt: abs(rt - times[f]))
                            ),
                        )
                    )
                diffs.append(dict(id=str(record.get("id")), match=record["match"], events=discrepancies))
        output["groups"][group] = dict(
            rallies=len(rows),
            match=rows[0]["match"],
            head_max_abs_delta=deltas,
            changed=diffs,
            totals={d: {ms: v.tolist() for ms, v in counts.items()} for d, counts in totals.items()},
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/work/hit_decoder_fine/frame12/device-audit.json"
    )
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["groups"]), flush=True)
