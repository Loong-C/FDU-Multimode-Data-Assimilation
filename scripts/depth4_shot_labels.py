"""Estimate ordinal contact-height information from other real ShuttleSet matches."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from scripts.depth2_broadcast_features import ROOT, read_json, write_json
from scripts.stage7c_reference import _labels

CFG = read_json(ROOT / "configs/depth4/action.json")
DEST = ROOT / "results/depth4/action"
RAW = ROOT / "data/raw/shuttleset"
TRAIN = ROOT / "data/raw/depth4/shuttleset"
GROUP = {name: g for g, names in CFG["groups"].items() for name in names}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def matches():
    return {int(r["id"]): r for r in csv_rows(RAW / "match.csv")}


def files(k):
    return [
        RAW / f"set{i}.csv" if k == 1 else TRAIN / f"{k}-set{i}.csv"
        for i in range(1, 1 + int(matches()[k]["set"]))
    ]


def training_records(k):
    out = []
    for p in files(k):
        for r in csv_rows(p):
            if r["hit_height"] == "":
                continue
            code = int(float(r["hit_height"]))
            if code not in (1, 2):
                raise ValueError(f"Unexpected source height code {code}")
            out.append((GROUP.get(r["type"]), float(code == 1), p.stem + "-" + r["rally"]))
    return out


def learn(records):
    pooled = Counter(y for g, y, r in records)
    prior = (pooled[1] + 0.5) / (sum(pooled.values()) + 1)
    groups = {}
    for g in CFG["groups"]:
        ys = [y for a, y, r in records if g == a]
        n = len(ys)
        groups[g] = dict(
            n=n,
            high=int(sum(ys)),
            p=(sum(ys) + CFG["prior_count"] * prior) / (n + CFG["prior_count"]),
        )
    return dict(n=len(records), high=int(pooled[1]), base=prior, groups=groups)


def audit_labels(rec, cal):
    groups = defaultdict(list)
    for g, y, r in rec:
        q = cal["groups"].get(g, {"p": cal["base"]})["p"]
        q = (1 - CFG["contamination"]) * q + CFG["contamination"] * cal["base"]
        groups[r].append([y, q, cal["base"]])
    stats = []
    for a in groups.values():
        y, p, b = np.asarray(a).T
        loss = lambda q: -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))
        stats.append([len(y), loss(b), loss(p), np.sum((b - y) ** 2), np.sum((p - y) ** 2)])
    n, lb, lp, bb, bp = np.sum(stats, axis=0)
    draws = np.random.default_rng(443027).integers(len(stats), size=(5000, len(stats)))
    sample = np.asarray(stats)[draws].sum(1)
    d = (sample[:, 2] - sample[:, 1]) / sample[:, 0]
    return dict(
        n=int(n),
        rallies=len(groups),
        unmapped=sum(g is None for g, y, r in rec),
        baseline_logloss=lb / n,
        action_logloss=lp / n,
        baseline_brier=bb / n,
        action_brier=bp / n,
        information_gain_bits=(lb - lp) / n / np.log(2),
        paired_rally_logloss_delta95=np.quantile(d, [0.025, 0.975]).tolist(),
    )


def published_events(tag, data):
    """The inference input is the action at registered contacts, never a target height class."""
    hits = data["variants"]["original"]["contacts"]
    t = np.asarray(data["times_s"])
    frames = [int(np.argmin(abs(t - h["time_s"]))) for h in hits]
    table = {}
    if tag.startswith("fuzhou"):
        meta = read_json(ROOT / "configs/stage7/real_events.json")[tag]
        score = list(map(int, tag.split("_")[-2:]))
        for r in csv_rows(RAW / "set3.csv"):
            if [int(r["roundscore_A"]), int(r["roundscore_B"])] == score:
                f = int(float(r["frame_num"])) - meta["shuttleset_offset"]
                assert f not in table
                table[f] = (r["type"], GROUP.get(r["type"]))
        assert set(table) == set(frames)
        if meta["opening"] == "left_censored_service":
            table[frames[0]] = (None, None)
    else:
        align = read_json(ROOT / "results/stage7c/reference/alignment.json")["clips"][tag]
        assert align["status"] == "ok" and align["n_frames"] == len(t)
        for f, ann in _labels(tag).items():
            i = f - align["source_start_frame"]
            if "hit" in ann and 0 <= i < len(t):
                labels = sorted(ann - {"hit"})
                assert len(labels) <= 1
                name = labels[0] if labels else None
                table[i] = (name, name if name in CFG["groups"] else None)
        assert set(table) == set(frames)
    return [dict(frame=f, source_type=table[f][0], group=table[f][1]) for f in frames]


def event_digest(events):
    return sha256(
        json.dumps(events, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def fetch():
    TRAIN.mkdir(parents=True, exist_ok=True)
    for k in CFG["training_match_ids"]:
        for i, path in enumerate(files(k), 1):
            url = f"https://raw.githubusercontent.com/wywyWang/CoachAI-Projects/{CFG['revision']}/ShuttleSet/set/{matches()[k]['video']}/set{i}.csv"
            if not path.exists():
                path.write_bytes(urlopen(url, timeout=30).read())
    sealed = DEST / "training.json"
    if sealed.is_file():
        for filename, digest in read_json(sealed)["source_sha"].items():
            assert sha256((TRAIN / filename).read_bytes()).hexdigest() == digest


def train():
    ids = CFG["training_match_ids"]
    data = {k: training_records(k) for k in ids}
    cal = learn([r for k in ids for r in data[k]])
    src = {p.name: sha256(p.read_bytes()).hexdigest() for k in ids for p in files(k)}
    by_match = {k: learn(r) for k, r in data.items()}
    loo = {
        k: audit_labels(data[k], learn([r for j, rr in data.items() if j != k for r in rr]))
        for k in ids
    }
    DEST.mkdir(parents=True, exist_ok=True)
    write_json(
        DEST / "training.json",
        dict(
            prior=cal,
            source_sha=src,
            development=by_match,
            leave_one_match_out=loo,
            revision=CFG["revision"],
            spec=CFG,
        ),
    )
    test = training_records(CFG["held_out_match_id"])
    write_json(
        DEST / "fuzhou-height-audit.json",
        dict(
            all=audit_labels(test, cal),
            counts=learn(test),
            source_sha={p.name: sha256(p.read_bytes()).hexdigest() for p in files(1)},
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fetch", "train"))
    if cli.parse_args().phase == "fetch":
        fetch()
    else:
        train()
