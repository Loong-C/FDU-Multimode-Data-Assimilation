"""Score the action prior on identical source times and separate source-pixel references."""

from collections import Counter

import numpy as np
from badminton.camera import Camera
from scripts.depth2_broadcast_recovery_score import labels
from scripts.depth4_action_fit import observations
from scripts.depth4_shot_labels import (
    CFG,
    DEST,
    RAW,
    csv_rows,
    event_digest,
    published_events,
    read_json,
    write_json,
)


def movement(b, a, center, ids):
    if not ids.any():
        return None
    r, s = b[ids], a[ids]
    delta = s - r
    ray = (r - center) / np.linalg.norm(r - center, axis=1)[:, None]
    along = np.sum(delta * ray, axis=1)
    cross = delta - along[:, None] * ray
    norm = np.linalg.norm(delta, axis=1)
    return dict(
        xyz_sse=float(norm @ norm),
        radial_sse=float(along @ along),
        xyz_rms=float(np.sqrt(np.mean(norm**2))),
        radial_rms=float(np.sqrt(np.mean(along**2))),
        xyz_p90=float(np.quantile(norm, 0.9)),
        radial_p90=float(np.quantile(abs(along), 0.9)),
        xyz_max=float(norm.max()),
        radial_max=float(np.max(abs(along))),
        transverse_rms=float(np.sqrt(np.mean(np.sum(cross**2, axis=1)))),
    )


def ref_metrics(mask, reference, cam, nom):
    panel = mask & np.isfinite(reference).all(1)
    vis = {m: panel & np.isfinite(v).all(1) for m, v in nom.items()}
    common = vis["body"] & vis["action"]
    out = dict(
        panel=int(panel.sum()),
        common=int(common.sum()),
        available={m: int(x.sum()) for m, x in vis.items()},
    )
    for m, v in nom.items():
        if common.any():
            err = cam.project(v[common]) - reference[common]
            out[m] = dict(
                sse=float(np.square(err).sum()),
                rmse_px=float(np.sqrt(np.square(err).sum() / common.sum())),
            )
        else:
            out[m] = None
    return out


def score(tag):
    data = observations(tag)
    cam = Camera.from_dict(data["camera"])
    t = np.array(data["times_s"])
    hit = data["variants"]["original"]["contacts"]
    active = (t >= hit[0]["time_s"] - 1e-7) & (t <= data["terminal"]["time_s"] + 1e-7)
    reads = {m: read_json(DEST / "fits" / f"{tag}-{m}.json") for m in ("body", "action")}
    events = published_events(tag, data)
    assert all(r["source_action_sequence_sha256"] == event_digest(events) for r in reads.values())
    f = {m: dict(np.load(DEST / "fits" / f"{tag}-{m}.npz")) for m in reads}
    nom = {m: r["nominal_0"] for m, r in f.items()}
    both = np.isfinite(nom["body"]).all(1) & np.isfinite(nom["action"]).all(1) & active
    uv, sparse = labels(tag, len(t))
    score = dict(
        contact_n=len(hit),
        labelled=sum(e["group"] is not None for e in events),
        sources=dict(Counter(str(e["source_type"]) for e in events)),
        active=int(active.sum()),
        nominal_available={m: int((active & np.isfinite(a).all(1)).sum()) for m, a in nom.items()},
        nominal_common=int(both.sum()),
        nominal_method_difference=movement(nom["body"], nom["action"], cam.center, both),
        heldout=ref_metrics(active & (np.arange(len(t)) % 4 == 2), uv, cam, nom),
        sparse_review=ref_metrics(active, sparse, cam, nom),
        native_reference=(
            "publisher manual" if tag.startswith("fuzhou") else "publisher TrackNet model"
        ),
        challenges={},
    )
    if tag.startswith("fuzhou"):
        s = list(map(int, tag.split("_")[-2:]))
        rows = [
            r
            for r in csv_rows(RAW / "set3.csv")
            if list(map(int, (r["roundscore_A"], r["roundscore_B"]))) == s
        ]
        assert len(rows) == len(hit)
        masked = np.array([e["group"] is not None for e in events])
        valid = np.logical_and.reduce(
            [np.array(reads[m]["results"]["nominal_0"]["status"]) == "ok" for m in f]
        )
        y = np.array([int(float(r["hit_height"])) == 1 for r in rows])
        idx = masked & valid
        score["source_code_agreement"] = dict(
            n=int(idx.sum()),
            **{
                m: int(
                    ((arr["nominal_0_contacts"][:, 2] > CFG["net_threshold_m"])[idx] == y[idx]).sum()
                )
                for m, arr in f.items()
            },
        )
    for pattern in CFG["challenges"]:
        for amp in CFG["amplitudes_px"]:
            k = f"{pattern}_{amp}"
            pa = {m: r[k] for m, r in f.items()}
            avail = {
                m: active & np.isfinite(nom[m]).all(1) & np.isfinite(v).all(1) for m, v in pa.items()
            }
            common = avail["body"] & avail["action"]
            row = dict(n=int(common.sum()), available={m: int(i.sum()) for m, i in avail.items()})
            for m, v in pa.items():
                meta = reads[m]["results"][k]
                row[m] = movement(nom[m], v, cam.center, common)
                idxs = np.array(meta["training_frame_ids"], int)
                j = meta["stroke_0based"]
                lo, hi = hit[0]["time_s"], data["terminal"]["time_s"]
                if j is not None:
                    lo = hit[j]["time_s"]
                    hi = hit[j + 1]["time_s"] if j + 1 < len(hit) else hi
                row[m + "_actual_changed_train_n"] = int(
                    np.sum((t[idxs] >= lo) & (t[idxs] < (hi if j is not None else hi + 1e-9)))
                )
            score["challenges"][k] = row
    return score


def main():
    trials = {t: score(t) for t in CFG["rallies"]}
    by_amplitude = {}
    for a in CFG["amplitudes_px"]:
        candidates = [r["challenges"][f"{p}_{a}"] for r in trials.values() for p in CFG["challenges"]]
        rows = [
            r
            for r in candidates
            if r["n"] and min(r[m + "_actual_changed_train_n"] for m in ("body", "action"))
        ]
        count = sum(r["n"] for r in rows)
        pooled = {
            m: dict(
                xyz_rms=float(np.sqrt(sum(r[m]["xyz_sse"] for r in rows) / count)),
                radial_rms=float(np.sqrt(sum(r[m]["radial_sse"] for r in rows) / count)),
                largest_single_point_m=max(r[m]["xyz_max"] for r in rows),
            )
            for m in ("body", "action")
        }
        by_amplitude[str(a)] = dict(
            cells=len(rows),
            all_cells=len(candidates),
            frame_comparisons=count,
            pooled=pooled,
            improved={
                k: sum(r["action"][k] < r["body"][k] for r in rows)
                for k in ("xyz_rms", "radial_rms", "radial_p90", "xyz_max")
            },
        )
    write_json(DEST / "scores.json", dict(rallies=trials, finite=by_amplitude))
    for tag, result in trials.items():
        print(tag, result["labelled"], result["nominal_common"], result["heldout"], flush=True)
    print(by_amplitude)


if __name__ == "__main__":
    main()
