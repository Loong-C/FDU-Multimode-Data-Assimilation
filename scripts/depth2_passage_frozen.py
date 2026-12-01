"""Post-confirmation audit using the original frozen feet-only reconstruction entry point."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.reconstruct_rally import reconstruct
from scripts.depth2_broadcast_passage import (
    DEST,
    ROOT,
    SOURCES,
    crossing,
    digest,
    inspect,
    read_json,
    store,
    write_json,
)


def compare(item):
    tag = item["id"]
    data_path = DEST / "inputs" / (tag + ".json")
    data = read_json(data_path)
    entry = data["variants"]["original"]
    mask = np.asarray(data["fit_mask"], bool)
    t = np.asarray(data["times_s"])
    term = data["terminal"]
    bundle = dict(
        camera=data["camera"],
        times_s=data["times_s"],
        uv=data["uv"],
        contacts=entry["contacts"],
        feet_xy_m=[r["foot_xy"] or [None, None] for r in entry["rows"]],
        terminal=term,
        source="Same automatic observations, AI-reviewed event windows; historical feet-only estimator.",
    )
    v4 = read_json(DEST / "fits" / f"{tag}-known_returns.json")
    rows = {}
    for method in ("original", "original_with_new_ground_mask"):
        if method.endswith("ground_mask") and term["kind"] != "ground":
            continue
        used = mask.copy()
        if method.endswith("ground_mask"):
            used &= t <= term["time_s"] - 2 * term["sigma_s"] + 1e-8
        with threadpool_limits(limits=1):
            # Direct public Stage 7A entry, including its default k, robust loss and 180-evaluation cap.
            fit = reconstruct(dict(bundle, fit_mask=used.tolist()))
        fit["net"] = [
            (
                crossing(np.array(fit["launches"][j]), fit["k_m_inv"][j], dt)
                if fit["segment_status"][j] == "ok"
                else dict(status="unavailable")
            )
            for j, dt in enumerate(np.diff(fit["contact_times_s"]))
        ]
        fit["training_frame_ids"] = np.flatnonzero(fit["fit_mask"]).tolist()
        fit.update(
            contacts=entry["contacts"],
            reviewed_terminal=term,
            feet_xy_m=bundle["feet_xy_m"],
            video_sha256=item["video_sha256"],
        )
        store(DEST / "supplement" / f"{tag}-{method}.json", fit)
        row = inspect(
            data_path,
            item["normal_return_indices"],
            ROOT / item["video"],
            dict(baseline=fit, known_returns=v4),
        )
        row["training_frame_counts"] = dict(
            frozen=len(fit["training_frame_ids"]), v4=len(v4["training_frame_ids"])
        )
        row["original_optimizer_message"] = fit["optimizer_message"]
        rows[method] = row
    return tag, rows


if __name__ == "__main__":
    pred = read_json(DEST / "predictions.json")
    assert read_json(DEST / "confirmation.json")["predictions_sha"] == digest(DEST / "predictions.json")
    assert all(digest(DEST / "fits" / name) == h for name, h in pred["files"].items())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = dict(pool.map(compare, read_json(SOURCES)["clips"]))
    write_json(
        DEST / "supplement" / "scores.json",
        dict(
            chronology="Original unmodified feet-only comparison calculated after the V4 confirmation was scored.",
            predictions_sha=digest(DEST / "predictions.json"),
            rallies=rows,
        ),
    )
