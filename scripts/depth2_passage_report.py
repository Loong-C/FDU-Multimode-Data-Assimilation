"""Verify the served source-clock replays and summarize the sealed passage comparison."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from badminton.court import net_height, NET_DEPTH
from badminton.posterior import flight_states
from badminton.replay import Library
from scripts.depth2_broadcast_passage import DEST, ROOT, SOURCES, digest, read_json, write_json


def endpoint(fit, goal):
    if not fit["launches"] or fit["segment_status"][-1] != "ok":
        return None
    t = fit["terminal_time_s"]
    if t is None:
        return None
    dt = t - fit["contact_times_s"][-1]
    p = flight_states(fit["launches"][-1], [dt], fit["k_m_inv"][-1])[0, :3]
    report = dict(
        type=goal["kind"],
        model_time_s=t,
        annotated_time_s=goal["time_s"],
        delta_s=t - goal["time_s"],
        position_m=p.tolist(),
    )
    if goal["kind"] == "net":
        h = net_height(p[1])
        report.update(
            plane_distance_m=abs(float(p[0])),
            local_top_m=h if np.isfinite(h) else None,
            within_mesh_yz=bool(np.isfinite(h) and h - NET_DEPTH <= p[2] <= h),
        )
    return report


def main():
    score = read_json(DEST / "confirmation.json")
    assert score["predictions_sha"] == digest(DEST / "predictions.json")
    ids = {s["id"]: s for s in read_json(SOURCES)["clips"]}
    figure, axes = plt.subplots(1, len(ids), figsize=(10.5, 4.2), layout="constrained", squeeze=False)
    rows = {}
    with TemporaryDirectory() as tmp:
        library = Library(Path(tmp))
        for ax, rec in zip(axes[0], score["rows"]):
            tag = rec["tag"]
            item = ids[tag]
            doc = library.replay(tag)
            assert doc.get("video"), doc.get("videoError")
            assert doc["videoSha256"] == item["video_sha256"]
            verify_js = """import {validateReplay} from './badminton/replay_web/playback.js';
            import {readFileSync} from 'node:fs';
            validateReplay(JSON.parse(readFileSync(0, 'utf8')));"""
            subprocess.run(
                ["node", "--input-type=module", "-e", verify_js],
                cwd=ROOT,
                check=True,
                input=json.dumps(doc, ensure_ascii=False).encode("utf8"),
            )
            arms = {}
            x = np.arange(1, len(rec["known"]) + 1)
            for arm, color, marker, title in (
                ("baseline", "#3a7194", "o", "Same-input baseline"),
                ("known_returns", "#a14a16", "s", "Known normal returns"),
            ):
                fit = read_json(DEST / "fits" / f"{tag}-{arm}.json")
                v = next(v for v in doc["variants"] if v["id"] == "depth2-passage-" + arm)
                t = np.array(fit["times_s"])
                np.testing.assert_array_equal(doc["times"], t)
                xyz = np.array(fit["position_m"], float)
                rendered = np.array([p for s in v["segments"] for p in s["points"]], float).reshape(-1, 4)
                ii = np.isfinite(xyz).all(1)
                np.testing.assert_array_equal(rendered[:, 0], t[ii])
                np.testing.assert_allclose(rendered[:, 1:], xyz[ii], atol=1e-10)
                margins = [fit["net"][j].get("clearance_m") for j in rec["known"]]
                series = np.asarray(margins, float)
                ax.plot(x, series, marker=marker, color=color, label=title, markersize=5, linewidth=1.4)
                # Missing crossings have no scalar net clearance: display them on the x axis.
                gone = x[~np.isfinite(series)]
                if len(gone):
                    ax.scatter(
                        gone,
                        np.full(len(gone), 0.04),
                        transform=ax.get_xaxis_transform(),
                        color=color,
                        marker="x",
                        s=35,
                        label=title + " / no valid crossing",
                    )
                m = rec["methods"][arm]
                terminal = endpoint(fit, fit["reviewed_terminal"])
                if terminal is not None:
                    lo, hi = item["terminal"]["range_inclusive"]
                    terminal["source_frame_bounds"] = [lo, hi]
                    terminal["source_time_bounds_s"] = [float(t[lo]), float(t[hi])]
                    stamp = terminal["model_time_s"]
                    terminal["outside_window_s"] = float(max(t[lo] - stamp, 0.0, stamp - t[hi]))
                arms[arm] = dict(
                    points_rendered=len(rendered),
                    active_source_frames=m["active_valid"],
                    panel_valid=m["panel_valid"],
                    common_rmse_px=(
                        float(np.sqrt(m["common_sse"] / rec["common"])) if rec["common"] else None
                    ),
                    studied_returns=len(x),
                    certified_above=m["directed_with_margin"],
                    net_clearance_m=margins,
                    terminal=terminal,
                    selected_start=fit.get("selected_start"),
                    attempts=fit.get("passage_attempts", []),
                )
            ax.axhline(0, color="#232323", lw=0.9)
            ax.set(
                xlabel="Confirmed return (stroke number)",
                ylabel="Height above local net top (m)",
                title=Path(item["video"]).stem.replace("_", "–"),
                xticks=x,
            )
            ax.grid(axis="y", alpha=0.22)
            rows[tag] = dict(
                clip_frames=len(doc["times"]),
                active_frames=rec["active"],
                planned_panel=rec["panel_n"],
                common=rec["common"],
                passed=rec["pass_all"],
                ratio=rec["pixel_ratio"],
                methods=arms,
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=3, fontsize=8)
    figure.savefig(DEST / "net-clearance.png", dpi=165)
    plt.close(figure)
    write_json(DEST / "replay-audit.json", dict(predictions_sha=score["predictions_sha"], rallies=rows))
    for name, r in rows.items():
        print(name, r["passed"], r["common"], r["ratio"], r["methods"]["known_returns"]["terminal"])


if __name__ == "__main__":
    main()
