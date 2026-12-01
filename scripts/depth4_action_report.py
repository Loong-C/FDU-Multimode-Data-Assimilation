"""Check inputs and the action gradient; visualize transfer and per-rally sensitivity."""

from hashlib import sha256

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.depth4_action_fit import ActionEvidence, observations
from scripts.depth4_shot_labels import CFG, DEST, ROOT, TRAIN, published_events, read_json, write_json


def main():
    training = read_json(DEST / "training.json")
    for name, h in training["source_sha"].items():
        assert sha256((TRAIN / name).read_bytes()).hexdigest() == h
    cal = training["prior"]
    test = read_json(DEST / "fuzhou-height-audit.json")["counts"]
    results = read_json(DEST / "scores.json")["rallies"]
    nfits = 0
    worst = 0.0
    for tag in CFG["rallies"]:
        obs = observations(tag)
        events = published_events(tag, obs)

        def empty(p):
            return np.array([], int), np.array([]), np.empty((0, 3))

        fun = ActionEvidence(empty, events, cal)
        xyz = np.zeros((len(events), 3))
        xyz[:, 2] = np.linspace(0.4, 3.3, len(events))
        idx, val, grad = fun(xyz)
        assert np.isfinite(val).all() and np.isfinite(grad).all()
        step = np.zeros_like(xyz)
        step[:, 2] = 1e-5
        fd = (fun(xyz + step)[1] - fun(xyz - step)[1]) / 2e-5
        worst = max(worst, float(np.max(abs(fd - grad[:, 2]))))
        for m in ("action", "body"):
            r = read_json(DEST / "fits" / f"{tag}-{m}.json")["results"]
            with np.load(DEST / "fits" / f"{tag}-{m}.npz") as arr:
                for name, row in r.items():
                    assert not any(i % 4 == 2 for i in row["training_frame_ids"])
                    assert arr[name].shape == (len(obs["times_s"]), 3)
                    assert arr[name + "_times"].shape == (len(events),)
                    assert np.all(np.diff(arr[name + "_times"]) > 0)
                    nfits += 1
    assert nfits == 84 and worst < 1e-6
    files = (
        "configs/depth4/action.json",
        "scripts/depth4_shot_labels.py",
        "scripts/depth4_action_fit.py",
        "scripts/depth4_action_score.py",
        "badminton/rally.py",
        "badminton/depth2_broadcast_pose.py",
    )
    write_json(
        DEST / "integrity.json",
        dict(
            fits_checked=nfits,
            maximum_gradient_error=worst,
            sources={
                p: sha256((ROOT / p).read_text(encoding="utf8").encode()).hexdigest() for p in files
            },
        ),
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
    keys = sorted(CFG["groups"], key=lambda k: cal["groups"][k]["p"])
    for i, k in enumerate(keys):
        a = cal["groups"][k]
        b = test["groups"][k]
        f = a["high"] / a["n"]
        g = b["high"] / b["n"]
        ax.plot([f, g], [i, i], color="#bbc2c6", zorder=1)
        ax.scatter(f, i, color="#287182", zorder=2, label="Five training matches" if i == 0 else None)
        ax.scatter(
            g, i, color="#aa4d22", marker="D", zorder=3, label="Fuzhou 2019" if i == 0 else None
        )
    ax.set(
        xlim=(-0.05, 1.05),
        yticks=np.arange(len(keys)),
        yticklabels=[k.replace("_", " ") for k in keys],
        xlabel="Fraction with published height code 1",
        title="Does stroke type transfer?",
    )
    ax.legend(loc="center right", fontsize=8)
    cases = list(CFG["rallies"])
    for i, k in enumerate(cases):
        d = results[k]["challenges"]
        for j, (p, c, mk) in enumerate(
            (("whole_vertical", "#287182", "o"), ("short_horizontal", "#aa4d22", "D"))
        ):
            row = d[f"{p}_3"]
            delta = 100 * (row["action"]["radial_rms"] / row["body"]["radial_rms"] - 1)
            bx.scatter(
                delta,
                i + (j - 0.5) * 0.16,
                color=c,
                marker=mk,
                label=p.replace("_", " ") if i == 0 else None,
            )
    bx.axvline(0, color=".45", lw=0.9)
    names = ["Fuzhou 3–2–0", "Fuzhou 3–7–5", "Petronas", "Yonex", "Victor", "Kapal"]
    bx.set(
        yticks=np.arange(len(cases)),
        yticklabels=names,
        xlabel="Change in radial RMS response (%)",
        title="Response to 3 px movement",
    )
    bx.legend(loc="lower right", fontsize=8)
    for panel in (ax, bx):
        panel.grid(axis="x", alpha=0.23)
    fig.savefig(DEST / "action-transfer.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
