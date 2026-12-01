"""Plot the full original event clock of the first historical independent clip."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from badminton.event_scores import match_times
from scripts.evaluate_hit_video import HISTORICAL, read
from scripts.stage75_real import OUT, output_file


def main():
    tag, mode = "match1_1_01_00", "deployment"
    ref = read(OUT / "per-rally.json")[mode][tag]
    times = np.asarray(read(output_file(tag, mode))["times_s"])
    truth = np.asarray(ref["reference_hit_s"])
    new_frames = read(HISTORICAL)["historical"]["clips"][mode][tag]["detected_frames"]
    old = read(output_file(tag, mode, "audio"))["selected_event_times_s"]
    fig, ax = plt.subplots(figsize=(10, 3.4), layout="constrained")
    ax.axvspan(times[0], truth[0], color="#eff1ed")
    ax.text(truth[0] / 2, 2.35, "Before serve", ha="center", color="#555")
    for hit in truth:
        ax.vlines(hit, -.15, 2.12, linewidth=.7, color="#c7cfcd", zorder=1)
    ax.scatter(truth, np.full(len(truth), 2), marker="|", color="#263640", s=145, linewidths=2)
    for y, predictions in ((1, np.asarray(old)), (0, times[new_frames])):
        pairs = match_times(truth, predictions, .1)
        paired = np.zeros(len(predictions), dtype=bool)
        paired[[j for _, j in pairs]] = True
        ax.scatter(predictions[paired], np.full(paired.sum(), y), s=32, color="#087976",
                   label="Matched within 100 ms" if y else None, zorder=3)
        ax.scatter(predictions[~paired], np.full((~paired).sum(), y), s=38, marker="x",
                   color="#bc4d30", label="Extra detection" if y else None, zorder=3)
    ax.annotate("Serve missed", xy=(truth[0], 0), xytext=(truth[0]-.5, -.48), ha="right",
                color="#3a4547", arrowprops=dict(arrowstyle="->", color="#48595b"))
    ax.set(yticks=[0, 1, 2], yticklabels=["Temporal model", "Stage 7.5", "Reference"],
           xlim=(times[0], times[-1]), ylim=(-.64, 2.63), xlabel="Original video time (s)")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.24), frameon=False, ncol=2, fontsize=9)
    ax.set_title("Match 1  /  Rally 1–0", loc="left", pad=15)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=9)
    fig.savefig(HISTORICAL.parent / "serve-timeline.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
