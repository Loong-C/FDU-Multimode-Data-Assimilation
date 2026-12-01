"""Keep per-rally finite changes separate; four sign/axis challenges per magnitude."""
import csv
from collections import defaultdict

import matplotlib.pyplot as plt

from scripts.depth2_broadcast_features import OUT,read_json


def summarize():
    groups = defaultdict(list)
    for file in sorted(OUT.glob("stability-*.json")):
        for row in read_json(file)["rows"]:
            key = (row["tag"],row["model"],row["region"],abs(row["signed_amplitude_px"]))
            groups[key].append(row)
    output = []
    for (tag,model,region,amplitude), rows in sorted(groups.items()):
        assert len(rows) == 4
        item = dict(tag=tag,model=model,region=region,amplitude_px=amplitude,
                    active=rows[0]["active_n"],base_available=rows[0]["base_available"],
                    common_min=min(r["common"] for r in rows),common_max=max(r["common"] for r in rows),
                    available_min=min(r["available"] for r in rows),available_max=max(r["available"] for r in rows),
                    changed_centres=rows[0]["changed_training_centres"],
                    phases_tested=sum(r["phase_change"] is not None for r in rows),
                    phase_changes=sum(r["phase_change"] is True for r in rows))
        for metric in ("xyz_rms_m","xyz_p90_m","xyz_max_m","radial_rms_m","conditional_p90_radial_m",
                       "max_radial_m","transverse_p90_m","contact_p90_m","contact_max_m","neighbor_radial_p90_m"):
            item[metric] = max((r[metric] for r in rows if r.get(metric) is not None),default=None)
        output.append(item)
    with (OUT/"finite-by-rally.csv").open("w",newline="",encoding="utf8") as handle:
        writer = csv.DictWriter(handle,fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    fig,axes = plt.subplots(2,3,figsize=(12,6.8),sharey=True)
    sources = sorted({r["tag"] for r in output if r["model"]=="forearm_tip" and r["xyz_rms_m"] is not None})
    for ax,tag in zip(axes.flat,sources):
        for model,color in (("feet","#ab6930"),("wrist_v1","#516b8f"),("forearm_tip","#007c79")):
            for region,style in (("global","-"),("short_flight","--")):
                rows=[r for r in output if (r["tag"],r["model"],r["region"])==(tag,model,region)]
                ax.plot([r["amplitude_px"] for r in rows],[r["conditional_p90_radial_m"] for r in rows],
                        style,color=color,marker="o",markersize=3,label=model+", "+region)
        ax.set(xticks=[1,2,3],title=tag,xlabel="Displacement (px)")
        ax.grid(alpha=.2)
    for ax in axes[:,0]:
        ax.set_ylabel("Max directional P90 |radial change| (m)")
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="lower center",frameon=False)
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(OUT/"finite-changes.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    summarize()
