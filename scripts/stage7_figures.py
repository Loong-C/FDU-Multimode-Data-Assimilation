"""Plot the fixed component controls and the full audiovisual event timelines from sealed outputs."""
import matplotlib.pyplot as plt
import numpy as np
from badminton.real_shots import read_json
from badminton.reconstruct import ROOT


def components():
    folder=ROOT/"results/stage7b"
    records=read_json(folder/"comparison.json")
    paired=[r for r in records.values() if "assisted" in r]
    methods=["assisted","replace_centres","replace_camera","replace_feet","replace_events","pure_video"]
    names=["Assisted","Auto shuttle","Auto camera","Auto feet","Auto events","All automatic"]
    fig,(coverage,error)=plt.subplots(1,2,figsize=(10.5,4.0),layout="constrained")
    y=np.arange(len(names))
    for i,method in enumerate(methods):
        metrics=[r[method]["flight"] for r in paired]
        n=sum(v["predicted"] for v in metrics)
        total=sum(v["expected"] for v in metrics)
        rmse=(sum(v["sse"] for v in metrics)/n)**.5
        color="#a84d39" if method in ("replace_events","pure_video") else "#277571"
        coverage.barh(i,n/total,color=color)
        coverage.text(n/total+.025,i,f"{n}/{total}",va="center",fontsize=9)
        error.barh(i,rmse,color=color)
        error.text(rmse+1,i,f"{rmse:.1f}",va="center",fontsize=9)
    coverage.set(yticks=y,yticklabels=names,xlim=(0,1.3),xticks=[0,.25,.5,.75,1],
                 xlabel="Fraction of scheduled in-flight centres predicted")
    error.set(yticks=y,yticklabels=[],xlabel="RMSE where a prediction exists (native px)",xlim=(0,104))
    for ax in (coverage,error):
        ax.invert_yaxis()
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("One component replaced at a time on four paired rallies")
    fig.savefig(folder/"component-comparison.png",dpi=150)
    plt.close(fig)


def event_timeline():
    folder=ROOT/"results/stage7c"
    scores=read_json(folder/"comparison.json")
    fig,axes=plt.subplots(3,1,figsize=(11,6.9),layout="constrained")
    for ax,(tag,score) in zip(axes,scores.items()):
        path=read_json(folder/"rallies"/(tag+".json"))
        audio=read_json(folder/"audio"/(tag+".json"))
        layers=[("Human timeline",score["reference_hits"],"#242c35"),
                ("Visual candidates",[c["time_s"] for c in path["observations"]["contacts"]],"#287b78"),
                ("Audio peaks",[p["time_s"] for p in audio["candidates"]],"#b84f35"),
                ("Soft timing MAP",path["time_fusion"]["time_s"],"#5665a3")]
        for row,(_,t,col) in enumerate(layers):
            ax.vlines(t,row-.28,row+.28,color=col,linewidth=1.7)
        ax.set(yticks=range(4),yticklabels=[x[0] for x in layers],ylim=(3.55,-.55),
               xlim=(-.2,max(path["observations"]["times_s"])+.06))
        ax.set_title(tag,loc="left",fontsize=11)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x",alpha=.18)
    axes[-1].set_xlabel("Time from first video frame (s)")
    fig.suptitle("Full clip event times on three unseen BFMD broadcasts")
    fig.savefig(folder/"event-timelines.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    components()
    event_timeline()
