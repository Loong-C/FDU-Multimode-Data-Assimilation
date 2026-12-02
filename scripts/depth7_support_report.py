"""Paired outcomes and visual diagnostics for the conditional foot-height experiment."""
from hashlib import sha256
import json

from matplotlib.figure import Figure
import numpy as np

from badminton.reconstruct import write_json
from scripts.depth7_ground_support import CONFIG,DEST,ROOT


def main():
    base=json.loads((DEST/"full/rows.json").read_text())
    support=json.loads((DEST/"competing-heights.json").read_text())
    targets=json.loads((DEST/"same-height-family.json").read_text())
    known=json.loads((ROOT/"results/depth4/pixel-audit/runs.json").read_text())
    old={(r["seed"],r["direction_source"],r["sign"]):r for r in known if
         r["method"]=="feet_posture_white" and r["amplitude_px"]==3}
    deltas=[]
    for r in base["challenge"]:
        if r["model"]=="selected":
            q=old[r["seed"],r["source"],r["sign"]]
            assert r["planned"]==r["own"]==r["change"]["count"]==q["common"]
            deltas.append(abs((r["change"]["xyz_sse"]/r["change"]["count"])**.5-q["path_change_rms_m"]))
    assert len(deltas)==12 and max(deltas)<1e-8
    paired={}
    draw=np.random.default_rng(838405).integers(0,24,(10000,24))
    for sc in ("manual_clean","combined"):
        def units(model):
            rs=sorted((r for r in base["nominal"] if r["model"]==model and r["scenario"]==sc),key=lambda q:q["seed"])
            assert len(rs)==24
            return np.array([[x["whole"]["xyz_sse"],x["whole"]["count"]] for x in rs])
        def rms(v):
            return np.sqrt(np.sum(v[...,0],axis=-1)/np.sum(v[...,1],axis=-1))
        a,b=units("reach_broad"),units("reach_step_support")
        paired[sc]=dict(change_m=float(rms(b)-rms(a)),paired_95_seed_bootstrap_m=np.quantile(
            rms(b[draw])-rms(a[draw]),[.025,.975]).tolist())
    sources=[CONFIG,ROOT/"results/depth7/player-cache/inventory.json",
             ROOT/"results/depth5/hard-passage/strict-pair-certificate.json",
             ROOT/"results/depth5/hard-passage/strict-pair-certificate-exact-grid.json"]
    write_json(DEST/"verification.json",dict(selected_3px_cells=len(deltas),max_reference_difference_m=max(deltas),
        paired_step_support_minus_broad=paired,inputs_lf_sha256={p.relative_to(ROOT).as_posix():
            sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in sources}))
    fig=Figure(figsize=(10,3.7),layout="constrained")
    left,right=fig.subplots(1,2)
    strongest=support["manual_clock"]["3"]
    for j in range(3):
        for index,(c,dy) in enumerate((("#8d552a",.08),("#235f86",-.08))):
            lo,hi=strongest["allowable_elevations_m"][index][j]
            left.plot([lo,hi],[j+dy,j+dy],color=c,marker="|",markersize=10,lw=3,
                      label=("Trajectory A" if index==0 else "Trajectory B") if j==0 else None)
    left.set(yticks=[0,1,2],yticklabels=["First","Second","Third"],ylim=(2.4,-.4),xlim=(-.015,.365),
             xlabel="Allowable foot-marker elevation (m)",title="3 px manual-clock pair")
    left.legend(fontsize=8)
    for name,label in (("unrestricted","Original reach"),("common_height_exists","Identical unknown height"),
                       ("step_sensor_interval","Step / foot changes"),("ideal_sensor_interval","Ideal support frames"),
                       ("exact_simulator_heights","Exact 3 heights (oracle)")):
        vals=[targets["best_at_each_budget"][name][str(b)]["separation_rms_m"] for b in (1,2,3)]
        right.plot([1,2,3],vals,"o-",label=label)
    right.set(xticks=[1,2,3],xlabel="Maximum error per pixel measurement (px)",
              ylabel="Largest candidate separation (m RMS)",title="13 feasible continuous candidate paths")
    right.legend(fontsize=7)
    fig.savefig(DEST/"support-geometry.png",dpi=150)


if __name__=="__main__":
    main()
