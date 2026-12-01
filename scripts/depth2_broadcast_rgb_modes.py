"""Separate foreground ROI movement, time-window freedom, and optimizer branches on a real counterexample."""
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_broadcast_pose import BodyContact
from badminton.rally import _initial_states,fit_rally
from badminton.reconstruct_rally import from_bundle
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_broadcast_features import CFG,OUT,read_json,source,write_json
from scripts.depth2_broadcast_modes import separation
from scripts.depth2_broadcast_rgb import DEST


def main():
    changes=read_json(DEST/"finite-refits.json")["changes"]
    row=max((r for r in changes if abs(r["amplitude_px"])==2),key=lambda r:r["p90_m"])
    assert row["region"]=="global"
    tag=row["tag"]
    a=source(tag)[0]
    feat=read_json(OUT/"features"/(tag+".json"))
    clock=np.array(a["times_s"])
    tau=np.array([h["time_s"] for h in feat["contacts"]])
    active=(clock>=tau[0]-1e-7)&(clock<=feat["terminal"]["time_s"]+1e-7)
    uv_ref,_=inputs_for_score(tag,feat)
    hold=active & np.isfinite(uv_ref).all(1) & (np.arange(len(clock))%4==2)
    weights=read_json(DEST/"selection.json")["weight"]
    shift=np.zeros(2,dtype=int)
    axis="uv".index(row["axis"])
    shift[axis]=row["amplitude_px"]
    with np.load(DEST/(tag+".npz")) as cache:
        k=np.flatnonzero(np.all(cache["offsets"]==shift,axis=1)).item()
        raw=cache["uv"]
        coords=[raw+weights*cache["delta"][0],raw+shift+weights*cache["delta"][k]]
    datasets=[]
    for uv in coords:
        bundle=dict(camera=a["camera"],times_s=clock,uv=uv,contacts=feat["contacts"],fit_mask=a["fit_mask"],
                    terminal=feat["terminal"],feet_xy_m=[r["foot_xy"] or [None,None] for r in feat["rows"]],source="single RGB estimate")
        cam,obs,mask=from_bundle(bundle)
        datasets.append((obs,mask))
    pose=BodyContact(cam,feat["rows"],"forearm_tip",CFG)
    fits={}
    traces=[]
    def solve(i,key,warm=None,estimate=True):
        obs,mask=datasets[i]
        f=fit_rally(cam,obs,mask,warm_start=warm,estimate_times=estimate,fixed_k=.217,max_nfev=180,contact_evidence=pose)
        fits[(i,key)]=f
        p,_=f.predict(clock)
        ok=hold&np.isfinite(p).all(1)
        err=cam.project(p[ok])-uv_ref[ok]
        traces.append(dict(input=i,method=key,cost=float(f.cost),status=f.segment_status,rmse_px=float(np.sqrt((err**2).sum()/len(err))),
                           panel_n=int(hold.sum()),predicted=int(ok.sum()),nfev=int(f.nfev),
                           hit_depths_m=np.linalg.norm(f.launches[:,:3]-cam.center,axis=1).tolist()))
        return f
    with threadpool_limits(limits=1):
        for i in range(2):
            obs,mask=datasets[i]
            solve(i,"cold")
            body=SimpleNamespace(launches=_initial_states(cam,obs,np.zeros_like(mask),feat["terminal"]["time_s"],.217),
                                 k=np.full(len(tau),.217),contact_times_s=tau)
            solve(i,"body_seed",body)
            fixed=solve(i,"fixed_clock",body,estimate=False)
            solve(i,"release_clock",fixed)
        for i in range(2):
            solve(i,"cross",fits[(1-i,"cold")])
    methods=("cold","body_seed","fixed_clock","release_clock","cross")
    comparisons={k:separation(fits[0,k],fits[1,k],clock,active,cam) for k in methods}
    winners=[]
    for i in range(2):
        key=min(("cold","body_seed","release_clock"),key=lambda k:fits[i,k].cost)
        winners.append(key)
    comparisons["best_independent"]=separation(fits[0,winners[0]],fits[1,winners[1]],clock,active,cam)
    write_json(DEST/"modes.json",dict(challenge=row,traces=traces,comparisons=comparisons,independent_winners=winners))
    print(winners,[(k,round(v["p90_m"],3),round(v["max_m"],3)) for k,v in comparisons.items()])


if __name__=="__main__":
    main()
