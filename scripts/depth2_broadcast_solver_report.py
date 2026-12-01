"""Compare every direction/magnitude under single and independent multistart initialization."""
from collections import defaultdict

import numpy as np

from badminton.camera import Camera
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_broadcast_features import OUT,read_json,source,write_json
from scripts.depth2_broadcast_multistart import checkpointed
from scripts.depth2_broadcast_rgb import DEST


def coverage_and_error(tag,positions):
    data=source(tag)[0]
    feat=read_json(OUT/"features"/(tag+".json"))
    uv,_=inputs_for_score(tag,feat)
    clock=np.array(data["times_s"])
    mask=(clock>=feat["contacts"][0]["time_s"]-1e-7)&(clock<=feat["terminal"]["time_s"]+1e-7)
    panel=mask&(np.arange(len(mask))%4==2)&np.isfinite(uv).all(1)
    cam=Camera.from_dict(data["camera"])
    arrays={k:np.array(v,float) for k,v in positions.items()}
    supports={k:panel&np.isfinite(p).all(1) for k,p in arrays.items()}
    common=np.logical_and.reduce(list(supports.values()))
    return {k:dict(panel_n=int(panel.sum()),predicted=int(supports[k].sum()),common_n=int(common.sum()),
                   rmse_common_px=float(np.sqrt(np.sum((cam.project(v[common])-uv[common])**2)/common.sum())))
            for k,v in arrays.items()}


def summarize():
    groups=defaultdict(list)
    accuracy={}
    for tag in ("bangkok_1_02_00","kapal"):
        rows=read_json(OUT/("multistart-full-"+tag+".json"))["rows"]
        zero=checkpointed((tag,"global",0,0,["ground"]))
        accuracy["raw/"+tag]=coverage_and_error(tag,{"cold":zero["results"]["cold"]["xyz"],"body_seed":zero["results"]["ground"]["xyz"],
                                                     "best":zero["results"][zero["winner"]]["xyz"]})
        for r in rows:
            if r["amplitude"]:
                groups["raw",tag,r["method"],r["region"],abs(r["amplitude"])].append(r)
    combos=(("fuzhou_3_07_05","fuzhou_3_02_00"),("bangkok_1_03_02","victor"))
    for tags in combos:
        suffix="-".join(tags)
        files=[DEST/("finite-refits.json" if "fuzhou" in suffix else "finite-refits-"+suffix+".json"),
               DEST/"multistart"/("finite-refits-"+suffix+".json")]
        for method,file in zip(("cold","best"),files):
            for r in read_json(file)["changes"]:
                groups["rgb",r["tag"],method,r["region"],abs(r["amplitude_px"])].append(r)
        for tag in tags:
            accuracy["rgb/"+tag]=coverage_and_error(tag,{k:read_json(b/"fits"/(tag+".json"))["position_m"]
                                                        for k,b in (("cold",DEST),("best",DEST/"multistart"))})
    summary=[]
    for (obs,tag,method,region,amp),rows in sorted(groups.items()):
        assert len(rows)==4
        entry=dict(observations=obs,tag=tag,method=method,region=region,amplitude_px=amp,
                   common_min=min(r["n"] for r in rows),active=rows[0]["active"])
        for k in ("rms_m","p90_m","max_m","ray_p90_m","ray_max_m","contact_max_m"):
            entry[k]=max(r[k] for r in rows)
        summary.append(entry)
    write_json(OUT/"solver-comparison.json",dict(accuracy=accuracy,finite=summary))
    print(accuracy)


if __name__=="__main__":
    summarize()
