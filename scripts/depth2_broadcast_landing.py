"""Check first-ground predictions against evaluation-only source pixels on the known floor."""
import numpy as np

from badminton.camera import Camera
from badminton.posterior import landing_event
from badminton.video_players import _floor
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_broadcast_features import CFG,EXTERNAL,OUT,ROOT,read_json,write_json
from scripts.depth2_broadcast_oblique import SPEC,TARGET,record
from scripts.depth2_broadcast_recovery_score import labels
from scripts.stage75_real_review import native_track


def cases(tag):
    releases={m:OUT/"fits"/(tag+"-"+m+".json") for m in ("feet","wrist_v1","forearm_tip")}
    releases.update(rgb=OUT/"rgb"/"fits"/(tag+".json"))
    for key in ("original","revised"):
        for arm in ("body","known_returns"):
            releases["recovery_"+key+"_"+arm]=OUT/"recovery"/"fits"/(tag+"-"+key+"-"+arm+".json")
    releases.update({m:TARGET/"fits"/(tag+"-"+m+".json") for m in ("body","known_returns")})
    releases["continued_net"]=TARGET/"continuation"/(tag+".json")
    return {k:read_json(p) for k,p in releases.items() if p.is_file()}


def analyze(tag):
    fits=cases(tag)
    first=next(iter(fits.values()))
    event=first["reviewed_terminal"]
    time=np.array(first["times_s"])
    j=int(np.argmin(abs(time-event["time_s"])))
    if tag in SPEC["development"]+SPEC["confirmation"]:
        ref=native_track(ROOT/record(tag)[0]["video"],len(time))
        sparse=np.full_like(ref,np.nan)
    elif tag in EXTERNAL or tag=="petronas":
        ref,sparse=labels(tag,len(time))
    else:
        ref,sparse=inputs_for_score(tag,None)
    tables={}
    for mode,f in fits.items():
        row=dict(reference_kind=event["kind"],terminal_frame=j,available=False)
        if event["kind"]!="ground":
            row["reason"]="terminal is not ground"
        elif f["camera"] is None or not f["segment_status"] or f["segment_status"][-1]!="ok":
            row["reason"]="no supported final flight"
        elif f["terminal_kind"]!="ground" or f["terminal_time_s"] is None:
            row["reason"]="no modelled ground collision"
        else:
            cam=Camera.from_dict(f["camera"])
            dt,p=landing_event(f["launches"][-1],f["k_m_inv"][-1])
            np.testing.assert_allclose(f["contact_times_s"][-1]+dt,f["terminal_time_s"],atol=1e-5,rtol=0)
            floor=np.asarray(p)
            row.update(landing_xy_m=floor.tolist(),timing_error_s=float(f["terminal_time_s"]-event["time_s"]))
            for typ,uv in (("native",ref),("sparse",sparse)):
                if not np.isfinite(uv[j]).all():
                    row[typ]=None
                    continue
                measured=_floor(cam,uv[j])
                if measured is None:
                    row[typ]=None
                    continue
                # Local location sensitivity to one native pixel in each axis, plus event-window clock span.
                jac=np.column_stack([(_floor(cam,uv[j]+dq)-_floor(cam,uv[j]-dq))/2 for dq in np.eye(2)])
                around=(abs(time-time[j])<=event["sigma_s"]+1e-7)&np.isfinite(uv).all(1)
                projections=[q for point in uv[around] if (q:=_floor(cam,point)) is not None]
                spread=np.max(np.linalg.norm(np.array(projections)-measured,axis=1))
                row[typ]=dict(reference_xy_m=measured.tolist(),error_m=float(np.linalg.norm(floor-measured)),
                              max_sensitivity_m_per_px=float(np.linalg.svd(jac,compute_uv=False)[0]),
                              window_observations=len(projections),possible_pixel_floor_spread_m=float(spread))
            row["available"]=row["native"] is not None
            if not row["available"]:
                row["reason"]="no visible native reference at labelled ground frame"
        tables[mode]=row
    return dict(clock_source=event["source"],reference_pixels="publisher model boxes" if tag in ("kapal","victor","yonex","petronas") else "publisher manual source pixels",
                supplied_kind=event["kind"],frame=j,methods=tables)


if __name__=="__main__":
    tags=CFG["development"]+CFG["confirmation"]+EXTERNAL+["petronas"]+SPEC["development"]+SPEC["confirmation"]
    rows={tag:analyze(tag) for tag in tags}
    write_json(OUT/"ground-reference.json",dict(definition="First modelled ground collision versus the source pixel at the reviewed contact frame intersected with the common model camera's ground plane. Time and camera are shared dependencies; this is not independent stereo or full-flight 3D truth. Separate publisher model boxes from originally hand-marked pixels. No interpolation of absent ground-frame pixels.",cases=rows))
    print([(tag,row["frame"],row["supplied_kind"],{m:round(x["native"]["error_m"],3) if x["available"] else None for m,x in row["methods"].items()}) for tag,row in rows.items()])
