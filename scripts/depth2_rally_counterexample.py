"""Audit a strictly continuous two-world witness with at least five centimetres of net clearance."""
import csv
import json

import numpy as np

from badminton.depth2_cases import create_case,reference_motion
from badminton.flight import DEFAULT_DRAG
from badminton.rally import _RallyProblem,fit_rally
from badminton.reconstruct import write_json,write_rows
from scripts.depth2_rally_dev import OUT
from scripts.depth2_rally_profile import geometry_checks


def interpolate(case,a,b,fraction):
    def blend(x,y):
        return (1-fraction)*np.asarray(x)+fraction*np.asarray(y)
    times=blend(a["times_s"],b["times_s"])
    velocities=blend(a["launches"],b["launches"])[:,3:]
    initial=blend(a["launches"][0],b["launches"][0])[:3]
    owner=np.searchsorted(times[1:],case.score_time,side="right")
    xyz=np.empty_like(case.true_states[:,:3])
    launches=[]
    for j,(time,v) in enumerate(zip(times,velocities)):
        end=times[j+1] if j+1<len(times) else case.score_time[-1]
        launch=np.r_[initial,v]
        launches.append(launch.tolist())
        flow=reference_motion(launch,end-time,DEFAULT_DRAG)
        take=owner==j
        xyz[take]=flow(case.score_time[take]-time)[:3].T
        initial=flow(end-time)[:3]
    arm=dict(times_s=times.tolist(),launches=launches,drag_per_m=[DEFAULT_DRAG]*len(times))
    clearance,body=geometry_checks(case,arm)
    return arm,xyz,clearance,body


def main():
    case=create_case(87018,"manual_clean")
    source=json.loads((OUT/"last-range-competitors.json").read_text())
    a,b=source["low"],source["high"]
    left=interpolate(case,a,b,0.)
    for fraction in np.arange(1.,0.,-.01):
        right=interpolate(case,a,b,fraction)
        if (all(v is not None and v>=.05 for v in right[2]) and
                all(e["within_arm_plus_racket_1_48m"] for e in right[3])):
            break
    assert all(v>=.05 for v in left[2]+right[2])
    x1,x2=left[1],right[1]
    u1,u2=case.camera.project(x1[case.fit_mask]),case.camera.project(x2[case.fit_mask])
    mid=(u1+u2)/2
    d=np.linalg.norm(x1-x2,axis=1)
    records=[]
    for t,a_uv,b_uv,m in zip(case.score_time[case.fit_mask],u1,u2,mid):
        records.append(dict(t_s=t,low_u=a_uv[0],low_v=a_uv[1],high_u=b_uv[0],high_v=b_uv[1],
                            shared_u=m[0],shared_v=m[1],radius_px=np.linalg.norm(m-a_uv)))
    base=fit_rally(case.camera,case.observations,case.fit_mask,use_terminal=False)
    problem=_RallyProblem(case.camera,case.observations,case.fit_mask,True,"fixed",DEFAULT_DRAG,False,True,base)
    profile_min=min(float(r["cost"]) for r in csv.DictReader((OUT/"last-range-profile.csv").open()) if r["accepted"]=="1")
    arms=[]
    for arm,xyz,net,body in (left,right):
        tau=np.asarray(arm["times_s"])
        states=np.asarray(arm["launches"])
        assert all(w.earliest_s<=t<=w.latest_s for w,t in zip(case.observations.contacts,tau))
        params=np.r_[states[0,:3],states[:,3:].ravel(),(tau-problem.nominal)[problem.vary]]
        residual,_,pos,_=problem.evaluate(params,False)
        arms.append(dict(**arm,clearance_m=net,reachable_body=body,
                         foot_contact_distances_m=np.linalg.norm(states[:,:2]-case.observations.feet_xy_m,axis=1).tolist(),
                         delta_twice_original_cost=float(residual@residual-2*profile_min),
                         independent_contact_disagreement_m=float(np.max(np.linalg.norm(pos-states[:,:3],axis=1))),
                         minimum_height_m=float(np.min(xyz[:,2]))))
    summary=dict(seed=87018,scenario="manual_clean",interpolation_fraction=float(fraction),low=arms[0],high=arms[1],
                 inputs=case.observations.feet_xy_m.tolist(),manual_windows_s=[[w.earliest_s,w.latest_s]
                 for w in case.observations.contacts],max_midpoint_error_px=float(np.max(np.linalg.norm(mid-u1,axis=1))),
                 minimax_rally_rms_m=float(np.sqrt(np.mean(d*d))/2),
                 minimax_final_flight_rms_m=float(np.sqrt(np.mean(d[case.owner==2]**2))/2),
                 minimax_last_frame_m=float(d[-1]/2))
    write_json(OUT/"ordinary-counterexample.json",summary)
    write_rows(OUT/"ordinary-counterexample-pixels.csv",records)
    print({k:summary[k] for k in ("max_midpoint_error_px","minimax_rally_rms_m","minimax_final_flight_rms_m",
                                  "minimax_last_frame_m")},[r["clearance_m"] for r in arms])


if __name__=="__main__":
    main()
