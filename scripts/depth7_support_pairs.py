"""Rerank the complete manual-clock witness family with common or measured foot elevations."""
from itertools import combinations
import json

import numpy as np

from badminton.depth2_cases import create_case
from badminton.depth7_ground_support import admissible_heights
from badminton.reconstruct import write_json
from scripts.depth5_pair_independent_audit import trajectory
from scripts.depth7_ground_support import CONFIG,DEST,ROOT,arms


def main():
    cfg=json.loads(CONFIG.read_text())
    raw=json.loads((ROOT/"results/depth5/hard-passage/feasible-pair.json").read_text())
    c=create_case(87001,"manual_clean")
    feet=c.observations.feet_xy_m
    settings=cfg["estimator"]
    windows=np.array(raw["same_clock_windows_s"])
    _,sensors=arms(c,cfg)
    ideal=np.array([r["interval_m"] for r in sensors if r["sensor"]=="ideal"])
    step=np.array([r["interval_m"] for r in sensors if r["sensor"]=="step"])
    exact=np.array([r["true_height_m"] for r in sensors if r["sensor"]=="ideal"])
    names=("unrestricted","common_height_exists","step_sensor_interval","ideal_sensor_interval","exact_simulator_heights")
    ref=next(r for r in raw["states"] if r["label"]=="nominal")
    epsilon=.0001
    paths={}
    for r in raw["states"]:
        if "states" not in r:
            continue
        launch=(1-epsilon)*np.array(r["states"])+epsilon*np.array(ref["states"])
        clocks=(1-epsilon)*np.array(r["clock"])+epsilon*np.array(ref["clock"])
        model=dict(launches=launch,clock=clocks,k=r["k"])
        xyz,_,arcs=trajectory(model,c.score_time,feet,c.camera,windows,.012,True)
        # Recompute each launch location at the exact clock, including the first.
        events,_,_=trajectory(model,np.r_[clocks,c.score_time[-1]],feet,c.camera,windows,.012,True)
        intervals=[admissible_heights(pos,f,c.camera,settings) for pos,f in zip(events[:3],feet)]
        if any(v is None for v in intervals):
            continue
        paths[r["label"]]=dict(xyz=xyz,uv=c.camera.project(xyz[c.fit_mask]),
                               intervals=np.asarray(intervals),net=min(a["passages"][0]["clearance_m"] for a in arcs[:2]))
    best={name:{} for name in names}
    counts={name:{str(i):0 for i in range(1,4)} for name in names}
    for (na,a),(nb,b) in combinations(paths.items(),2):
        low=np.maximum(a["intervals"][:,0],b["intervals"][:,0])
        high=np.minimum(a["intervals"][:,1],b["intervals"][:,1])
        # Requiring a common exact height is stronger than each trajectory
        # merely fitting a possibly noisy observation with a different latent height.
        limits={"common_height_exists":np.array([[0,.35]]*3),
                "step_sensor_interval":step,"ideal_sensor_interval":ideal,
                "exact_simulator_heights":np.c_[exact,exact]}
        overlap={name:np.c_[np.maximum(low,band[:,0]),np.minimum(high,band[:,1])] for name,band in limits.items()}
        d=np.linalg.norm(a["xyz"]-b["xyz"],axis=1)
        rms=float(np.sqrt(np.mean(d*d)))
        radius=.5*np.linalg.norm(a["uv"]-b["uv"],axis=1).max()
        for budget in range(1,4):
            if radius>budget:
                continue
            key=str(budget)
            for method in names:
                if method!="unrestricted" and np.any(overlap[method][:,0]>overlap[method][:,1]):
                    continue
                counts[method][key]+=1
                if best[method].get(key,{}).get("separation_rms_m",-1.)<rms:
                    best[method][key]=dict(members=[na,nb],separation_rms_m=rms,minimax_lower_m=rms/2,
                        common_pixel_radius_px=radius,peak_difference_m=d.max(),
                        possible_common_heights_m=None if method=="unrestricted" else overlap[method].tolist())
    truth_intervals=[admissible_heights(pos,f,c.camera,settings) for pos,f in zip(c.true_launches[:,:3],feet)]
    write_json(DEST/"same-height-family.json",dict(states=len(paths),pairs=len(paths)*(len(paths)-1)//2,
        strict_fraction_toward_nominal=epsilon,oracle_measured_simulator_heights_m=exact.tolist(),
        original_truth_compatible_with_exact_height_and_reach=[bool(q is not None and q[0]<=h<=q[1])
                  for q,h in zip(truth_intervals,exact)],sensor_intervals_m=dict(ideal=ideal.tolist(),step=step.tolist()),
        eligibility_counts=counts,best_at_each_budget=best,
        scope="Additional common metric height at each candidate's contact. No extra observed full-body motion, exact clock, hand or racket orientation. Synthetic support identities / exact heights are oracle controls. Finite-family strongest lower bounds, no upper bound."))


if __name__=="__main__":
    main()
