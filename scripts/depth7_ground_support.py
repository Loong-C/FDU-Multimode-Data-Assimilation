"""Development-only test of two temporally adjacent planted foot measurements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT,create_case
from badminton.depth2_rally import fit_depth2_rally
from badminton.depth7_ground_support import admissible_heights,body_evidence,fit_support_height
from badminton.reconstruct import write_json


CONFIG=ROOT/"configs/depth7/ground-support.json"
DEST=ROOT/"results/depth7/ground-support"


def simulate(case,cfg):
    # The old simulator has no adjacent player frames. Generate a disclosed
    # extension with the same contact-time foot, plus new independent noise.
    old=np.random.default_rng(np.random.SeedSequence(case.seed).spawn(5)[2])
    simulation=cfg["simulation"]
    result=[]
    for j,hit in enumerate(case.true_launches):
        rad=old.uniform(-np.pi,np.pi)
        foot=hit[:2]-old.uniform(.25,1.1)*np.array([np.cos(rad),np.sin(rad)])
        lift=old.uniform(.12,.32) if old.random()<.35 else 0.
        expected=case.true_camera.project(np.r_[foot,lift])+old.normal(0.,3.,2)
        np.testing.assert_allclose(case.camera.project(np.r_[case.observations.feet_xy_m[j],0.]),expected,atol=1e-8)
        rng=np.random.default_rng([case.seed,79460,j])
        offsets=np.array([-1.,1.])*rng.uniform(*cfg["support_times_abs_s"],size=2)
        velocity=rng.normal(0.,1.3,2)
        acceleration=rng.normal(0.,simulation["horizontal_player_acceleration_sd_m_s2"],2)
        base=foot+offsets[:,None]*velocity
        step=(rng.normal(0.,simulation["common_stance_offset_sd_m"],2)+
              rng.normal(0.,simulation["independent_stance_offset_sd_m"],(2,2)))
        switch=rng.random(2)<simulation["large_shoe_switch_probability"]
        step+=switch[:,None]*rng.normal(0.,simulation["large_shoe_switch_sd_m"],(2,2))
        real=base+.5*offsets[:,None]**2*acceleration+step
        jitter=rng.normal(size=(2,2))
        missing=bool(rng.random()<simulation["pair_missing_probability"])
        outside_clip=(case.true_contact_times[j]+offsets[0]<0 or
                      case.true_contact_times[j]+offsets[1]>case.score_time[-1])
        pair={}
        for name,ground,sd in (("ideal",base,1.5),("step",real,simulation["support_pixel_sd"])):
            pixels=case.true_camera.project(np.c_[ground,[0.,0.]])+jitter*sd
            # The estimator knows the manual nominal clock, not the exact offset
            # relative to the true hit that was used to render this mock movie.
            timed=offsets+case.true_contact_times[j]-case.observations.contacts[j].time_s
            pair[name]=None if outside_clip or (missing and name=="step") else dict(
                ground_pixels=pixels,offsets_s=timed,sd_px=sd,constant_motion=name=="ideal")
        result.append((pair,foot,lift,outside_clip,switch.tolist()))
    return result


def arms(case,cfg):
    result=simulate(case,cfg)
    feet=case.observations.feet_xy_m
    settings=cfg["estimator"]
    broad=settings["foot_height_bounds_m"]
    callbacks={"selected":None,"reach_broad":body_evidence(case.camera,feet,[broad]*len(feet),settings)}
    sensors=[]
    for name in ("ideal","step"):
        intervals=[]
        for j,(packet,true_xy,lift,outside,switch) in enumerate(result):
            row=fit_support_height(case.camera,feet[j],packet[name],settings)
            lo,hi=row["interval_m"]
            intervals.append([lo,hi])
            proxy_direction=(case.camera.center[:2]-feet[j])/case.camera.center[2]
            h=.06 if row["status"]!="usable" else float(np.clip(row["estimate_m"],*broad))
            sensor_xy=feet[j]+h*proxy_direction
            sensors.append(dict(seed=case.seed,scenario=case.scenario,stroke=j,sensor=name,
                true_height_m=lift,unclipped_height_error_m=None if row["estimate_m"] is None else row["estimate_m"]-lift,
                selected_mean_horizontal_foot_error_m=np.linalg.norm(feet[j]+.06*proxy_direction-true_xy),
                inferred_horizontal_foot_error_m=np.linalg.norm(sensor_xy-true_xy),
                selected_mean_foot_to_hit_error_m=np.linalg.norm(feet[j]+.06*proxy_direction-case.true_launches[j,:2]),
                inferred_foot_to_hit_error_m=np.linalg.norm(sensor_xy-case.true_launches[j,:2]),
                true_height_covered=bool(lo<=lift<=hi),outside_clip=bool(outside),
                simulated_changed_shoe=switch if name=="step" else [False,False],**row))
        callbacks["reach_"+name+"_support"]=body_evidence(case.camera,feet,intervals,settings)
    return callbacks,sensors


def score(d,mask,ray):
    x=d[mask]
    radial=(x*ray[mask]).sum(axis=1)
    return dict(count=len(x),xyz_sse=np.sum(x*x),radial_sse=radial@radial,
                max_point_m=np.linalg.norm(x,axis=1).max() if len(x) else None)


def job(task):
    seed,scenario,test,cfg=task
    with threadpool_limits(limits=1):
        c=create_case(seed,scenario)
        evidence,sensors=arms(c,cfg)
        def predict(uv):
            obs=replace(c.observations,uv=uv)
            fits={a:fit_depth2_rally(c.camera,obs,c.fit_mask,method="feet_posture_white",contact_evidence=evidence[a])
                  for a in cfg["methods"]}
            return {a:(fit,fit.predict(c.score_time)[0]) for a,fit in fits.items()}
        zero=predict(c.observations.uv)
        common=np.logical_and.reduce([np.isfinite(x).all(axis=1) for _,x in zero.values()])
        truth=c.true_states[:,:3]
        rays=truth-c.true_camera.center
        rays/=np.linalg.norm(rays,axis=1)[:,None]
        nom=[]
        for a,(f,x) in zero.items():
            nom.append(dict(seed=seed,scenario=scenario,model=a,planned=len(truth),
                own=int(np.isfinite(x).all(axis=1).sum()),whole=score(x-truth,common,rays),
                short=score(x-truth,common&(c.owner==1),rays),
                contact_error_m=np.linalg.norm(f.launches[:,:3]-c.true_launches[:,:3],axis=1).tolist()))
        challenge=[]
        if test:
            for source in cfg["challenge_sources"]:
                with np.load(ROOT/f"results/depth4/pixel-audit/jacobian-{seed}-{source}.npz") as bank:
                    np.testing.assert_array_equal(bank["score_time_s"],c.score_time)
                    np.testing.assert_array_equal(bank["observed_indices"],np.flatnonzero(c.fit_mask))
                    delta=bank["direction_px"]
                assert not delta[~c.fit_mask].any()
                np.testing.assert_allclose(np.linalg.norm(delta[c.fit_mask],axis=1),1.)
                for sign in (-1,1):
                    fits=predict(c.observations.uv+sign*cfg["challenge_px"]*delta)
                    keep=common&np.logical_and.reduce([np.isfinite(x).all(axis=1) for _,x in fits.values()])
                    for a,(f,x) in fits.items():
                        df=x-zero[a][1]
                        challenge.append(dict(seed=seed,source=source,sign=sign,model=a,planned=len(truth),
                            own=int(np.isfinite(df).all(axis=1).sum()),change=score(df,keep,rays),
                            truth=score(x-truth,keep,rays),contact_change_m=np.linalg.norm(
                                f.launches[:,:3]-zero[a][0].launches[:,:3],axis=1).tolist()))
        return nom,sensors,challenge


def inspect_pairs(cfg):
    c=create_case(87001,"manual_clean")
    summary={}
    for suffix in ("","-exact-grid"):
        pairs=json.loads((ROOT/f"results/depth5/hard-passage/strict-pair-certificate{suffix}.json").read_text())
        case=create_case(87001,"exact_clean" if suffix else "manual_clean")
        _,sensors=arms(case,cfg)
        outputs={}
        for budget,pair in pairs.items():
            sets=[]
            for m in pair["clocks_and_launches"].values():
                sets.append([admissible_heights(p[:3],f,c.camera,cfg["estimator"])
                            for p,f in zip(np.array(m["launches"]),c.observations.feet_xy_m)])
            gaps=[max(0.,a[0]-b[1],b[0]-a[1]) for a,b in zip(*sets)]
            overlap={}
            for sensor in ("ideal","step"):
                measured=[r["interval_m"] for r in sensors if r["sensor"]==sensor]
                overlap[sensor]=[all(max(a[0],z[0])<=min(a[1],z[1]) for a,z in zip(allowed,measured))
                                 for allowed in sets]
            outputs[budget]=dict(model_body_hypothesis=True,allowable_elevations_m=sets,
                interval_separations_m=gaps,paired_sensor_interval_overlap_in_87001=overlap,
                binary_discrimination_sufficient_error_threshold_m=max(gaps)/2.)
        summary["exact_clock" if suffix else "manual_clock"]=outputs
    return summary


def aggregate(nom,sensors,chall,cfg):
    rows={}
    for model in cfg["methods"]:
        by={}
        for sc in cfg["scenarios"]:
            sel=[r for r in nom if r["scenario"]==sc and r["model"]==model]
            by[sc]=dict(planned=sum(r["planned"] for r in sel),own=sum(r["own"] for r in sel),
                common=sum(r["whole"]["count"] for r in sel),
                xyz_rmse_m=np.sqrt(sum(r["whole"]["xyz_sse"] for r in sel)/sum(r["whole"]["count"] for r in sel)),
                short_radial_rmse_m=np.sqrt(sum(r["short"]["radial_sse"] for r in sel)/sum(r["short"]["count"] for r in sel)),
                contact_rmse_m=np.sqrt(np.mean(np.array([r["contact_error_m"] for r in sel])**2)))
        for seed in cfg["challenge_seeds"]:
            sel=[r for r in chall if r["model"]==model and r["seed"]==seed]
            row=max(sel,key=lambda r:r["change"]["xyz_sse"]/r["change"]["count"])
            by[str(seed)]=dict(max_path_change_rms_m=np.sqrt(row["change"]["xyz_sse"]/row["change"]["count"]),
                               peak_m=row["change"]["max_point_m"])
        rows[model]=by
    sensor=[]
    for sc in cfg["scenarios"]:
        for name in ("ideal","step"):
            sel=[r for r in sensors if r["sensor"]==name and r["scenario"]==sc]
            usable=[r for r in sel if r["status"]=="usable"]
            delivered=[r for r in sel if r["estimate_m"] is not None]
            report=dict(scenario=sc,sensor=name,attempts=len(sel),delivered=len(delivered),usable=len(usable),
                  inconsistent=len(delivered)-len(usable),
                  usable_interval_covered=sum(r["true_height_covered"] for r in usable),
                  usable_median_interval_width_m=np.median([np.diff(r["interval_m"])[0] for r in usable]),
                  delivered_height_rmse_m=np.sqrt(np.mean([r["unclipped_height_error_m"]**2 for r in delivered])))
            for key in ("inferred_horizontal_foot_error_m","selected_mean_horizontal_foot_error_m",
                        "inferred_foot_to_hit_error_m","selected_mean_foot_to_hit_error_m"):
                report[key.replace("error","rmse")]=np.sqrt(np.mean([r[key]**2 for r in sel]))
            sensor.append(report)
    return dict(trajectory=rows,sensor=sensor)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=["pilot","full"],default="pilot")
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    cfg=json.loads(CONFIG.read_text())
    seeds=cfg["pilot_seeds"] if args.stage=="pilot" else list(range(87001,87025))
    jobs=[(s,sc,s in cfg["challenge_seeds"] and sc=="manual_clean",cfg) for s in seeds for sc in cfg["scenarios"]]
    jobs.extend((s,"manual_clean",True,cfg) for s in cfg["challenge_seeds"] if s not in seeds)
    nom,sensors,challenge=[],[],[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n,h,shift in pool.map(job,jobs):
            if n[0]["seed"] in seeds:
                nom.extend(n);sensors.extend(h)
            challenge.extend(shift)
    out=DEST/args.stage
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"rows.json",dict(nominal=nom,sensor=sensors,challenge=challenge))
    write_json(out/"summary.json",aggregate(nom,sensors,challenge,cfg))
    write_json(DEST/"competing-heights.json",inspect_pairs(cfg))


if __name__=="__main__":
    main()
