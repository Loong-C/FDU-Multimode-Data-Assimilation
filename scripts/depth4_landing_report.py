"""Paired rally-bootstrap estimates, input checks, and figures for the landing acquisition cohort."""
from collections import Counter
from dataclasses import replace

import numpy as np
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import reference_motion
from badminton.depth4_landing import _GroundPixelRows,fit_landing,floor_anchor
from badminton.depth4_stability import fit_stability_rally
from badminton.flight import DEFAULT_DRAG
from badminton.rally import _RallyProblem
from badminton.reconstruct import write_json,write_rows
from scripts.depth2_evaluate import read,source_digest
from scripts.depth4_landing import METHODS,OUT,ROOT,config,extend,inputs,summarize


def rms(value):
    return np.sqrt(value["sse"]/value["available"]) if value["available"] else None


def compare(rows,left,right,part,within):
    index={(r["seed"],r["scenario"],r["arm"],r["method"]):r for r in rows}
    seeds=sorted({r["seed"] for r in rows})
    stats=np.zeros((len(seeds),3))
    for i,s in enumerate(seeds):
        for sc in config()["scenarios"]:
            first=index[(s,sc,*left)]
            second=index[(s,sc,*right)]
            if within=="crop":
                a=second[part+"_crop_control"]
                b=second[part+"_against_crop"]
            else:
                prefix="pair_" if within=="method" else "common_"
                a,b=first[prefix+part],second[prefix+part]
            if a["available"]!=b["available"]:
                raise AssertionError("Pair denominator mismatch")
            stats[i]+=[a["sse"],b["sse"],a["available"]]
    boot=np.random.default_rng(318257).integers(len(seeds),size=(10000,len(seeds)))
    def errors(values):
        return np.sqrt(values[...,:2]/values[...,2,None])
    point=errors(stats.sum(axis=0))
    draws=errors(stats[boot].sum(axis=1))
    ci=np.quantile(draws[:,1]-draws[:,0],[.025,.975])
    return dict(left_arm=left[0],left_method=left[1],right_arm=right[0],right_method=right[1],
                window=part,matching=within,common_n=int(stats[:,2].sum()),left_m=point[0],right_m=point[1],
                difference_m=point[1]-point[0],difference_ci_low_m=ci[0],difference_ci_high_m=ci[1])


def audits():
    counts=[]
    derivative=[]
    for seed in range(87001,87025):
        for scenario in config()["scenarios"]:
            e=extend(seed,scenario)
            c=e.case
            n=len(c.score_time)
            assert np.array_equal(e.uv[:n],c.observations.uv) and np.array_equal(e.mask[:n],c.fit_mask)
            native=np.rint(25*e.times).astype(int)
            assert not np.any(native[e.mask]%5==0) and not np.any(e.rest_ids%5==0)
            assert not np.intersect1d(native,e.rest_ids).size
            assert np.all(e.times<=e.impact_time) and e.manual_time>=e.impact_time-.025 and e.manual_time<=e.impact_time+.025
            u=reference_motion(c.true_launches[-1],4.,c.true_drag[-1])(e.impact_time-c.true_contact_times[-1])
            assert abs(u[2])<1e-8 and u[5]<0 and np.linalg.norm(u[:2]-e.impact_xy)<1e-8
            obs,mask,anchor=inputs(e,"long_manual_resting_pixels")
            distance=None if anchor is None else float(np.linalg.norm(anchor["xy_m"]-e.impact_xy))
            counts.append(dict(seed=seed,scenario=scenario,old_n=n,added_planned=len(e.times)-n,
                added_input=int(e.mask[n:].sum()),static_valid=len(e.rest_uv),true_extra_duration_s=e.impact_time-e.times[n-1],
                observed_terminal_error_ms=1000*(e.manual_time-e.impact_time),direct_ground_proxy_error_m=distance,
                new_fits_cut_by_manual_time=int(np.count_nonzero(e.mask[n:]&(e.times[n:]>e.manual_time)))))
            if seed in (87001,87012) and anchor is not None:
                p=_RallyProblem(c.camera,obs,mask,True,"fixed",DEFAULT_DRAG,True,False,None)
                ground=_GroundPixelRows(p,anchor)
                x=p.x0
                J=ground.evaluate(x,True)[1][-2:]*p.scale
                cols=[]
                for j,d in enumerate(np.eye(len(x))):
                    dx=2e-5*d*p.scale
                    a=ground.evaluate(x+dx,False)[0][-2:]
                    b=ground.evaluate(x-dx,False)[0][-2:]
                    cols.append((a-b)/4e-5)
                finite=np.array(cols).T
                derivative.append(dict(seed=seed,scenario=scenario,max_absolute_column_error=float(abs(J-finite).max()),
                    relative_Frobenius_error=float(np.linalg.norm(J-finite)/np.linalg.norm(finite))))
    return dict(input_validation=counts,scaled_ground_jacobian_checks=derivative)


def localize(records):
    """Reproduce finite extremes from the saved subspace, then stratify by flight and LOS."""
    e=extend(87001,"manual_clean")
    n=len(e.case.score_time)
    groups=np.r_[e.case.owner,np.full(len(e.times)-n,3)]
    rays=e.truth[:,:3]-e.case.true_camera.center
    rays/=np.linalg.norm(rays,axis=1)[:,None]
    sources=read(ROOT/"results/depth4/pixel-audit/directions.json")
    result=[]
    for r in records:
        if r["status"]!="ok":
            continue
        arm,method=r["arm"],r["method"]
        d=np.array(next(v["direction"] for v in sources if v["seed"]==87001 and v["method"]==r["original_direction_source"]))
        obs,mask,anchor=inputs(e,arm)
        nominal=fit_landing(e.case.camera,obs,mask,method,anchor).predict(e.times)[0]
        for sgn in (-1,1):
            uv=obs.uv.copy()
            uv[:n]+=3*sgn*r["prefix_scale"]*d
            uv[r["added_indices"]]+=3*sgn*np.array(r["added_delta_per_px"])
            ground=anchor
            if ground is not None:
                static=e.rest_uv+3*sgn*np.array(r["per_resting_raw_center_delta_per_px"])
                ground=floor_anchor(e.case.camera,static,e.rest_cov,config()["resting_endpoint_model_sd_m"])
            pred=fit_landing(e.case.camera,replace(obs,uv=uv),mask,method,ground).predict(e.times)[0]
            diff=pred-nominal
            good=np.isfinite(diff).all(axis=1)
            expected=next(v for v in r["finite"] if v["sign"]==sgn and v["window"]=="original")
            prefix=good&(np.arange(len(e.times))<n)
            if prefix.sum()!=expected["available"] or abs(np.sum(diff[prefix]**2)-expected["sse"])>1e-5:
                raise AssertionError("Stored pixel challenge did not replay")
            for j,label in enumerate(("first","middle","last_original","last_added")):
                take=good&(groups==j)
                if not take.any():
                    continue
                radial=np.sum(diff[take]*rays[take],axis=1)
                lengths=np.linalg.norm(diff[take],axis=1)
                peak=int(np.argmax(lengths))
                result.append(dict(arm=arm,method=method,sign=sgn,part=label,available=int(take.sum()),
                    planned=int(np.sum(groups==j)),path_change_rms_m=float(np.sqrt(np.mean(lengths**2))),
                    radial_rms_m=float(np.sqrt(np.mean(radial**2))),
                    perpendicular_rms_m=float(np.sqrt(max(0.,np.mean(lengths**2-radial**2)))),
                    maximum_m=float(lengths[peak]),maximum_time_s=float(e.times[take][peak])))
    return result


def process_replay():
    e=extend(87001,"manual_clean")
    n=len(e.case.score_time)
    truth=e.truth[:n,:3]
    sources=read(ROOT/"results/depth4/pixel-audit/directions.json")
    cases=[("nominal",0,None)]
    cases.extend((v["method"],s,np.asarray(v["direction"])) for v in sources
                 if v["seed"]==87001 and v["method"] in METHODS and v["status"]=="ok" for s in (-1,1))
    records=[]
    for source,sign,d in cases:
        obs,mask,_=inputs(e,"crop_open",d,sign)
        current=fit_landing(e.case.camera,obs,mask,"gp15")
        reference=fit_stability_rally(e.case.camera,obs,mask,"gp15")
        p=current.predict(e.times[:n])[0]
        other=reference.predict(e.times[:n])[0]
        if source=="nominal":
            original=p
        difference=float(np.max(np.abs(p-other)))
        if not np.isfinite(difference) or difference>1e-7:
            raise AssertionError("Unanchored Gaussian process comparison did not reproduce")
        records.append(dict(source=source,sign=sign,max_coordinate_difference_m=difference,
            source_truth_rmse_m=float(np.linalg.norm(other-truth)/np.sqrt(n)),
            extension_entry_truth_rmse_m=float(np.linalg.norm(p-truth)/np.sqrt(n)),
            extension_entry_path_change_rms_m=float(np.linalg.norm(p-original)/np.sqrt(n)),available=len(p)))
    return records


def graph(summary,weak,subspace):
    short=["crop_open","crop_manual","long_open","long_manual","long_manual_resting_pixels","long_exact"]
    lab=["Cropped","Impact time","More pixels","More + time","More + time\n+ static","True clock\n(1 ms)"]
    fig=Figure(figsize=(15.8,4.9),layout="constrained")
    a,b,c=fig.subplots(1,3)
    for m,color,label in zip(METHODS,("#b45536","#176387"),("Frozen baseline","Depth 2 estimate")):
        nom={r["arm"]:r for r in summary if r["scenario"]=="pooled" and r["method"]==m}
        for axis,field in ((a,"common_original_rmse_m"),(b,"common_extended_rmse_m")):
            axis.plot(range(len(lab)),[nom[k][field] for k in short],"o-",color=color,label=label)
            axis.set_xticks(range(len(lab)),lab,rotation=30,ha="right")
        severe={}
        for arm in short:
            sel=[rms(r["original"]) for r in weak if r["arm"]==arm and r["method"]==m]
            if sel: severe[arm]=max(v for v in sel if v is not None)
        c.plot(range(len(lab)),[severe.get(k,np.nan) for k in short],"o-",color=color,label=label)
        local={r["arm"]:max(a["path_rms_m"] for a in r["finite"] if a["window"]=="original")
               for r in subspace if r["method"]==m and r["status"]=="ok"}
        c.scatter([short.index(k) for k in local],[local[k] for k in local],color=color,marker="x",s=80)
    for ax,title in zip((a,b,c),("Original evaluation times","Additional airborne times","3 px stress on original path, seed 87001")):
        ax.set_title(title)
        ax.grid(axis="y",alpha=.25)
    a.set_ylabel("Common-time truth RMSE (m)")
    b.set_ylabel("Common-time truth RMSE (m)")
    c.set_ylabel("Largest observed 3-D path change (m)")
    c.set_xticks(range(len(lab)),lab,rotation=30,ha="right")
    c.plot([],[],"kx",label="Re-searched tail + static pixels")
    c.legend(fontsize=8)
    a.legend(fontsize=8)
    fig.savefig(OUT/"landing-observations.png",dpi=155)


def main():
    path=OUT/"development"
    rows=read(path/"runs.json")
    summary=read(path/"summary.json")
    weak=read(path/"amplified-pixels.json")
    subspace=read(path/"tail-subspace-challenge.json")["records"]
    pilot_seeds=[87001,87002,87007,87012,87018,87023]
    pilot=OUT/"pilot"
    pilot.mkdir(exist_ok=True)
    subset=[r for r in rows if r["seed"] in pilot_seeds]
    write_json(pilot/"protocol.json",dict(seeds=pilot_seeds,derivation="Whole-seed pilot subset of audited development run",**config()))
    write_json(pilot/"summary.json",summarize(subset))
    write_json(pilot/"runs.json",subset)
    write_json(pilot/"amplified-pixels.json",[])
    comps=[]
    for part in ("original","extended"):
        for arm in config()["experiments"]:
            comps.append(compare(rows,(arm,METHODS[0]),(arm,METHODS[1]),part,"method"))
            for m in METHODS:
                if arm!="crop_open":
                    comps.append(compare(rows,("crop_open",m),(arm,m),part,"crop"))
        for m in METHODS:
            for a,b in (("long_open_trimmed","long_manual"),("long_manual","long_manual_resting_pixels"),
                        ("crop_manual","crop_manual_resting_pixels"),("long_manual","long_true_clock_matched_sd"),
                        ("long_true_clock_matched_sd","long_exact")):
                comps.append(compare(rows,(a,m),(b,m),part,"all-arms"))
    write_rows(OUT/"paired-contrasts.csv",comps)
    with threadpool_limits(limits=1):
        audit=audits()
        write_rows(OUT/"tail-challenge-by-shot.csv",localize(subspace))
        if (path/"gp-tail-subspace-challenge.json").is_file():
            gp=read(path/"gp-tail-subspace-challenge.json")["records"]
            (OUT/"process").mkdir(exist_ok=True)
            write_rows(OUT/"process/challenge-by-shot.csv",localize(gp))
            write_json(OUT/"process/no-terminal-entry-replay.json",process_replay())
    write_json(OUT/"audit.json",audit)
    statuses=[]
    for m in METHODS:
        for arm in config()["experiments"]:
            group=[r for r in rows if (r["arm"],r["method"])==(arm,m)]
            statuses.append(dict(method=m,arm=arm,unavailable_terminal_xy=sum(r.get("landing_xy_error_m") is None for r in group),
                              segment_counts=dict(Counter(s for r in group for s in r.get("status",[]))),
                              raw_failures=[r["failure"] for r in group if "failure" in r]))
    write_json(OUT/"status.json",statuses)
    graph(summary,weak,subspace)
    paths=["configs/depth4/landing.json","badminton/depth4_landing.py","scripts/depth4_landing.py",
           "scripts/depth4_landing_weak.py","scripts/depth4_landing_report.py",
           "badminton/depth2_cases.py","badminton/depth2_rally.py","badminton/rally.py",
           "badminton/depth2_broadcast_ground.py","scripts/depth4_pixel_audit.py",
           "scripts/depth4_landing_process.py","badminton/depth4_stability.py","configs/depth4/landing-process.json"]
    write_json(OUT/"manifest.json",dict(source_hashes={p:source_digest(ROOT/p) for p in paths},
       result_hashes={p.name:source_digest(p) for p in sorted(path.glob("*.json"))},
       evaluation="24 whole development seeds, both paired pressure conditions resampled together; development only"))


if __name__=="__main__":
    main()
