"""Calculate frozen improvement gates without changing targets after evaluation."""

import argparse
from pathlib import Path

import numpy as np

from badminton.reconstruct import write_json
from scripts.depth2_evaluate import (OUT, ACCEPTANCE, SELECTION, read,
                                    summarize, validate_manifest)
from scripts.depth2_stability import summarize as summarize_stability


def conformal_radius(rows, method):
    # A seed is one independent rally and its paired stress conditions.
    # Taking a maximum within each seed handles dependent frames and stress arms.
    group={}
    missing=0
    for row in rows:
        if row["method"]!=method:
            continue
        missing+=row["planned"]-row["available"]
        value=row.get("max_range_error_m")
        if value is not None:
            group[row["seed"]]=max(group.get(row["seed"],0.),value)
    n=len(group)
    rank=int(np.ceil((n+1)*.90))
    if not n or rank>n:
        raise ValueError("Insufficient independent calibration rallies")
    return dict(radius_m=float(np.sort(list(group.values()))[rank-1]),n_seeds=n,
                rank=rank,missing_predictions=missing,
                scope="Maximum camera-distance residual over all issued timestamps and paired scenarios in each seed")


def interval_coverage(rows, method, radius):
    covered=available=planned=0
    complete={}
    for row in rows:
        if row["method"]!=method:
            continue
        errors=row.get("radial_errors_m",[])
        in_band=[value is not None and abs(value)<=radius for value in errors]
        covered+=sum(in_band)
        available+=row["available"]
        planned+=row["planned"]
        ok=row["available"]==row["planned"] and all(in_band)
        complete[row["seed"]]=complete.get(row["seed"],True) and ok
    return dict(covered=covered,available=available,planned=planned,
                fraction_all_planned=covered/planned,complete_seeds=sum(complete.values()),
                n_seeds=len(complete),width_m=2*radius)


def paired_interval(rows, candidate, repetitions=10000):
    pooled={}
    for row in rows:
        if row["method"] not in ("baseline",candidate):
            continue
        key=row["seed"]
        value=pooled.setdefault(key,{}).setdefault(row["method"],np.zeros(2))
        if row["common"]["available"]:
            value+=[row["common"]["xyz_sse"],row["common"]["available"]]
    pairs=[v for v in pooled.values() if all(m in v and v[m][1]>0 for m in ("baseline",candidate))]
    baseline=np.array([v["baseline"] for v in pairs])
    other=np.array([v[candidate] for v in pairs])
    rng=np.random.default_rng(224719)
    index=rng.integers(0,len(pairs),(repetitions,len(pairs)))
    b=baseline[index].sum(axis=1)
    a=other[index].sum(axis=1)
    change=np.sqrt(a[:,0]/a[:,1])-np.sqrt(b[:,0]/b[:,1])
    return dict(n_seeds=len(pairs),repetitions=repetitions,
                low_m=float(np.quantile(change,.025)),high_m=float(np.quantile(change,.975)))


def stability_gates(path,candidate,protocol):
    rows=read(path/"runs.json")
    validate_manifest(rows,read(path/"protocol.json"),"test",["baseline",candidate],stability=True)
    summary=summarize_stability(rows)
    by_key={(r["scenario"],r["pattern"],r["amplitude_px"],r["method"]):r for r in summary}
    checks=[]
    for (scenario,pattern,amplitude,method),row in by_key.items():
        if method!=candidate:
            continue
        base=by_key[scenario,pattern,amplitude,"baseline"]
        ratio=(row["xyz_rms_m"]/max(base["xyz_rms_m"],1e-12))**2
        bound=protocol.get(f"p90_rally_path_change_at_{amplitude}px_max_m")
        checks.append(dict(scenario=scenario,pattern=pattern,amplitude_px=amplitude,
                           squared_sensitivity_ratio=ratio,p90_own_m=row["p90_own_rally_change_m"],
                           absolute=bound is None or row["p90_own_rally_change_m"]<=bound,
                           improved=ratio<=protocol["mean_squared_change_ratio_max"] or
                                    row["p90_own_rally_change_m"]<=protocol["small_p90_exception_m"],
                           coverage=row["available"]>=base["available"] and
                                    row["available"]/row["planned"]>=protocol["available_fraction_min"]))
    return dict(passed=bool(checks) and all(r["absolute"] and r["improved"] and r["coverage"] for r in checks),
                checks=checks)


def evaluate(calibration_path,test_path,stability_path):
    candidate=read(SELECTION)["method"]
    config=read(ACCEPTANCE)["simulation"]
    calibration=read(calibration_path/"runs.json")
    rows=read(test_path/"runs.json")
    methods=("baseline",candidate)
    validate_manifest(calibration,read(calibration_path/"protocol.json"),"calibration",methods)
    validate_manifest(rows,read(test_path/"protocol.json"),"test",methods)
    summary=summarize(rows,methods)
    info={(r["scenario"],r["method"]):r for r in summary}
    bands={m:conformal_radius(calibration,m) for m in methods}
    coverage={m:interval_coverage(rows,m,bands[m]["radius_m"]) for m in methods}
    baseline=info["pooled","baseline"]
    selected=info["pooled",candidate]
    relative={}
    for name in ("common_xyz_rmse_m","common_short_radial_rmse_m","p90_common_rally_rmse_m"):
        relative[name]=selected[name]/baseline[name]
    conditions={scenario:info[scenario,candidate]["common_xyz_rmse_m"]/info[scenario,"baseline"]["common_xyz_rmse_m"]
                for scenario in sorted({r["scenario"] for r in summary}-{ "pooled" })}
    paired=paired_interval(rows,candidate)
    gates=dict(
        pooled_xyz=relative["common_xyz_rmse_m"]<=config["target_rally_rmse_ratio"],
        short_depth=relative["common_short_radial_rmse_m"]<=config["target_short_flight_radial_rmse_ratio"],
        tail=relative["p90_common_rally_rmse_m"]<=config["maximum_90th_percentile_rmse_ratio"],
        each_condition=max(conditions.values())<=config["maximum_any_stressor_rmse_ratio"],
        coverage=selected["available"]/selected["planned"]>=config["minimum_available_fraction"]
                 and selected["available"]>=baseline["available"],
        continuity=selected["max_seam_m"]<=config["maximum_seam_m"],
        interval_coverage=coverage[candidate]["fraction_all_planned"]>=config["minimum_pointwise_90_interval_coverage"],
        interval_width=bands[candidate]["radius_m"]<=bands["baseline"]["radius_m"]*config["maximum_calibrated_interval_width_ratio"],
        paired_improvement=paired["high_m"]<config["improvement_bootstrap_upper_bound_m"])
    stability=stability_gates(stability_path,candidate,read(ACCEPTANCE)["finite_pixel_stability"])
    gates["finite_pixel_stability"]=stability["passed"]
    return dict(candidate=candidate,pass_all=all(gates.values()),gates=gates,ratios=relative,
                scenario_ratios=conditions,paired_bootstrap=paired,
                calibration=bands,interval_coverage=coverage,
                finite_pixel_stability=stability,selection=read(SELECTION),acceptance=read(ACCEPTANCE))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration",type=Path,default=OUT/"calibration")
    parser.add_argument("--test",type=Path,default=OUT/"test")
    parser.add_argument("--stability",type=Path,default=OUT/"stability-test")
    args=parser.parse_args()
    result=evaluate(args.calibration,args.test,args.stability)
    write_json(args.test/"acceptance.json",result)
    print(result["gates"])
