"""Common-clock paired evaluation with a sealed candidate and disjoint seed groups."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT, SCENARIOS, create_case
from badminton.flight import DEFAULT_DRAG
from badminton.posterior import flight_states
from badminton.rally import fit_rally
from badminton.reconstruct import write_json


OUT = ROOT/"results/depth2/simulation"
ACCEPTANCE = ROOT/"configs/depth2/acceptance.json"
SELECTION = ROOT/"configs/depth2/selection.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_digest(path):
    return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def fit_estimator(name, case):
    if name=="baseline":
        return fit_rally(case.camera,case.observations,case.fit_mask,
                         estimate_times=True,fixed_k=DEFAULT_DRAG,use_terminal=False)
    from badminton.depth2_rally import fit_depth2_rally
    return fit_depth2_rally(case.camera,case.observations,case.fit_mask,
                           fixed_k=DEFAULT_DRAG,method=name)


def error_metrics(delta, direction, use):
    valid = use & np.isfinite(delta).all(axis=1)
    diff = delta[valid]
    radial = np.sum(diff*direction[valid],axis=1)
    return dict(planned=int(use.sum()),available=int(valid.sum()),
                xyz_sse=float(np.sum(diff**2)),radial_sse=float(radial@radial),
                transverse_sse=float(np.sum(diff**2)-radial@radial),
                height_sse=float(np.sum(diff[:,2]**2)))


def one_job(job):
    seed,scenario,methods=job
    case=create_case(seed,scenario)
    truth=case.true_states[:,:3]
    direction=truth-case.true_camera.center
    direction/=np.linalg.norm(direction,axis=1)[:,None]
    rows=[]
    for method in methods:
        row=dict(seed=seed,scenario=scenario,method=method,planned=len(truth))
        start=time.perf_counter()
        try:
            fit=fit_estimator(method,case)
            pred,status=fit.predict(case.score_time)
            delta=pred-truth
            valid=np.isfinite(pred).all(axis=1)
            ranges=np.linalg.norm(pred-case.true_camera.center,axis=1)
            reference_ranges=np.linalg.norm(truth-case.true_camera.center,axis=1)
            seams=[np.linalg.norm(flight_states(fit.launches[j],
                    [fit.contact_times_s[j+1]-fit.contact_times_s[j]],fit.k[j])[0,:3]-fit.launches[j+1,:3])
                    for j in range(len(fit.k)-1)]
            hit_est,_=fit.predict(case.true_contact_times)
            speeds=np.full(len(case.score_time),np.nan)
            owner=np.searchsorted(fit.contact_times_s,case.score_time,side="right")-1
            for j in range(len(fit.k)):
                take=(owner==j)&valid
                if take.any():
                    velocity=flight_states(fit.launches[j],case.score_time[take]-fit.contact_times_s[j],fit.k[j])[:,3:]
                    speeds[take]=np.linalg.norm(velocity,axis=1)
            total=error_metrics(delta,direction,np.ones(len(truth),bool))
            row.update(status="ok" if valid.all() else "partial",
                       statuses=list(fit.segment_status),available=int(valid.sum()),metrics=total,
                       short=error_metrics(delta,direction,case.owner==1),
                       neighbour=error_metrics(delta,direction,case.owner!=1),
                       max_seam_m=float(max(seams)),cost=fit.cost,nfev=int(fit.nfev),
                       contact_error_m=[float(v) if np.isfinite(v) else None for v in np.linalg.norm(hit_est-case.true_launches[:,:3],axis=1)],
                       contact_times_s=fit.contact_times_s.tolist(),
                       launches=fit.launches.tolist(),k=fit.k.tolist(),
                       max_range_error_m=float(np.max(abs(ranges[valid]-reference_ranges[valid]))) if valid.any() else None,
                       radial_errors_m=[float(v) if np.isfinite(v) else None for v in ranges-reference_ranges],
                       prediction_m=[[float(x) for x in p] if good else None for p,good in zip(pred,valid)],
                       speed_error_sse=float(np.sum((speeds[valid]-np.linalg.norm(case.true_states[valid,3:],axis=1))**2)),
                       max_position_error_m=float(np.max(np.linalg.norm(delta[valid],axis=1))) if valid.any() else None)
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
            row.update(status="failed",reason=str(exc),available=0)
        row["elapsed_s"]=time.perf_counter()-start
        rows.append(row)
    common=np.ones(len(truth),bool)
    predictions=[]
    for row in rows:
        pred=np.array([p if p is not None else [np.nan]*3 for p in row.get(
            "prediction_m",[None]*len(truth))])
        predictions.append(pred)
        common &= np.isfinite(pred).all(axis=1)
    for row,pred in zip(rows,predictions):
        row["common"]=error_metrics(pred-truth,direction,common)
        row["common_short"]=error_metrics(pred-truth,direction,common & (case.owner==1))
    return rows


def worker(job):
    with threadpool_limits(limits=1):
        return one_job(job)


def summarize(rows, methods):
    result=[]
    for scenario in [*SCENARIOS,"pooled"]:
        for method in methods:
            arm=[r for r in rows if r["method"]==method and (scenario=="pooled" or r["scenario"]==scenario)]
            valid=[r for r in arm if r["available"]]
            planned=sum(r["planned"] for r in arm)
            available=sum(r["available"] for r in arm)
            item=dict(scenario=scenario,method=method,rallies=len(arm),planned=planned,available=available,
                      failed=sum(r["status"]=="failed" for r in arm),partial=sum(r["status"]=="partial" for r in arm))
            for label in ("metrics","short","neighbour","common","common_short"):
                count=sum(r[label]["available"] for r in valid)
                for metric in ("xyz","radial","transverse","height"):
                    error=sum(r[label][metric+"_sse"] for r in valid)
                    item[label+"_"+metric+"_rmse_m"]=float(np.sqrt(error/count)) if count else None
            individual=[np.sqrt(r["metrics"]["xyz_sse"]/r["available"]) for r in valid]
            item["p90_rally_rmse_m"]=float(np.quantile(individual,.9)) if individual else None
            matched=[np.sqrt(r["common"]["xyz_sse"]/r["common"]["available"])
                     for r in arm if r["common"]["available"]]
            item["p90_common_rally_rmse_m"]=float(np.quantile(matched,.9)) if matched else None
            item["common_times"]=sum(r["common"]["available"] for r in arm)
            item["max_seam_m"]=max((r["max_seam_m"] for r in valid),default=None)
            result.append(item)
    return result


def check_selection(methods):
    selection=read(SELECTION)
    if methods!=["baseline",selection["method"]]:
        raise ValueError("Final evaluation must compare baseline and the sealed selection")
    for filename,checksum in selection["sources"].items():
        if source_digest(ROOT/filename)!=checksum:
            raise ValueError("Selected source changed since the candidate was sealed")
    return selection


def validate_manifest(rows, protocol, phase, methods, *, stability=False):
    """Reject missing, duplicated or differently frozen final-evaluation arms."""
    acceptance=read(ACCEPTANCE)
    if protocol.get("acceptance")!=acceptance:
        raise ValueError("Evaluation used a different acceptance protocol")
    if protocol.get("phase")!=phase or protocol.get("methods")!=list(methods):
        raise ValueError("Evaluation phase or methods do not match")
    if protocol.get("selection")!=read(SELECTION):
        raise ValueError("Evaluation used a different candidate seal")
    key="interval_calibration" if phase=="calibration" else phase
    config=acceptance["simulation"]
    first,count=config[key+"_seed_first"],config[key+"_count"]
    if protocol.get("count")!=count:
        raise ValueError("Evaluation did not use the full prespecified seed count")
    if stability:
        trial=acceptance["finite_pixel_stability"]
        fields=("seed","scenario","method","pattern","amplitude_px")
        expected={(seed,scenario,method,pattern,amplitude)
                  for seed in range(first,first+count) for scenario in trial["scenarios"]
                  for method in methods for pattern in trial["patterns"]
                  for amplitude in trial["amplitude_euclidean_px"]}
    else:
        fields=("seed","scenario","method")
        expected={(seed,scenario,method) for seed in range(first,first+count)
                  for scenario in SCENARIOS for method in methods}
    actual=[tuple(row[k] for k in fields) for row in rows]
    if len(actual)!=len(set(actual)) or set(actual)!=expected:
        raise ValueError("Evaluation has duplicate, missing or unexpected observations")
    for row in rows:
        if not 0<=row["available"]<=row["planned"]:
            raise ValueError("Invalid prediction coverage counts")
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("development","calibration","test"),default="development")
    parser.add_argument("--methods",nargs="+",default=["baseline"])
    parser.add_argument("--count",type=int)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    protocol=read(ACCEPTANCE)["simulation"]
    key="interval_calibration" if args.phase=="calibration" else args.phase
    count=args.count or protocol[key+"_count"]
    selection=None
    if args.phase!="development":
        selection=check_selection(args.methods)
        if count!=protocol[key+"_count"]:
            raise ValueError("Frozen evaluation uses all planned seeds")
    first=protocol[key+"_seed_first"]
    path=args.out or OUT/args.phase
    path.mkdir(parents=True,exist_ok=True)
    jobs=[(seed,scenario,args.methods) for seed in range(first,first+count) for scenario in SCENARIOS]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in pool.map(worker,jobs):
            rows.extend(group)
            print(group[0]["seed"],group[0]["scenario"],[(r["method"],r["available"]) for r in group],flush=True)
    if selection is not None and check_selection(args.methods)!=selection:
        raise ValueError("Candidate seal changed while evaluation was running")
    write_json(path/"runs.json",rows)
    write_json(path/"summary.json",summarize(rows,args.methods))
    write_json(path/"protocol.json",dict(acceptance=read(ACCEPTANCE),phase=args.phase,selection=selection,
               generator_sha=source_digest(ROOT/"badminton/depth2_cases.py"),
               evaluator_sha=source_digest(Path(__file__)),methods=args.methods,count=count))


if __name__=="__main__":
    main()
