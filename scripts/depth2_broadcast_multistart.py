"""Compare reproducible body-only and fixed-clock starts without access to the unperturbed solution."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import json

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_broadcast_pose import BodyContact
from badminton.rally import _initial_states,fit_rally
from badminton.reconstruct_rally import finite_values,from_bundle
from scripts.depth2_broadcast_features import CFG, OUT, ROOT, read_json, source, write_json,archive_hash
from scripts.depth2_broadcast_stability import stroke_mask


def run(job):
    tag,region,axis,amplitude,strategies = job
    auto = source(tag)[0]
    feat = read_json(OUT/"features"/(tag+".json"))
    t = np.array(auto["times_s"])
    tau = np.array([c["time_s"] for c in feat["contacts"]])
    mask = np.array(auto["fit_mask"],bool) & np.array(auto["view_mask"],bool)
    points = np.array(auto["uv"],float)
    _,short = stroke_mask(t,tau,mask,points,feat["left_censored"])
    use = mask & np.isfinite(points).all(1)
    if region=="short_flight":
        use &= short
    points[use,axis] += amplitude
    bundle = dict(camera=auto["camera"],times_s=t,uv=points,fit_mask=mask,contacts=feat["contacts"],
                  feet_xy_m=[r["foot_xy"] or [None,None] for r in feat["rows"]],terminal=feat["terminal"],
                  source="automatic RGB after prescribed finite challenge")
    cam,obs,used = from_bundle(bundle)
    pose = BodyContact(cam,feat["rows"],"forearm_tip",CFG)
    def fit(warm=None,fixed=False):
        return fit_rally(cam,obs,used,fixed_k=CFG["fit"]["fixed_drag"],max_nfev=CFG["fit"]["max_nfev"],
                         warm_start=warm,contact_evidence=pose,estimate_times=not fixed)
    candidates = {}
    with threadpool_limits(limits=1):
        candidates["cold"] = fit()
        if "ground" in strategies:
            states = _initial_states(cam,obs,np.zeros_like(used),feat["terminal"]["time_s"],CFG["fit"]["fixed_drag"])
            seed = SimpleNamespace(launches=states,contact_times_s=tau,k=np.full(len(tau),CFG["fit"]["fixed_drag"]))
            candidates["ground"] = fit(seed)
        if "fixed" in strategies:
            anchored = fit(fixed=True)
            candidates["fixed"] = fit(anchored)
        result = {}
        for key,f in candidates.items():
            xyz,_ = f.predict(t)
            result[key] = dict(xyz=finite_values(xyz),contacts=finite_values(f.launches[:,:3]),
                               status=f.segment_status,cost=float(f.cost),nfev=int(f.nfev))
    winner = max(candidates,key=lambda key:(candidates[key].segment_status.count("ok"),-candidates[key].cost))
    print(tag,region,axis,amplitude,winner,{k:round(f.cost,2) for k,f in candidates.items()},flush=True)
    return dict(tag=tag,region=region,axis="uv"[axis],amplitude=amplitude,winner=winner,results=result)


def compare(target,base,cam,active):
    reference = np.array(base["xyz"],float)
    target_xyz = np.array(target["xyz"],float)
    mask = active & np.isfinite(reference).all(1) & np.isfinite(target_xyz).all(1)
    dx = target_xyz[mask]-reference[mask]
    ray = reference[mask]-cam
    ray /= np.linalg.norm(ray,axis=1,keepdims=True)
    distance = np.linalg.norm(dx,axis=1)
    available = np.isfinite(target_xyz).all(1)
    contact_allowed = (np.array(base["status"])=="ok") & (np.array(target["status"])=="ok")
    contact = np.linalg.norm(np.array(target["contacts"])[contact_allowed]-np.array(base["contacts"])[contact_allowed],axis=1)
    along = np.abs(np.sum(dx*ray,axis=1))
    return dict(n=int(mask.sum()),active=int(active.sum()),available=int((active&available).sum()),
                rms_m=float(np.sqrt(np.mean(distance**2))) if len(dx) else None,
                p90_m=float(np.quantile(distance,.9)) if len(dx) else None,max_m=float(distance.max()) if len(dx) else None,
                ray_p90_m=float(np.quantile(along,.9)) if len(dx) else None,ray_max_m=float(along.max()) if len(dx) else None,
                contact_max_m=float(contact.max()) if len(contact) else None)


def checkpointed(job):
    tag,region,axis,amp,strategies=job
    dependencies=["scripts/depth2_broadcast_multistart.py","badminton/rally.py","badminton/depth2_broadcast_pose.py",
                  "configs/depth2/broadcast.json",f"results/depth2/broadcast/features/{tag}.json"]
    digest="-".join(archive_hash(ROOT/file)[:10] for file in dependencies)
    directory=ROOT/"data/work/depth2/multistart"/digest
    directory.mkdir(parents=True,exist_ok=True)
    file=directory/("-".join([tag,region,str(axis),str(amp)]+list(strategies))+".json")
    if file.is_file():
        return read_json(file)
    result=run(job)
    temporary=file.with_suffix(".tmp")
    temporary.write_text(json.dumps(result,separators=(",",":"),allow_nan=False),encoding="utf8")
    temporary.replace(file)
    return result


def summarize(rows):
    tags={r["tag"] for r in rows}
    summaries=[]
    for tag in sorted(tags):
        zero=next(r for r in rows if r["tag"]==tag and r["amplitude"]==0)
        feat=read_json(OUT/"features"/(tag+".json"))
        auto=source(tag)[0]
        t=np.array(auto["times_s"])
        active=(t>=feat["contacts"][0]["time_s"]-1e-7)&(t<=feat["terminal"]["time_s"]+1e-7)
        cam=np.array(auto["camera"]["center_world_m"])
        for row in rows:
            if row["tag"]!=tag:
                continue
            strategies=list(row["results"])+["best"]
            for key in strategies:
                choice=row["winner"] if key=="best" else key
                base=zero["winner"] if key=="best" else key
                new=row["results"][choice]
                summaries.append(dict(tag=tag,method=key,selected=choice,nominal_selected=base,
                                cost=new["cost"],statuses=new["status"],region=row["region"],axis=row["axis"],
                                amplitude=row["amplitude"],**compare(new,zero["results"][base],cam,active)))
    return summaries


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("pilot","full"))
    cli.add_argument("--workers",type=int,default=5)
    cli.add_argument("--tags",nargs="+",default=["bangkok_1_02_00"])
    cli.add_argument("--strategies",nargs="+",choices=("ground","fixed"),default=["ground","fixed"])
    args=cli.parse_args()
    jobs=[]
    for tag in args.tags:
        challenges=[("global",0,0)]
        if args.phase=="pilot":
            challenges += [("short_flight",1,n) for n in (-1,-2,-3)]
        else:
            challenges += [(r,a,n) for a in (0,1) for r in ("global","short_flight") for n in (-3,-2,-1,1,2,3)]
        jobs += [(tag,r,a,n,args.strategies) for r,a,n in challenges]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(checkpointed,jobs))
    for tag in args.tags:
        selected=[r for r in rows if r["tag"]==tag]
        write_json(OUT/("multistart-"+args.phase+"-"+tag+".json"),dict(strategies=args.strategies,rows=summarize(selected)))
