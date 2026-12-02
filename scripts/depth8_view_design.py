"""Test changing the measurement-design objective, keeping the three-frame budget."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.camera import look_at_camera
from badminton.depth2_cases import ROOT,create_case
from badminton.depth7_sparse_view import SparseView,fit_sparse
from badminton.depth8_view_design import compare_designs
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read,source_digest
from scripts.depth7_sparse_view import measure,metrics


OUT=ROOT/"results/depth8/view-design"
CONFIG=ROOT/"configs/depth8/view-design.json"


def work(job):
    seed,scenario=job
    cfg=read(CONFIG)
    old=read(ROOT/"configs/depth7/sparse-view.json")
    c=create_case(seed,scenario)
    spec=old["second_camera"]
    cam=look_at_camera(spec["center_m"],spec["target_m"],spec["focal_px"],spec["image_size"])
    designs={}
    def choose(p,l,x,w):
        designs.update(compare_designs(p,l,x,w,c.score_time,cam,cfg["clock_sd_s"],cfg["packet_size"]))
    with threadpool_limits(limits=1):
        fit_sparse(c.camera,c.observations,c.fit_mask,SparseView(cam,np.zeros(0),np.zeros((0,2))),design=choose)
        archived=next(r for r in read(ROOT/"results/depth7/sparse-view/designs.json")
                      if r["seed"]==seed and r["scenario"]==scenario and r["clock_sd_s"]==cfg["clock_sd_s"])
        assert designs["mean"]["indices"]==archived["indices"]
        rng=np.random.default_rng([seed,old["noise_seed_suffix"]])
        offset=float(rng.normal())*cfg["clock_sd_s"]
        noise=rng.normal(size=(len(c.score_time),2))*old["pixel_sd"]
        rows,changes=[],[]
        directions=[r for r in read(ROOT/"results/depth4/pixel-audit/directions.json") if r["seed"]==seed and r["status"]=="ok"]
        for label,selection in designs.items():
            indices=np.array(selection["indices"])
            times=c.score_time[indices]
            uv,visible=measure(c,cam,times,offset,noise[indices])
            if not visible.all():
                raise RuntimeError("Selected extra frame is outside the native sensor")
            packet=SparseView(cam,times,uv,old["pixel_sd"],cfg["clock_sd_s"])
            audit={}
            nominal=fit_sparse(c.camera,c.observations,c.fit_mask,packet,audit).predict(c.score_time)[0]
            if label=="mean":
                r=next(r for r in read(ROOT/"results/depth7/sparse-view/runs.json") if r["seed"]==seed and r["scenario"]==scenario
                       and r["clock_sd_s"]==cfg["clock_sd_s"] and r["packet_size"]==cfg["packet_size"])
                np.testing.assert_allclose(nominal,r["prediction_m"],atol=1e-8,rtol=0.)
                np.testing.assert_allclose(uv,archived["pixels"],atol=1e-12,rtol=0.)
            rows.append(dict(seed=seed,scenario=scenario,design=label,selection=selection,pixels=uv.tolist(),
                             shared_actual_clock_offset_s=offset,**audit,**metrics(nominal,c)))
            if scenario=="manual_clean":
                for direction in directions:
                    for sign in (-1,1):
                        observed=replace(c.observations,uv=c.observations.uv+sign*3*np.array(direction["direction"]))
                        shifted=fit_sparse(c.camera,observed,c.fit_mask,packet).predict(c.score_time)[0]
                        good=np.isfinite(nominal).all(axis=1)&np.isfinite(shifted).all(axis=1)
                        delta=shifted[good]-nominal[good]
                        changes.append(dict(seed=seed,scenario=scenario,design=label,source=direction["method"],sign=sign,
                            paired_available=int(good.sum()),path_change_m=float(np.linalg.norm(delta)/np.sqrt(good.sum())),
                            maximum_point_change_m=float(np.linalg.norm(delta,axis=1).max()),**metrics(shifted,c)))
    print(seed,scenario,[(r["design"],r["selection"]["times_s"],round(np.sqrt(r["xyz_sse"]/r["available"]),3)) for r in rows],flush=True)
    return rows,changes


def main():
    cfg=read(CONFIG)
    rows,changes=[],[]
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for a,b in pool.map(work,[(s,c) for s in cfg["seeds"] for c in cfg["scenarios"]]):
            rows.extend(a)
            changes.extend(b)
    write_json(OUT/"runs.json",dict(nominal=rows,changes=changes,
        source_hashes={s:source_digest(ROOT/s) for s in ["configs/depth8/view-design.json","badminton/depth8_view_design.py",
           "scripts/depth8_view_design.py","badminton/depth7_sparse_view.py"]}))


if __name__=="__main__":
    main()
