"""Fixed baseline weak pixel challenge for new evidence; same perturbed inputs in every row."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import create_case
from badminton.depth3_body import BodyReach
from badminton.depth3_rally import fit_depth3_rally
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator
from scripts.depth2_weak_pixels import amplified_direction
from scripts.depth3_rally_body import generate_packets
from scripts.depth3_rally_develop import OUT


def run(seed):
    with threadpool_limits(limits=1):
        case=create_case(seed,"manual_clean")
        frozen=fit_estimator("baseline",case)
        direction,_=amplified_direction(case,frozen)
        packets,_,signs=generate_packets(case)
        body=BodyReach(case.camera,case.observations.feet_xy_m,packets,moment=True)
        body_vector=BodyReach(case.camera,case.observations.feet_xy_m,packets,moment=True,vector_residual=True)
        oracle=BodyReach(case.camera,case.observations.feet_xy_m,packets,moment=True,
                         viewing_sign={j:(value,1.) for j,value in signs.items()})
        rows=[]
        for label,method,known,body_evidence in (
                ("feet_posture_white","replicate",(),None),
                ("known_passage_soft","passage_soft",(0,1),None),
                ("known_passage_conditional","passage_conditional",(0,1),None),
                ("height_moment","multistart",(),body),
                ("height_moment_vector","multistart",(),body_vector),
                ("oracle_sign100_moment","multistart",(),oracle)):
            def predict(obs):
                fit=fit_depth3_rally(case.camera,obs,case.fit_mask,method=method,
                                     confirmed_crossings=known,body_reach=body_evidence)
                return fit.predict(case.score_time)[0]
            nominal=predict(case.observations)
            for sign in (-1,1):
                changed=replace(case.observations,uv=case.observations.uv+3*sign*direction)
                xyz=predict(changed)
                use=np.isfinite(nominal).all(axis=1)&np.isfinite(xyz).all(axis=1)
                delta=(xyz-nominal)[use]
                rows.append(dict(seed=seed,method=label,sign=sign,available=int(use.sum()),
                                 planned=len(use),path_change_m=float(np.linalg.norm(delta)/np.sqrt(use.sum()))
                                 if use.any() else None,
                                 max_point_m=float(np.max(np.linalg.norm(delta,axis=1))) if use.any() else None))
        print(seed,flush=True)
        return rows


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[r for block in pool.map(run,(87001,87012,87018)) for r in block]
    write_json(OUT/"weak-pixel-development.json",rows)
