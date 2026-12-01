"""Convergence and trajectory-versus-parameter mean checks using original development seeds."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import create_case
from badminton.depth3_rally import fit_depth3_rally
from badminton.reconstruct import write_json
from scripts.depth3_rally_develop import OUT


def rms(a,b):
    return float(np.sqrt(np.sum((a-b)**2)/len(a)))


def run(job):
    seed,scenario=job
    with threadpool_limits(limits=1):
        case=create_case(seed,scenario)
        truth=case.true_states[:,:3]
        records=[]
        paths=[]
        for order in (3,5):
            audit=dict(include_trajectory_averages=True)
            result=fit_depth3_rally(case.camera,case.observations,case.fit_mask,method=f"quadrature{order}",audit=audit)
            point=result.predict(case.score_time)[0]
            mean=np.array(audit["conditional_mean_path"])
            medoid=np.array(audit["physical_medoid_path"])
            use=np.isfinite(point).all(axis=1)
            records.append(dict(seed=seed,scenario=scenario,order=order,planned=len(point),available=int(use.sum()),
                                param_mean_truth_m=rms(point[use],truth[use]),path_mean_truth_m=rms(mean[use],truth[use]),
                                physical_medoid_truth_m=rms(medoid[use],truth[use]),jensen_gap_m=rms(point[use],mean[use]),
                                medoid_to_mean_m=rms(medoid[use],mean[use]),effective_nodes=audit["posterior_effective_nodes"]))
            paths.append(point)
        common=np.isfinite(paths).all(axis=(0,2))
        change=rms(paths[0][common],paths[1][common])
        print(seed,scenario,round(change,4),flush=True)
    return dict(seed=seed,scenario=scenario,order_3_to_5_rms_m=change,checks=records)


def main():
    jobs=[(seed,scenario) for seed in (87001,87007,87012,87018) for scenario in ("manual_clean","combined")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(run,jobs))
    write_json(OUT/"conditional-clock-convergence.json",rows)


if __name__=="__main__":
    main()
