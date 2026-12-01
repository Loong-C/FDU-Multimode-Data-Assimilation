"""Finite pixel changes in a locally amplified input direction, with full refits.

The direction is chosen using only the frozen baseline and observed input.
It is a Gauss--Newton diagnostic, not a certified worst-case or posterior bound.
Truth is used only after every candidate trajectory has been estimated.
"""

import argparse
from dataclasses import replace
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import create_case, ROOT
from badminton.depth_information import scaled_jacobian
from badminton.flight import DEFAULT_DRAG
from badminton.posterior import flight_states, soft_l1_residual
from badminton.rally import _RallyProblem
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator, source_digest


def path(problem,x,times):
    tau,velocity,k=problem.unpack(x)
    contacts=problem.evaluate(x,False)[2]
    owner=np.searchsorted(tau,times,side="right")-1
    result=np.full((len(times),3),np.nan)
    for j in range(problem.n):
        use=owner==j
        if use.any():
            result[use]=flight_states(np.r_[contacts[j],velocity[j]],times[use]-tau[j],k[j])[:,:3]
    return result


def amplified_direction(case,baseline):
    problem=_RallyProblem(case.camera,case.observations,case.fit_mask,True,"fixed",DEFAULT_DRAG,
                          False,True,baseline)
    x=problem.x0
    residual,jac,_,_=problem.evaluate(x,True)
    world=path(problem,x,problem.t)
    raw=np.einsum("nij,nj->ni",problem.whitener,case.camera.project(world)-problem.uv)
    _,robust=soft_l1_residual(raw,2.,derivative=True)
    sensor=robust[:,:,None]*problem.whitener
    B=np.zeros((len(residual),2*len(problem.t)))
    for j,block in enumerate(sensor):
        B[2*j:2*j+2,2*j:2*j+2]=block
    # Fixed physical scales are applied before the linear inverse.
    scaled=jac*problem.scale
    parameter_response=np.linalg.lstsq(scaled,B,rcond=1e-10)[0]
    Jworld=scaled_jacobian(lambda q:path(problem,q,case.score_time),x,problem.scale)
    response=Jworld.reshape(-1,len(x))@parameter_response/np.sqrt(len(case.score_time))
    _,gain,V=np.linalg.svd(response,full_matrices=False)
    pixel=V[0].reshape(-1,2)
    pixel/=np.max(np.linalg.norm(pixel,axis=1))
    local_shift=(response@pixel.ravel()).reshape(-1,3)*np.sqrt(len(case.score_time))
    out=np.zeros_like(case.observations.uv)
    out[problem.fit_mask]=pixel
    singular=np.linalg.svd(scaled,compute_uv=False)
    return out,dict(scaled_whitened_singular_values=singular.tolist(),
                    local_max_path_rms_gain_per_unit_pixel_vector_m=float(gain[0]),
                    local_predicted_path_change_for_bounded_1px_m=float(np.linalg.norm(local_shift)/np.sqrt(len(local_shift))),
                    maximum_input_shift_px=float(np.max(np.linalg.norm(out,axis=1))),
                    rms_input_shift_px=float(np.linalg.norm(pixel)/np.sqrt(len(pixel))),
                    parameter_scales=problem.scale.tolist())


def run(seed,scenario,methods):
    case=create_case(seed,scenario)
    nominal={method:fit_estimator(method,case) for method in methods}
    base={method:fit.predict(case.score_time)[0] for method,fit in nominal.items()}
    direction,info=amplified_direction(case,nominal["baseline"])
    rows=[]
    predictions={}
    for sign in (-1,1):
        for amplitude in (1,2,3):
            changed=replace(case,observations=replace(case.observations,
                            uv=case.observations.uv+sign*amplitude*direction))
            fitted={m:fit_estimator(m,changed) for m in methods}
            predicted={m:f.predict(case.score_time)[0] for m,f in fitted.items()}
            common=np.logical_and.reduce([np.isfinite(p).all(axis=1)
                                          for p in [*base.values(),*predicted.values()]])
            truth=case.true_states[:,:3]
            ray=truth-case.true_camera.center
            ray/=np.linalg.norm(ray,axis=1)[:,None]
            for method in methods:
                delta=predicted[method]-base[method]
                own=np.isfinite(delta).all(axis=1)
                normal=delta[common]
                radial=np.sum(normal*ray[common],axis=1)
                rows.append(dict(seed=seed,scenario=scenario,method=method,sign=sign,amplitude_px=amplitude,
                    planned=len(own),available=int(own.sum()),common=int(common.sum()),
                    common_path_change_m=float(np.linalg.norm(normal)/np.sqrt(common.sum())),
                    own_path_change_m=float(np.linalg.norm(delta[own])/np.sqrt(own.sum())),
                    maximum_point_change_m=float(np.max(np.linalg.norm(delta[own],axis=1))),
                    radial_change_m=float(np.linalg.norm(radial)/np.sqrt(common.sum())),
                    truth_rmse_m=float(np.linalg.norm(predicted[method][common]-truth[common])/np.sqrt(common.sum())),
                    nominal_truth_rmse_m=float(np.linalg.norm(base[method][common]-truth[common])/np.sqrt(common.sum())),
                    contact_change_m=np.linalg.norm(fitted[method].launches[:,:3]-nominal[method].launches[:,:3],axis=1).tolist()))
                predictions[method,sign,amplitude]=predicted[method]
    return case,rows,info,direction,base,predictions


def plot_example(case,rows,direction,base,predictions,output):
    fig=Figure(figsize=(11,7),layout="constrained")
    ax=fig.add_subplot(221)
    take=case.fit_mask
    t=case.observations.times_s[take]
    ax.plot(t,direction[take,0],label="horizontal")
    ax.plot(t,direction[take,1],label="vertical")
    ax.set(xlabel="Time (s)",ylabel="Pixel change at amplitude 1 px",title="Most amplified local input shape")
    ax.legend()
    ax=fig.add_subplot(222)
    for method in base:
        for sign in (-1,1):
            data=[r for r in rows if r["method"]==method and r["sign"]==sign]
            ax.plot([r["amplitude_px"] for r in data],[r["common_path_change_m"] for r in data],
                    "o-" if sign==1 else "o--",label=f"{method}, sign {sign:+d}")
    ax.set(xlabel="Maximum input displacement (px)",ylabel="3D path change RMS (m)",title="Full cold-start refits")
    ax.legend(fontsize=7)
    for col,method in enumerate(base):
        if col>=2:
            break
        ax=fig.add_subplot(223+col)
        truth=case.true_states[:,:3]
        ax.plot(truth[:,0],truth[:,2],"k-",label="truth")
        ax.plot(base[method][:,0],base[method][:,2],label="nominal fit")
        for sign in (-1,1):
            pred=predictions[method,sign,3]
            ax.plot(pred[:,0],pred[:,2],"--",label=f"3 px, sign {sign:+d}")
        ax.set(xlabel="Court longitudinal x (m)",ylabel="Height (m)",title=method)
        ax.legend(fontsize=7)
    fig.suptitle(f"Development rally {case.seed}: {case.scenario}")
    fig.savefig(output,dpi=150)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[87001,87012,87018])
    parser.add_argument("--methods",nargs="+",default=["baseline","feet_mean"])
    parser.add_argument("--scenario",default="manual_clean")
    parser.add_argument("--out",type=Path,default=ROOT/"results/depth2/simulation/weak-pixels-development")
    args=parser.parse_args()
    if args.methods[0]!="baseline" or any(not 87001<=s<=87024 for s in args.seeds):
        raise ValueError("This exploratory tool is restricted to development seeds and a baseline input direction")
    sources=["scripts/depth2_weak_pixels.py","badminton/depth2_rally.py","badminton/depth2_cases.py","badminton/rally.py"]
    before={p:source_digest(ROOT/p) for p in sources}
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    infos=[]
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            case,data,info,direction,base,predictions=run(seed,args.scenario,args.methods)
            rows.extend(data)
            infos.append(dict(seed=seed,scenario=args.scenario,**info,pixel_direction=direction.tolist()))
            plot_example(case,data,direction,base,predictions,args.out/f"{seed}.png")
            print(seed,[(r["method"],r["sign"],round(r["common_path_change_m"],3))
                        for r in data if r["amplitude_px"]==3],flush=True)
    after={p:source_digest(ROOT/p) for p in sources}
    write_json(args.out/"runs.json",rows)
    write_json(args.out/"directions.json",infos)
    write_json(args.out/"protocol.json",dict(seeds=args.seeds,methods=args.methods,scenario=args.scenario,
               before=before,after=after,unchanged_during_run=before==after,
               status="Development diagnostic, not an acceptance result or globally worst-case bound"))


if __name__=="__main__":
    main()
