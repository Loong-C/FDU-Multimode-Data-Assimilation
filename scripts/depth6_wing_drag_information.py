"""Endpoint Fisher diagnostics after including log drag as a seventh nuisance coordinate."""
import numpy as np
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import reference_motion
from badminton.depth6_wings import wing_case
from badminton.depth_information import scaled_jacobian,whiten_pixels
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read,source_digest
from scripts.depth6_wings import OUT,ROOT


def information(A,g,logk=None):
    U,s,Vt=np.linalg.svd(A,full_matrices=A.shape[0]<A.shape[1])
    rank=int(np.sum(s>1e-8*s[0])) if len(s) else 0
    def resolved(h):
        null=Vt[rank:]@h
        return np.linalg.norm(null)<=1e-8*max(1.,np.linalg.norm(h))
    def sensitivities(h):
        return (Vt[:rank]@h)/s[:rank]
    valid=resolved(g)
    v=sensitivities(g) if valid else None
    result=dict(rank=rank,dimension=A.shape[1],singular_values=np.pad(s,(0,len(Vt)-len(s))).tolist(),
                los_unbounded=not valid,los_sd_m=float(np.linalg.norm(v)) if valid else None)
    if logk is not None:
        k=sensitivities(logk) if resolved(logk) else None
        result.update(logk_unbounded=k is None,logk_sd=None if k is None else float(np.linalg.norm(k)),
            los_logk_correlation=float(v@k/(np.linalg.norm(v)*np.linalg.norm(k))) if k is not None and v is not None else None)
    return result


def wing(case,dt,j):
    T=float(dt[j])
    anchor=T if j==0 else 0.
    x0=np.r_[case.true_launches[j],np.log(case.true_drag[j])]
    used=case.fit_mask&(case.owner==j)
    times=case.score_time[used]-case.true_contact_times[j]
    cov=case.observations.covariance_px2[used]
    prior=read(ROOT/"configs/depth4/rally-drag.json")["within_log_sd"]
    def render(x):
        sol=reference_motion(x[:6],T,np.exp(x[6]))
        return np.r_[case.true_camera.project(sol(times)[:3].T).ravel(),sol(anchor)[:3]]
    raw=render(x0)
    ray=raw[-3:]-case.true_camera.center
    ray/=np.linalg.norm(ray)
    def with_scales(scales,step):
        jac=scaled_jacobian(render,x0,scales,step=step)
        A=whiten_pixels(jac[:-3].reshape(-1,2,7),cov)
        g=ray@jac[-3:]
        measure_k=np.r_[np.zeros(6),scales[-1]]
        free=information(A,g,measure_k)
        fixed=information(A[:,:6],g[:6])
        informed=information(np.vstack((A,measure_k/prior)),g,measure_k)
        adjusted=A[:,-1]-A[:,:6]@np.linalg.lstsq(A[:,:6],A[:,-1],rcond=1e-8)[0]
        d=float(np.linalg.norm(adjusted)/scales[-1])
        return dict(fixed=fixed,free=free,calibrated_prior=informed,profiled_pixel_information_per_logk_squared=d*d,
                    profiled_likelihood_logk_sd=1/d if d>1e-12 else None,endpoint_logk_derivative_m=float(g[-1]/scales[-1]))
    scales=np.array([1.,1.,1.,10.,10.,10.,.1])
    r=with_scales(scales,1e-4)
    half=with_scales(scales,5e-5)
    other=with_scales(np.array([.5,2.,1.5,8.,25.,6.,.35]),1e-4)
    ref=r["free"]["los_sd_m"]
    checks=dict(halfstep_relative_los_sd_difference=abs(half["free"]["los_sd_m"]/ref-1) if ref is not None else None,
                alternate_units_relative_los_sd_difference=abs(other["free"]["los_sd_m"]/ref-1) if ref is not None else None,
                external_logk_prior_sd=prior)
    return dict(seed=case.seed,scenario=case.scenario,wing=j+1,training_centers=int(used.sum()),**r,**checks)


def main():
    source=read(OUT/"acquisition-information.json")
    rows=[]
    with threadpool_limits(limits=1):
        for view in ("fuzhou","stage4_oblique"):
            for a in (1.,1.5,2.):
                c,dt,_=wing_case(87001,"manual_clean",a,view)
                old=next(r for r in source if (r["seed"],r["scenario"],r["view"],r["scale"])==(87001,"manual_clean",view,a))
                for j,prior in zip((0,2),old["wing_information"]):
                    row=wing(c,dt,j)
                    value=row["fixed"]["los_sd_m"]
                    if abs(value-prior["los_sd_m"])/value>1e-5:
                        raise AssertionError("Existing six-state fixed-k endpoint SD not reproduced")
                    rows.append(dict(view=view,scale=a,**row))
    identity=information(np.array([[1.,0.],[0.,0.]]),np.array([1.,0.]),np.array([0.,1.]))
    unbounded=information(np.array([[1.,0.],[0.,0.]]),np.array([1.,1.]),np.array([0.,1.]))
    if identity["los_sd_m"]!=1. or not unbounded["los_unbounded"] or unbounded["los_sd_m"] is not None:
        raise AssertionError("A null space was converted into falsely finite information")
    path=ROOT/"results/depth6/wing-logk-information.json"
    write_json(path,dict(scale_m_m_per_s_logk=[1.,1.,1.,10.,10.,10.,.1],rank_relative_threshold=1e-8,
        target="LOS of wing 1 endpoint / wing 3 launch, true camera and event times, truth-local independent pixel errors",
        rows=rows,nullspace_audit=dict(identified_functional=identity,unbounded_functional=unbounded),
        source_sha256=source_digest(ROOT/"scripts/depth6_wing_drag_information.py")))
    fig=Figure(figsize=(10,4.1),layout="constrained")
    for ax,view in zip(fig.subplots(1,2),("fuzhou","stage4_oblique")):
        for j,style in ((1,"o-"),(3,"s--")):
            g=[r for r in rows if r["view"]==view and r["wing"]==j]
            for mode,c in (("fixed","#32739e"),("free","#bd6144"),("calibrated_prior","#42936c")):
                ax.plot([r["scale"] for r in g],[r[mode]["los_sd_m"] for r in g],style,color=c,
                        label=f"Flight {j}, {mode.replace('_',' ')}")
        ax.set_title("Fuzhou" if view=="fuzhou" else "Stage 4 oblique")
        ax.set_ylabel("Endpoint LOS SD (m)")
        ax.set_xticks([1,1.5,2],["1×","1.5×","2×"])
        ax.set_xlabel("Wing duration")
        ax.grid(axis="y",alpha=.25)
    fig.axes[-1].legend(fontsize=7)
    fig.savefig(path.with_suffix(".png"),dpi=150)


if __name__=="__main__":
    main()
