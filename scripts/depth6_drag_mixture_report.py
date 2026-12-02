"""Evidence normalization invariants, paired accuracy and model-weight response to small pixel shifts."""
from types import SimpleNamespace

import numpy as np
from matplotlib.figure import Figure
from scipy.linalg import block_diag

from badminton.depth2_rally import _bounded_clock
from badminton.depth6_drag_mixture import normalized_log_mass
from badminton.posterior import flight_states
from badminton.reconstruct import write_json,write_rows
from scripts.depth2_evaluate import read,source_digest
from scripts.depth6_drag_mixture import CFG,OUT,RESULTS,ROOT


def gaussian_integral(jac,x,r,scale,tv,vary,low,high,prior):
    p=SimpleNamespace(scale=np.asarray(scale),tv=tv,vary=vary,low=np.asarray(low),high=np.asarray(high))
    opt=SimpleNamespace(jac=np.asarray(jac),x=np.asarray(x),fun=np.asarray(r),cost=.5*np.dot(r,r))
    _,mass=_bounded_clock(p,opt)
    return normalized_log_mass(p,mass,prior)


def evidence_audit():
    A=np.array([[2.,.4,-.2,8.1],[.3,1.7,12.,-.6],[.7,.4,23.,5.],[.4,-.8,3.2,30.]])
    x=np.array([1.2,-.3,.008,-.011])
    lo=[-100,-100,-.025,-.025]
    hi=[100,100,.025,.025]
    scale=np.array([1.2,.7,.02,.02])
    common=gaussian_integral(A,x,np.zeros(4),scale,2,[1,2],lo,hi,None)
    sigma=.042941022878993915**2*np.eye(3)+.007627201375653061**2*np.ones((3,3))
    zz=block_diag(A,np.linalg.inv(np.linalg.cholesky(sigma)))
    aug=gaussian_integral(zz,np.r_[x,np.zeros(3)],np.zeros(7),np.r_[scale,[.35]*3],2,[1,2],lo+[-2]*3,hi+[2]*3,sigma)
    rescaled=gaussian_integral(zz,np.r_[x,np.zeros(3)],np.zeros(7),[.2,12.,.3,.004,2.,.005,.1],2,[1,2],lo+[-2]*3,hi+[2]*3,sigma)
    # One measured optional log parameter. The analytic alternative is
    # N(y;0,noise^2+tau^2), the fixed model N(y;0,noise^2).
    check=[]
    for y,tau,noise in ((0.,.05,.08),(.12,.05,.08),(-.25,.18,.06)):
        value=tau*tau*y/(tau*tau+noise*noise)
        m0=gaussian_integral([[1.],[0.]],[0.],[0.,-y/noise],[.4],1,[],[-10.],[10.],None)
        m1=gaussian_integral([[1.,0.],[0.,1/noise],[0.,1/tau]],[0.,value],[0.,(value-y)/noise,value/tau],
            [.4,.35],1,[],[-10.,-10.],[10.,10.],np.eye(1)*tau**2)
        exact=-.5*np.log1p((tau/noise)**2)+.5*y*y*(1/noise**2-1/(noise**2+tau**2))
        check.append(dict(y=y,tau=tau,noise=noise,computed=m1-m0,analytic=exact,absolute_error=abs(m1-m0-exact)))
    if max(abs(aug-common),abs(aug-rescaled),max(r["absolute_error"] for r in check))>1e-9:
        raise AssertionError("Physical prior/volume normalization failed")
    return dict(uninformative_three_logk_log_bayes_factor=aug-common,unit_rescaling_log_evidence_difference=aug-rescaled,
                analytic_one_dimensional_log_bayes_factors=check)


def accuracy(rows,weights):
    cfg=read(CFG)
    output=[]
    for v in cfg["views"]:
        for sc in cfg["scenarios"]:
            for a in cfg["wing_scales"]:
                g=[r for r in rows if (r["view"],r["scenario"],r["scale"])==(v,sc,a)]
                w=[r["slab_probability"] for r in weights if (r["view"],r["scenario"],r["scale"])==(v,sc,a) and r["slab_probability"] is not None]
                for m in ("fixed","slab","mixture"):
                    est={r["seed"]:r for r in g if r["method"]==m}
                    fix={r["seed"]:r for r in g if r["method"]=="fixed"}
                    values=np.array([[est[s]["common_short"]["los_sse"],fix[s]["common_short"]["los_sse"],
                        est[s]["common_short"]["available"],est[s]["common_all"]["xyz_sse"],est[s]["common_all"]["available"]]
                        for s in cfg["development_seeds"]])
                    total=values.sum(axis=0)
                    rng=np.random.default_rng(422268)
                    reps=values[rng.integers(len(values),size=(10000,len(values)))].sum(axis=1)
                    reps=reps[reps[:,2]>0]
                    interval=np.quantile(np.sqrt(reps[:,0]/reps[:,2])-np.sqrt(reps[:,1]/reps[:,2]),[.025,.975])
                    output.append(dict(view=v,scenario=sc,scale=a,method=m,common_all=int(total[4]),common_short=int(total[2]),
                        own_short=sum(r["short"]["available"] for r in est.values()),full_xyz_rmse_m=np.sqrt(total[3]/total[4]),
                        short_los_rmse_m=np.sqrt(total[0]/total[2]),against_fixed_los_ci_low=interval[0],against_fixed_los_ci_high=interval[1],
                        slab_probability_min=min(w),slab_probability_median=np.median(w),slab_probability_max=max(w)))
    return output


def stress(rows):
    out=[]
    gkeys=sorted({(r["view"],r["scenario"],r["scale"]) for r in rows})
    for v,sc,a in gkeys:
        for m in ("fixed","slab","mixture"):
            g=[r for r in rows if (r["view"],r["scenario"],r["scale"],r["method"])==(v,sc,a,m)]
            w=[r["changed_slab_probability"] for r in g if r["changed_slab_probability"] is not None]
            d=dict(view=v,scenario=sc,scale=a,method=m,probes=len(g),weight_original=g[0]["nominal_slab_probability"],
                   weight_min=min(w),weight_max=max(w),weight_max_change=max(abs(x-g[0]["nominal_slab_probability"]) for x in w))
            for part in ("all","short"):
                d[part+"_common_min"]=min(r["common_"+part]["available"] for r in g)
                d[part+"_planned"]=g[0]["native_planned" if part=="all" else "short_planned"]
                vals=[np.sqrt(r["common_"+part]["xyz_sse"]/r["common_"+part]["available"]) for r in g if r["common_"+part]["available"]]
                d[part+"_max_path_change_rms_m"]=max(vals) if vals else None
            out.append(d)
    return out


def verify_native(rows):
    old=read(OUT/"historical-shrinkage.json")
    index={(r["seed"],r["scenario"],r["view"],r["scale"],r["method"]):r for r in old}
    maxk=maxsse=0.
    for r in rows:
        if r["method"] not in ("fixed","slab"):
            continue
        m="fixed" if r["method"]=="fixed" else "hierarchical_dates"
        prev=index[r["seed"],r["scenario"],r["view"],r["scale"],m]
        if prev["all"]["available"]!=r["all"]["available"]:
            raise AssertionError("Previously frozen pure-model coverage differs")
        maxk=max(maxk,np.max(abs(np.asarray(r["k"])-prev["estimated_drag_per_m"])))
        maxsse=max(maxsse,abs(r["all"]["xyz_sse"]-prev["all"]["xyz_sse"]))
    if maxk>2e-6 or maxsse>1e-4:
        raise AssertionError("Pure-model replication differs materially")
    return dict(pure_model_cases=len(index),maximum_drag_difference_per_m=maxk,maximum_full_time_sse_difference=maxsse)


def plot(stats,probes):
    fig=Figure(figsize=(12.4,4.),layout="constrained")
    axes=fig.subplots(1,3)
    scales=[1.,1.5,2.]
    for sc,linestyle in (("manual_clean","-"),("combined","--")):
        for m,label,color in (("fixed","Fixed","#42687f"),("slab","Historical shrinkage","#ad6539"),("mixture","Evidence average","#35956f")):
            g=[r for r in stats if (r["view"],r["scenario"],r["method"])==("stage4_oblique",sc,m)]
            axes[0].plot(scales,[r["short_los_rmse_m"] for r in g],"o"+linestyle,color=color,label=f"{label}, {sc}")
        g=[r for r in stats if (r["view"],r["scenario"],r["method"])==("stage4_oblique",sc,"mixture")]
        axes[1].plot(scales,[r["slab_probability_median"] for r in g],"o"+linestyle,label=sc)
        axes[1].fill_between(scales,[r["slab_probability_min"] for r in g],[r["slab_probability_max"] for r in g],alpha=.18)
        g=[r for r in probes if (r["view"],r["scenario"],r["method"])==("stage4_oblique",sc,"mixture")]
        axes[2].plot([r["scale"] for r in g],[r["weight_original"] for r in g],"o"+linestyle,label=sc)
        axes[2].fill_between([r["scale"] for r in g],[r["weight_min"] for r in g],[r["weight_max"] for r in g],alpha=.18)
    for axis,title in zip(axes,("Short LOS RMSE (m), oblique","Slab weights over six rallies","Weight range under 3 px, seed 87001")):
        axis.set_title(title,fontsize=10)
        axis.set_xticks(scales,["1×","1.5×","2×"])
        axis.grid(axis="y",alpha=.25)
        axis.legend(fontsize=6)
    fig.savefig(RESULTS/"drag-weight-and-accuracy.png",dpi=150)


def main():
    rows=read(RESULTS/"nominal.json")
    weights=read(RESULTS/"weights.json")
    weak=read(RESULTS/"pixel-probes.json")
    checks=evidence_audit()|verify_native(rows)
    checks["fallback_nominal"]=sum("fallback" in w for w in weights)
    checks["fallback_perturbed"]=sum(r["fallback"] is not None for r in weak if r["method"]=="mixture")
    checks["min_nontime_margin_scaled"]=min(b["smallest_nontime_parameter_margin_scaled"] for w in weights if "fixed" in w
        for model in ("fixed","slab") for b in w[model]["branches"])
    seams=[]
    for r in rows:
        if r["method"]=="mixture":
            for j in range(len(r["k"])-1):
                dt=r["contact_times_s"][j+1]-r["contact_times_s"][j]
                end=flight_states(r["launches"][j],[dt],r["k"][j])[0,:3]
                seams.append(np.linalg.norm(end-r["launches"][j+1][:3]))
    checks["max_mixture_seam_m"]=float(max(seams))
    stats=accuracy(rows,weights)
    probes=stress(weak)
    write_rows(RESULTS/"accuracy.csv",stats)
    write_rows(RESULTS/"weight-stability.csv",probes)
    write_json(RESULTS/"normalization-audit.json",checks)
    plot(stats,probes)
    files=["configs/depth6/drag-mixture.json","badminton/depth6_drag_mixture.py","scripts/depth6_drag_mixture.py",
           "scripts/depth6_drag_mixture_report.py","badminton/depth2_rally.py","badminton/depth3_rally.py","badminton/depth4_drag.py"]
    write_json(RESULTS/"manifest.json",dict(source_hashes={p:source_digest(ROOT/p) for p in files},
        result_hashes={p.name:source_digest(p) for p in sorted(RESULTS.glob("*.json")) if p.name!="manifest.json"}))


if __name__=="__main__":
    main()
