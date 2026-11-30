"""Independently rescore every synthetic rally launch, frame, gap and failure."""

import csv
from collections import defaultdict
from dataclasses import replace
import json
from types import SimpleNamespace

import cv2
import numpy as np

from badminton.posterior import landing_event
from badminton.rally import RallyObservations, TerminalEvent, _RallyProblem
from badminton.reconstruct import write_json
from scripts.stage7a_simulation import CONFIG, METHODS, OUT, fitted, generate, propagate


def native_projection(cam, xyz):
    rot,_ = cv2.Rodrigues(cam.R)
    points,_ = cv2.projectPoints(np.asarray(xyz,dtype=float),rot,cam.t,cam.K,np.zeros(5))
    return points.reshape(-1,2)


def coordinates(rows):
    return np.array([[float(r[c]) if r[c] else np.nan for c in ("x","y","z")] for r in rows])


def landing_uncertainty(obs, ref, fit):
    """Propagate the full correlated MAP curvature to absolute touchdown time and xy."""
    mode = "shared" if fit["method"]=="shared_terminal" else "fixed"
    solved = SimpleNamespace(launches=np.array(fit["launches"]),k=np.array(fit["k"]),
                             contact_times_s=np.array(fit["estimated_times_s"]))
    terminal = TerminalEvent("ground",obs.terminal_nominal,"simulated noisy event",CONFIG["sensors"]["terminal_sigma_s"])
    data = RallyObservations(obs.t,obs.uv,obs.contacts,source="simulated A",feet_xy_m=obs.feet,terminal=terminal)
    p = _RallyProblem(obs.camera,data,~obs.hold,True,mode,.217,True,True,solved)
    _, jac, pos, contact_jac = p.evaluate(p.x0,True)
    _,s,vt = np.linalg.svd(jac,full_matrices=False)
    if s[-1]<=1e-10*s[0] or fit["segment_status"][-1]!="ok":
        return dict(status="no_reliable_local_curvature")
    np.testing.assert_allclose(pos,solved.launches[:,:3],atol=2e-7)
    # Landing map depends on final launch (r,v), log k and time origin.
    # Chain rule transports uncertainty from all earlier racket contacts.
    launch = np.r_[solved.launches[-1],np.log(solved.k[-1])]
    def endpoint(x):
        tof,xy = landing_event(x[:6],np.exp(x[6]))
        return np.r_[tof,xy]
    predicted = endpoint(launch)
    predicted[0]+=solved.contact_times_s[-1]
    np.testing.assert_allclose(predicted[0],fit["terminal_s"],atol=1e-7)
    local = np.empty((3,7))
    for j in range(7):
        change=np.zeros(7)
        change[j]=1e-5*max(1.,abs(launch[j]))
        local[:,j]=(endpoint(launch+change)-endpoint(launch-change))/(2*change[j])
    upstream=np.zeros((7,p.d))
    upstream[:3]=contact_jac[-1]
    upstream[3:6,p.tv-3:p.tv]=np.eye(3)
    if mode=="shared":
        upstream[-1,-1]=1.
    grad=local@upstream
    grad[0]+=p.tau_jac[-1]
    sd=np.linalg.norm(grad@(vt.T/s),axis=1)
    true = np.r_[ref.times[-1],ref.hits[-1,:2]]
    return dict(status="conditional_delta_method",predicted_s_x_y=predicted.tolist(),true_s_x_y=true.tolist(),
                sd_s_x_y=sd.tolist(),inside_90=(abs(predicted-true)<=1.64485362695*sd).tolist())


def validate():
    with (OUT/"fits.json").open(encoding="utf-8") as f:
        fits = json.load(f)
    with (OUT/"frames.csv").open(encoding="utf-8",newline="") as f:
        frames = defaultdict(list)
        for r in csv.DictReader(f):
            frames[int(r["seed"]),r["scenario"],r["method"]].append(r)
    keyed = {(r["seed"],r["scenario"],r["method"]):r for r in fits}
    planned = {(s,c,m) for s in CONFIG["seeds"] for c in CONFIG["scenarios"] for m in METHODS}
    assert set(keyed)==set(frames)==planned and len(fits)==len(planned)
    max_delta = 0.
    n_total = 0
    stats = {c:{m:np.zeros(5) for m in METHODS} for c in CONFIG["scenarios"]}
    # Paired input diagnostic: quantify degradation on physically unaffected
    # shots, using the exact same frame support in clean and damaged fits.
    propagation = {m:np.zeros(4) for m in METHODS}
    robust_pair = ("fixed_terminal","gaussian_terminal")
    shared_propagation = {m:np.zeros(4) for m in robust_pair}
    ground = []
    for seed in CONFIG["seeds"]:
        clean,_ = generate(seed,"clean")
        damage,_ = generate(seed,"middle_damage")
        np.testing.assert_array_equal(clean.uv[clean.hold],damage.uv[clean.hold])
        for scenario in CONFIG["scenarios"]:
            obs, ref = generate(seed,scenario)
            physical = ref.segment<3
            good_all = np.ones(len(obs.t),dtype=bool)
            saved = {}
            for method in METHODS:
                key = seed,scenario,method
                rows = frames[key]
                np.testing.assert_array_equal(np.array([int(r["frame"]) for r in rows]),np.rint(obs.t*25))
                np.testing.assert_array_equal(np.array([int(r["holdout"]) for r in rows]),obs.hold)
                used = np.array([bool(int(r["in_fit"])) for r in rows])
                assert not (used & obs.hold).any() and np.isfinite(obs.uv[used]).all()
                fit = keyed[key]
                if obs.terminal=="ground" and method in ("fixed_terminal","shared_terminal"):
                    ground.append(dict(seed=seed,scenario=scenario,method=method,**landing_uncertainty(obs,ref,fit)))
                xyz = coordinates(rows)
                finite = np.isfinite(xyz).all(axis=1)
                assert np.all(finite | np.isnan(xyz).all(axis=1))
                saved[method] = xyz
                good_all &= finite
                assert fit["post_available"]==np.sum(finite & ~physical)
                assert fit["premature_stops"]==np.sum(~finite & physical)
                assert fit["fit_points"]==used.sum()
                starts = np.array(fit["estimated_times_s"],dtype=float)
                launches = np.array(fit["launches"],dtype=float)
                gaps = []
                for j in range(3):
                    if not np.isfinite(launches[j]).all():
                        continue
                    owned = np.searchsorted(starts[1:],obs.t,side="right")==j
                    mask = owned & finite
                    duration = max(obs.t[-1]-starts[j],.001)
                    sol = propagate(launches[j],fit["k"][j],duration)
                    if j<2 and np.isfinite(launches[j+1]).all():
                        gaps.append(float(np.linalg.norm(sol(starts[j+1]-starts[j])[:3]-launches[j+1,:3])))
                    if mask.any():
                        predicted = sol(obs.t[mask]-starts[j])[:3].T
                        dist = np.linalg.norm(predicted-xyz[mask],axis=1)
                        max_delta = max(max_delta,float(dist.max()))
                        if dist.max()>.003:
                            raise ValueError(f"DOP853 differs by {dist.max():.5f} m for {key} stroke {j}")
                np.testing.assert_allclose(fit["gaps_m"],gaps,atol=2e-6,rtol=1e-6)
                for name,labels,camera,mask in (("a_full",obs.uv,obs.camera,obs.hold),
                                                ("a_flight",obs.uv,obs.camera,obs.hold & physical),
                                                ("a_last_flight",obs.uv,obs.camera,obs.hold & (ref.segment==2)),
                                                ("b_flight",ref.b_uv,ref.camera_b,physical),
                                                ("xyz_flight",ref.xyz,None,physical),
                                                ("xyz_neighbours",ref.xyz,None,physical & (ref.segment!=1))):
                    record=fit["scores"][name]
                    valid=mask & finite
                    assert record["n"]==valid.sum() and record["target"]==mask.sum()
                    predicted=xyz[valid]
                    if camera is not None and valid.any():
                        predicted=native_projection(camera,predicted)
                    sse=np.sum((predicted-labels[valid])**2) if valid.any() else 0.
                    np.testing.assert_allclose(record["sse"],sse,atol=2e-6,rtol=1e-8)
                    assert (record["rmse_full"] is not None) == (valid.any() and valid.sum()==mask.sum())
                n_total += len(rows)
            for method,xyz in saved.items():
                mask = physical & good_all
                a_mask = mask & obs.hold
                values=stats[scenario][method]
                values[0]+=mask.sum()
                values[1]+=np.sum((xyz[mask]-ref.xyz[mask])**2)
                if mask.any():
                    values[2]+=np.sum((native_projection(ref.camera_b,xyz[mask])-ref.b_uv[mask])**2)
                values[3]+=a_mask.sum()
                if a_mask.any():
                    values[4]+=np.sum((native_projection(obs.camera,xyz[a_mask])-obs.uv[a_mask])**2)
                if scenario=="middle_damage":
                    before=coordinates(frames[seed,"clean",method])
                    np.testing.assert_array_equal(clean.uv[ref.segment!=1],damage.uv[ref.segment!=1])
                    neighbors=physical & (ref.segment!=1) & np.isfinite(before).all(axis=1) & np.isfinite(xyz).all(axis=1)
                    values=propagation[method]
                    values += [neighbors.sum(),np.sum((before[neighbors]-ref.xyz[neighbors])**2),
                               np.sum((xyz[neighbors]-ref.xyz[neighbors])**2),
                               np.sum((xyz[neighbors]-before[neighbors])**2)]
            if scenario=="middle_damage":
                old = {m:coordinates(frames[seed,"clean",m]) for m in robust_pair}
                shared = physical & (ref.segment!=1)
                for m in robust_pair:
                    shared &= np.isfinite(old[m]).all(axis=1) & np.isfinite(saved[m]).all(axis=1)
                for m in robust_pair:
                    prev,changed = old[m][shared],saved[m][shared]
                    shared_propagation[m] += [shared.sum(),np.sum((prev-ref.xyz[shared])**2),
                            np.sum((changed-ref.xyz[shared])**2),np.sum((changed-prev)**2)]
    # Training mask isolation at the normal MAP entry point, independently of exported flags.
    obs,_=generate(CONFIG["seeds"][0],"middle_damage")
    pixels=obs.uv.copy()
    pixels[obs.hold]=[7.,711.]
    altered=fitted(replace(obs,uv=pixels),"fixed_terminal")
    published=keyed[CONFIG["seeds"][0],"middle_damage","fixed_terminal"]
    np.testing.assert_allclose(altered.launches,published["launches"],atol=2e-4,rtol=1e-4)
    result=dict(passed=True,rallies=len(CONFIG["scenarios"])*len(CONFIG["seeds"]),attempts=len(fits),
                replayed_frames=n_total,max_independent_dop853_discrepancy_m=max_delta,
                altered_holdouts=len(pixels[obs.hold]),common_preimpact={},cross_stroke_propagation={})
    write_json(OUT/"landing-intervals.json",dict(
        interpretation="Marginal 90% delta-method intervals conditional on the camera, ground label and observation model. Axis order is absolute ground time (s), x (m), y (m). Four paired seeds per condition.",
        runs=ground))
    for scenario,groups in stats.items():
        result["common_preimpact"][scenario]={}
        for method,(n,world,b,ah,a) in groups.items():
            result["common_preimpact"][scenario][method]=dict(frames=int(n),a_held=int(ah),
                xyz_rmse_m=np.sqrt(world/n) if n else None,b_rmse_px=np.sqrt(b/n) if n else None,
                a_holdout_rmse_px=np.sqrt(a/ah) if ah else None)
    for name,counts in (("cross_stroke_propagation",propagation),("robust_vs_gaussian_common_neighbours",shared_propagation)):
        result[name]={}
        for method,(n,clean,damaged,change) in counts.items():
            result[name][method]=dict(neighbour_frames=int(n),
                    clean_neighbour_rmse_m=np.sqrt(clean/n) if n else None,
                    damaged_neighbour_rmse_m=np.sqrt(damaged/n) if n else None,
                    estimated_neighbour_displacement_rmse_m=np.sqrt(change/n) if n else None)
    write_json(OUT/"validation.json",result)
    plot_comparison(result)
    return result


def plot_comparison(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenarios = CONFIG["scenarios"]
    fig,ax = plt.subplots(figsize=(9.6,4.3),layout="constrained")
    chosen = ("single_65","joint_fixed_time","joint_time","fixed_terminal","shared_terminal","per_stroke_terminal")
    labels = ("Independent","Joint fixed times","Joint free times","Terminal / fixed k","Terminal / shared k","Terminal / per-shot k")
    colors = ("#888888","#ab6e43","#765891","#245970","#198674","#77a98a")
    x = np.arange(len(scenarios))
    for i,(method,label,color) in enumerate(zip(chosen,labels,colors)):
        heights = [result["common_preimpact"][c][method]["xyz_rmse_m"] for c in scenarios]
        ax.bar(x+(i-2.5)*.13,heights,.125,color=color,label=label)
    names = ("Clean pixels","Middle stroke damaged","Drag mismatch","Net collision")
    ax.set_xticks(x,[f"{label}\n{result['common_preimpact'][c][chosen[0]]['frames']} paired frames"
                      for c,label in zip(scenarios,names)])
    ax.set_ylabel("3D position RMSE (m)")
    ax.set_title("Held-out synthetic truth, common predicted flight frames across eight models")
    ax.grid(axis="y",alpha=.2)
    ax.legend(ncol=3,fontsize=8,loc="upper right")
    fig.savefig(OUT/"comparison.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    r=validate()
    print(f"Checked {r['attempts']} MAP attempts and {r['replayed_frames']} scheduled predictions.")
