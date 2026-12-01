"""Complete-rally likelihood profile for the unobserved final receiver's depth."""
import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import brentq,least_squares
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import create_case,reference_motion
from badminton.court import DOUBLES_HALF_WIDTH,net_height
from badminton.flight import DEFAULT_DRAG
from badminton.inverse import LOWER,UPPER
from badminton.posterior import flight_states
from badminton.rally import _RallyProblem, fit_rally
from badminton.reconstruct import write_json,write_rows
from scripts.depth2_rally_dev import OUT


def geometry_checks(case,arm):
    times=np.asarray(arm["times_s"])
    clearance=[]
    for th,dt,k in zip(arm["launches"],np.diff(times),arm["drag_per_m"]):
        initial,end=th[0],flight_states(th,[dt],k)[0,0]
        if initial*end>=0:
            clearance.append(None)
            continue
        crossing=brentq(lambda u:flight_states(th,[u],k)[0,0],0,dt)
        _,y,z=flight_states(th,[crossing],k)[0,:3]
        clearance.append(float(z-net_height(y)) if abs(y)<=DOUBLES_HALF_WIDTH else None)
    body=[]
    for pos,xy in zip(np.array(arm["launches"])[:,:3],case.observations.feet_xy_m):
        lifts=np.linspace(0,.35,71)
        feet=xy+(case.camera.center[:2]-xy)*lifts[:,None]/case.camera.center[2]
        horizontal=np.maximum(0,np.linalg.norm(feet-pos[:2],axis=1)-.25)
        distance=np.hypot(horizontal,pos[2]-(.82*1.78+lifts))
        b=int(np.argmin(distance))
        body.append(dict(sole_height_m=float(lifts[b]),minimum_shoulder_to_contact_m=float(distance[b]),
                         within_arm_plus_racket_1_48m=bool(distance[b]<=1.48)))
    return clearance,body


def profile(case):
    obs=case.observations
    base=fit_rally(case.camera,obs,case.fit_mask,use_terminal=False)
    problem=_RallyProblem(case.camera,obs,case.fit_mask,True,"fixed",DEFAULT_DRAG,False,True,base)
    t_end=case.score_time[-1]
    def endpoint(x,jac):
        r,J,pos,jp=problem.evaluate(x,jac)
        tau,vel,drag=problem.unpack(x)
        dt=t_end-tau[-1]
        initial=np.r_[pos[-1],vel[-1]]
        final=flight_states(initial,[dt],drag[-1])[0]
        ray=final[:3]-case.camera.center
        rho=np.linalg.norm(ray)
        if jac:
            grad=jp[-1]-final[3:,None]*problem.tau_jac[-1]
            for a in range(3):
                step=2e-5*max(1.,abs(initial[3+a]))
                shifted=initial.copy()
                shifted[3+a]+=step
                at=flight_states(shifted,[dt],drag[-1])[0]
                grad[:,problem.tv-3+a]+=(at[:3]-final[:3])/step
            return J,(ray/rho)@grad
        return r,rho
    anchor=endpoint(problem.x0,False)[1]
    trials=[]
    curves=[]
    fitted_states=[]
    for sign in (-1.,1.):
        last=problem.x0
        for delta in np.arange(0.,2.501,.10):
            if sign==1. and delta==0:
                continue
            target=anchor+sign*delta
            def residual(x):
                raw,depth=endpoint(x,False)
                return np.r_[raw,(depth-target)/.0005]
            def jacobian(x):
                raw,slope=endpoint(x,True)
                return np.vstack((raw,slope/.0005))
            fit=least_squares(residual,last,jac=jacobian,bounds=(problem.low,problem.high),
                              x_scale=problem.scale,max_nfev=90)
            if fit.success:
                last=fit.x
            tau,velocity,drag=problem.unpack(fit.x)
            _,_,positions,_=problem.evaluate(fit.x,False)
            states=np.c_[positions,velocity]
            own=np.searchsorted(tau[1:],case.score_time,side="right")
            pred=np.empty_like(case.true_states[:,:3])
            for j in range(len(tau)):
                take=own==j
                pred[take]=flight_states(states[j],case.score_time[take]-tau[j],drag[j])[:,:3]
            err=pred-case.true_states[:,:3]
            raw,rho=endpoint(fit.x,False)
            valid=bool(fit.success and abs(rho-target)<.001 and np.min(pred[:,2])>=0 and
                       np.all(positions>=LOWER[:3]-.005) and np.all(positions<=UPPER[:3]+.005))
            trials.append(dict(target_m=target,depth_m=rho,cost=float(raw@raw/2),
                               delta_twice_cost=0.,accepted=int(valid),
                               all_xyz_m=np.sqrt(np.mean(np.sum(err**2,axis=1))),
                               last_xyz_m=np.sqrt(np.mean(np.sum(err[case.owner==2]**2,axis=1))),
                               training_pixel_rms=np.sqrt(np.mean(np.sum((case.camera.project(pred[case.fit_mask])-
                                                                       case.observations.uv[case.fit_mask])**2,axis=1)))))
            curves.append(pred)
            fitted_states.append(dict(times_s=tau.tolist(),launches=states.tolist(),drag_per_m=drag.tolist()))
    best=min(row["cost"] for row in trials if row["accepted"])
    for row in trials:
        row["delta_twice_cost"]=2*(row["cost"]-best)
    compatible=sorted([i for i,r in enumerate(trials) if r["accepted"] and r["delta_twice_cost"]<=3.84],
                      key=lambda i:trials[i]["depth_m"])
    admitted=[]
    for i,r in enumerate(trials):
        clearance,body=geometry_checks(case,fitted_states[i])
        ok=all(v is not None and v>0 for v in clearance) and all(b["within_arm_plus_racket_1_48m"] for b in body)
        r["verified_returns_and_reach"]=int(ok)
        if ok and i in compatible:
            admitted.append(i)
    admitted.sort(key=lambda i:trials[i]["depth_m"])
    if len(admitted)<2:
        raise RuntimeError("A pair of distinct ordinary reachable returns is required")
    left,right=admitted[0],admitted[-1]
    separation=curves[left]-curves[right]
    show=[curves[left],curves[right]]
    summary=dict(seed=case.seed,scenario=case.scenario,grid_step_m=.1,
                 spans=[trials[left]["depth_m"],trials[right]["depth_m"]],
                 before_geometry_filter=[trials[compatible[0]]["depth_m"],trials[compatible[-1]]["depth_m"]],
                 max_path_distance_m=float(np.max(np.linalg.norm(separation,axis=1))),
                 final_distance_m=float(np.linalg.norm(separation[-1])),
                 true_final_range_m=float(np.linalg.norm(case.true_states[-1,:3]-case.true_camera.center)),
                 pixel_rms_at_extremes=[trials[i]["training_pixel_rms"] for i in (left,right)],
                 censored_at_grid_edge=bool(len(compatible) and (
                     abs(trials[left]["target_m"]-(anchor-2.5))<.01 or abs(trials[right]["target_m"]-(anchor+2.5))<.01)))
    figure=Figure(figsize=(9,3.6),layout="constrained")
    ax,side=figure.subplots(1,2)
    valid=sorted((r for r in trials if r["accepted"]),key=lambda r:r["depth_m"])
    ax.plot([r["depth_m"] for r in valid],[r["delta_twice_cost"] for r in valid])
    ax.scatter([trials[i]["depth_m"] for i in admitted],[trials[i]["delta_twice_cost"] for i in admitted],
               s=10,label="ordinary, reachable")
    ax.axhline(3.84,color="gray",linestyle="--")
    ax.axvline(summary["true_final_range_m"],color="black",linestyle=":",label="truth")
    ax.set(xlabel="Range at last video frame (m)",ylabel="Twice profile cost increase")
    ax.legend()
    mask=case.owner==2
    for p,lab in zip(show,("lower range","upper range")):
        side.plot(p[mask,0],p[mask,2],label=lab)
    side.plot(case.true_states[mask,0],case.true_states[mask,2],"k:",label="truth")
    side.set(xlabel="Court length (m)",ylabel="Height (m)",title="Censored final flight")
    side.legend()
    OUT.mkdir(exist_ok=True,parents=True)
    write_rows(OUT/"last-range-profile.csv",trials)
    low_uv,high_uv=[case.camera.project(path[case.fit_mask]) for path in show]
    uv_distance=np.linalg.norm(low_uv-high_uv,axis=1)
    mid_uv=.5*(low_uv+high_uv)
    rows=[dict(time_s=float(t),low_u=float(a[0]),low_v=float(a[1]),high_u=float(b[0]),high_v=float(b[1]),
               common_midpoint_u=float(mid[0]),common_midpoint_v=float(mid[1]),
               error_to_either_px=float(np.linalg.norm(a-b)/2))
          for t,a,b,mid in zip(case.score_time[case.fit_mask],low_uv,high_uv,mid_uv)]
    clearance=[]
    foot=[]
    reach=[]
    dynamics=[]
    for i in (left,right):
        arm=fitted_states[i]
        values,body=geometry_checks(case,arm)
        clearance.append(values)
        positions=np.array(arm["launches"])[:,:3]
        foot.append(np.linalg.norm(positions[:,:2]-obs.feet_xy_m,axis=1).tolist())
        # One constructive body configuration per contact, using the same
        # 1.78 m athlete height in both worlds. The shared foot image remains exact.
        reach.append(body)
        times=np.array(arm["times_s"])
        owns=np.searchsorted(times[1:],case.score_time,side="right")
        ode_delta=[]
        gaps=[]
        for j,(th,k) in enumerate(zip(arm["launches"],arm["drag_per_m"])):
            end=times[j+1] if j+1<len(times) else case.score_time[-1]
            flow=reference_motion(np.array(th),end-times[j],k)
            take=owns==j
            direct=flow(case.score_time[take]-times[j])[:3].T
            ode_delta.extend(np.linalg.norm(curves[i][take]-direct,axis=1))
            if j+1<len(times):
                gaps.append(float(np.linalg.norm(flow(end-times[j])[:3]-positions[j+1])))
        assert all(w.earliest_s<=t<=w.latest_s for w,t in zip(obs.contacts,times))
        dynamics.append(dict(max_dop853_disagreement_m=float(max(ode_delta)),max_independent_seam_m=max(gaps)))
    separation_per_time=np.linalg.norm(separation,axis=1)
    summary.update(training_pixel_count=len(rows),max_pairwise_training_pixel_distance_px=float(uv_distance.max()),
                   training_pixel_rms_difference=float(np.sqrt(np.mean(uv_distance**2))),
                   midpoint_uniform_error_bound_px=float(uv_distance.max()/2),
                   minimax_all_path_rms_lower_bound_m=float(np.sqrt(np.mean(separation_per_time**2))/2),
                   minimax_last_shot_rms_lower_bound_m=float(np.sqrt(np.mean(separation_per_time[case.owner==2]**2))/2),
                   minimax_last_point_lower_bound_m=float(separation_per_time[-1]/2),
                   competitor_clearances_m=clearance,observed_foot_to_each_contact_m=foot,
                   reachable_body_configurations=reach,independent_dynamics=dynamics,
                   manual_windows_s=[[w.earliest_s,w.latest_s] for w in obs.contacts])
    write_rows(OUT/"last-range-common-pixels.csv",rows)
    write_json(OUT/"last-range-profile.json",summary)
    write_json(OUT/"last-range-competitors.json",dict(t=case.score_time.tolist(),low=fitted_states[left],
                                                      high=fitted_states[right],truth=case.true_states[:,:3].tolist()))
    figure.savefig(OUT/"last-range-profile.png",dpi=155)
    print(summary)


if __name__=="__main__":
    with threadpool_limits(1):
        profile(create_case(87018,"manual_clean"))
