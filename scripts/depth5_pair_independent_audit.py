"""Rebuild archived pairs with independent ODEs, exposure timestamps and geometry checks."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from matplotlib.figure import Figure

from badminton.camera import Camera
from badminton.depth2_cases import create_case
from badminton.reconstruct import write_json


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT/"results/depth5/hard-passage"
DEST = ROOT/"results/depth5/independent-pair"


def read(name):
    return json.loads((INPUT/name).read_text())


def trajectory(model, times, feet, camera, windows, step, propagate, enforce=True):
    launches, clocks, drag = (np.asarray(model[key]) for key in ("launches","clock","k"))
    assert launches.shape==(3,6) and np.all(drag==.217)
    assert np.all(np.diff(clocks)>0) and np.all((windows[:,0]<=clocks)&(clocks<=windows[:,1]))
    ends = np.r_[clocks[1:],times[-1]]
    xyz = np.full((len(times),3),np.nan)
    owner = np.full(len(times),-1)
    pos = launches[0,:3]
    arcs = []
    for j,(archived,start,stop,k) in enumerate(zip(launches,clocks,ends,drag)):
        seam = float(np.linalg.norm(pos-archived[:3]))
        if not propagate:
            pos = archived[:3]
        initial = np.r_[pos,archived[3:]]
        def rhs(t, state):
            v=state[3:]
            return np.r_[v,-k*np.linalg.norm(v)*v + np.array([0.,0.,-9.81])]
        def net(t,state):
            return state[0]
        def apex(t,state):
            return state[5]
        segment = solve_ivp(rhs,(start,stop),initial,method="DOP853",max_step=step,rtol=3e-13,
                            atol=2e-14,dense_output=True,events=[net,apex])
        assert segment.success
        index = (times>=start)&((times<stop) if j<2 else (times<=stop))
        assert not (owner[index]>=0).any()
        owner[index]=j
        xyz[index]=segment.sol(times[index])[:3].T
        end = segment.y[:3,-1]
        floor = float(min(initial[2],end[2],*(s[2] for s in segment.y_events[1])))
        # Quadratic drag gives v_x a constant sign throughout each open arc.
        assert np.all(np.sign(segment.y[3])==np.sign(initial[3]))
        passages=[]
        for t,a in zip(segment.t_events[0],segment.y_events[0]):
            width_margin = float(3.05-abs(a[1]))
            top = 1.524+.026*(a[1]/3.05)**2
            passages.append(dict(time_s=t,xy_m=a[:2].tolist(),height_m=a[2],
                                 width_margin_m=width_margin,clearance_m=float(a[2]-top)))
        if j<2 and enforce:
            assert np.sign(initial[0])==np.sign(feet[j,0]-feet[j+1,0])
            assert np.sign(end[0])==-np.sign(initial[0])
            assert len(passages)==1 and passages[0]["width_margin_m"]>0
            assert passages[0]["clearance_m"]>.0029
        shoulder0=np.r_[feet[j],1.4]
        axis=np.r_[(camera.center[:2]-feet[j])/camera.center[2],1.]
        # Derivative of half squared distance to the allowed shoulder segment.
        def derivative(h):
            return float((shoulder0+h*axis-pos)@axis)
        heights=[0.,.35]
        if derivative(0.)*derivative(.35)<0:
            heights.append(brentq(derivative,0.,.35,xtol=1e-15))
        distance,h=min((float(np.linalg.norm(shoulder0+x*axis-pos)),x) for x in heights)
        if enforce:
            assert floor>0 and distance<1.500001
        arcs.append(dict(stroke=j, inclusive_start_s=start, end_s=stop,
                         checked_start_x_m=pos[0], checked_end_x_m=end[0], minimum_height_m=floor,
                         seam_vs_archived_launch_m=seam, chosen_foot_elevation_m=h,
                         shoulder_reach_slack_m=1.5-distance,passages=passages))
        pos=end
    assert np.isfinite(xyz).all() and np.all(owner>=0)
    return xyz,owner,arcs


def shared_neighbourhood(original, first, second, budget):
    """Per-frame triple enclosing circles, and nearest raw pixel in the two closed disks."""
    balanced,nearest=[],[]
    for raw,a,b in zip(original,first,second):
        triple=np.array([raw,a,b])
        # A minimum enclosing circle in 2D is supported by a diameter pair or a triple.
        centers=[(triple[i]+triple[j])/2 for i,j in combinations(range(3),2)]
        d=triple[1:]-triple[0]
        if abs(np.linalg.det(d))>1e-12:
            centers.append(raw+np.linalg.solve(2*d,np.sum(d**2,axis=1)))
        balanced.append(min(centers,key=lambda y:np.linalg.norm(triple-y,axis=1).max()))
        if max(np.linalg.norm(raw-a),np.linalg.norm(raw-b))<=budget:
            nearest.append(raw.copy())
            continue
        # The Euclidean projection onto the lens is on one circle (with the other
        # constraint inactive), or at an intersection of the two circles.
        v=b-a
        length=np.linalg.norm(v)
        candidates=[]
        if length>1e-12:
            perp=np.array([-v[1],v[0]])/length
            span=np.sqrt(max(0.,budget**2-(length/2)**2))
            candidates.extend([(a+b)/2+span*perp,(a+b)/2-span*perp])
        for centre in (a,b):
            delta=raw-centre
            if np.linalg.norm(delta)>0:
                candidates.append(centre+budget*delta/np.linalg.norm(delta))
        feasible=[y for y in candidates if max(np.linalg.norm(y-a),np.linalg.norm(y-b))<=budget+1e-10]
        nearest.append(min(feasible,key=lambda y:np.linalg.norm(y-raw)))
    result={}
    for label,stream in (("three_equal_budgets",balanced),("minimum_shift_with_fixed_truth_radius",nearest)):
        new=np.asarray(stream)
        distances=np.column_stack([np.linalg.norm(new-x,axis=1) for x in (original,first,second)])
        result[label]=dict(shared_observation_px=new.tolist(),distances_to_original_left_right_px=distances.tolist(),
                           maxima_px=distances.max(axis=0).tolist(),changed_original_points=int(sum(distances[:,0]>1e-10)),
                           original_change_vector_rms_px=float(np.sqrt(np.mean(distances[:,0]**2))))
    return result


def verify_grid_rank(grid,base,times,train,feet,camera,windows):
    states={s["label"]:np.asarray(s["states"]) for s in base["states"]}
    nominal=states["nominal"]
    stored_best=np.array([grid["best"][str(b)]["separation_rms_m"] for b in (1,2,3)])
    best=[None]*3
    counts=np.zeros(3,dtype=int)
    paths=[]; total=0
    for name,endpoint in states.items():
        if name=="nominal":
            continue
        for w in np.asarray(grid["fractions"]):
            if w==0 and paths:
                continue
            total+=1
            order=np.broadcast_to(windows[:,0],(3,))
            model=dict(launches=nominal*(1-w)+endpoint*w,clock=order,k=[.217]*3)
            world,_,arcs=trajectory(model,times,feet,camera,windows,.021,True,enforce=False)
            if min(a["minimum_height_m"] for a in arcs)<=0 or min(a["shoulder_reach_slack_m"] for a in arcs)<=1e-6:
                continue
            if any(len(a["passages"])!=1 or a["passages"][0]["width_margin_m"]<0 or
                   a["passages"][0]["clearance_m"]<=.003 or
                   np.sign(a["checked_start_x_m"])!=np.sign(feet[j,0]-feet[j+1,0]) or
                   np.sign(a["checked_end_x_m"])==np.sign(a["checked_start_x_m"]) for j,a in enumerate(arcs[:2])):
                continue
            paths.append((name+f"@{w:.3f}" if w else "nominal",world,camera.project(world[train])))
    for (an,ap,au),(bn,bp,bu) in combinations(paths,2):
        r=.5*np.linalg.norm(au-bu,axis=1).max()
        separation=np.sqrt(np.mean(np.sum((ap-bp)**2,axis=1)))
        for i,budget in enumerate((1,2,3)):
            if r<=budget:
                counts[i]+=1
                if best[i] is None or separation>best[i][0]:
                    best[i]=(float(separation),an,bn)
    assert total==grid["candidate_count"] and len(paths)==grid["accepted_count"]
    assert len(paths)*(len(paths)-1)//2==grid["pair_count"]
    for i,val in enumerate(best):
        winner=grid["best"][str(i+1)]
        assert list(val[1:])==[winner["left"],winner["right"]] and abs(val[0]-stored_best[i])<1e-6
    return dict(candidate_count=total,accepted_count=len(paths),pair_count=len(paths)*(len(paths)-1)//2,
                eligible_pairs_by_budget=counts.tolist(),winners=best)


def verify_stream(scenario, raw, strict, grid=None):
    times=np.asarray(raw["score_times_s"])
    train=np.asarray(raw["input_train_times_s"])
    feet=np.asarray(raw["same_foot_proxies_m"])
    windows=np.asarray(raw["same_clock_windows_s"])
    camera=Camera.from_dict(json.loads((ROOT/"results/stage3/camera.json").read_text()))
    trial=create_case(87001,scenario)
    # Compare inputs to the frozen generator. Its truth states do not enter any metric.
    np.testing.assert_array_equal(trial.score_time,times)
    np.testing.assert_array_equal(trial.observations.times_s[trial.fit_mask],train)
    np.testing.assert_array_equal(trial.observations.feet_xy_m,feet)
    np.testing.assert_array_equal(np.array([[w.earliest_s,w.latest_s] for w in trial.observations.contacts]),windows)
    np.testing.assert_array_equal(trial.camera.P,camera.P)
    assert trial.camera.k1==camera.k1 and len(train)==49 and len(times)==64
    indices = np.searchsorted(times,train)
    assert np.all(np.diff(indices)>0) and np.all(times[indices]==train)
    grid_rank=None
    if grid is not None:
        grid_rank=verify_grid_rank(grid,raw,times,indices,feet,camera,windows)
        raw=grid
    states={s["label"]:dict(launches=s["states"],k=s["k"],clock=s["clock"]) for s in raw["states"] if "states" in s}
    unrestricted={n:trajectory(v,times,feet,camera,windows,.012,False) for n,v in states.items()}
    family=[]
    for a,b in combinations(states,2):
        first,second=unrestricted[a][0],unrestricted[b][0]
        distance=np.linalg.norm(first-second,axis=1)
        radius=.5*np.linalg.norm(camera.project(first[indices])-camera.project(second[indices]),axis=1).max()
        family.append(dict(a=a,b=b,radius_px=radius,rms_m=np.sqrt(np.mean(distance**2))))
    rows={}
    for budget in ("1","2","3"):
        entry=raw["best"][budget]
        if entry is None:
            assert not any(v["radius_px"]<=int(budget) for v in family)
            continue
        top=max((v for v in family if v["radius_px"]<=int(budget)),key=lambda v:v["rms_m"])
        assert [top["a"],top["b"]]==[entry["left"],entry["right"]]
        for kind in ("raw","continuous_interior"):
            proof=entry if kind=="raw" else strict[budget]
            observed = np.array(proof["common_midpoint_uv_px"])
            assert observed.shape==(49,2)
            record={n:states[n] for n in (entry["left"],entry["right"])} if kind=="raw" else proof["clocks_and_launches"]
            paths=[]; owners=[]; members={}
            for name,model in record.items():
                continuous=kind!="raw"
                path,owner,arcs=trajectory(model,times,feet,camera,windows,.012,continuous)
                fine,_,_=trajectory(model,times,feet,camera,windows,.006,continuous)
                discrepancy=float(np.linalg.norm(path-fine,axis=1).max())
                assert discrepancy<1e-8
                error=np.linalg.norm(camera.project(path[indices])-observed,axis=1)
                assert error.max()<int(budget) and max(s["seam_vs_archived_launch_m"] for s in arcs)<1e-6
                if continuous:
                    assert min(s["shoulder_reach_slack_m"] for s in arcs)>0
                paths.append(path); owners.append(owner)
                members[name]=dict(arcs=arcs, max_radius_px=error.max(), max_radius_time_s=train[error.argmax()],
                    number_of_scored_times=len(path),number_of_pixel_residuals=len(error),each_radius_px=error.tolist(),
                    max_xyz_step_halving_difference_m=discrepancy)
            diff=paths[0]-paths[1]
            distance=np.linalg.norm(diff,axis=1)
            rms=float(np.sqrt(np.mean(distance**2)))
            assert abs(rms-proof["separation_rms_m"])<1e-6
            direction=(paths[0]+paths[1])*.5-camera.center
            direction/=np.linalg.norm(direction,axis=1)[:,None]
            radial=(diff*direction).sum(axis=1)
            midpoint=(camera.project(paths[0][indices])+camera.project(paths[1][indices]))/2.
            near=np.linalg.norm(observed-trial.observations.uv[trial.fit_mask],axis=1)
            rows[f"{kind}_{budget}px"]=dict(separation_rms_m=rms,accuracy_minimax_lower_bound_m=rms*.5,
                maximum_point_distance_m=distance.max(),maximum_point_time_s=times[distance.argmax()],
                observed_vs_projected_midpoint_max_euclidean_px=np.linalg.norm(observed-midpoint,axis=1).max(),
                shared_vs_original_noisy_max_euclidean_px=near.max(),
                shared_vs_original_noisy_count_over_3px=int((near>3).sum()),
                radial_rms_relative_to_pair_midpoint_rays_m=np.sqrt(np.mean(radial**2)),
                different_owner_indices=np.flatnonzero(owners[0]!=owners[1]).tolist(),
                same_absolute_score_time_s=times.tolist(), xyz_distances_at_common_times_m=distance.tolist(),
                clock_differences_s=np.subtract(*[m["clock"] for m in record.values()]).tolist(), members=members)
            valid=np.zeros(len(times),dtype=bool)
            valid[indices]=True
            subsets=dict(train=valid,outside_train=~valid,first_two_confirmed_arcs=(owners[0]<2)&(owners[1]<2))
            subsets.update({f"common_arc_{j+1}":(owners[0]==j)&(owners[1]==j) for j in range(3)})
            rows[f"{kind}_{budget}px"]["separation_by_subset"]={
                n:dict(count=int(mask.sum()),rms_m=float(np.sqrt(np.mean(distance[mask]**2))))
                for n,mask in subsets.items() if mask.any()}
            if kind=="continuous_interior":
                uv_a,uv_b=[camera.project(path[indices]) for path in paths]
                local=shared_neighbourhood(
                    trial.observations.uv[trial.fit_mask],uv_a,uv_b,int(budget))
                local["interior_witness_fixed_truth_radius_minus_1e_5_px"]=shared_neighbourhood(
                    trial.observations.uv[trial.fit_mask],uv_a,uv_b,int(budget)-1e-5)["minimum_shift_with_fixed_truth_radius"]
                rows[f"{kind}_{budget}px"]["local_input_control"]=local
    return dict(train_indices_zero_based=indices.tolist(),train_times_s=train.tolist(),shared_feet_xy_m=feet.tolist(),
                shared_time_windows_s=windows.tolist(),scored_times=len(times),
                candidate_count=grid_rank["candidate_count"] if grid_rank else len(states),
                accepted_candidate_count=grid_rank["accepted_count"] if grid_rank else len(states),
                pair_count=grid_rank["pair_count"] if grid_rank else len(family),
                full_grid_rank=grid_rank,cells=rows)


def main():
    streams = {}
    files = []
    for scenario,suffix in (("manual_clean",""),("exact_clean","-exact")):
        raw="feasible-pair"+suffix+".json"
        strict="strict-pair-certificate"+suffix+".json"
        streams[scenario]=verify_stream(scenario,read(raw),read(strict))
        files.extend([INPUT/raw,INPUT/strict])
    grid="feasible-pair-exact-grid.json"
    grid_strict="strict-pair-certificate-exact-grid.json"
    streams["exact_clean_grid"]=verify_stream("exact_clean",read("feasible-pair-exact.json"),
                                              read(grid_strict),grid=read(grid))
    files.extend([INPUT/grid,INPUT/grid_strict])
    files.append(ROOT/"results/stage3/camera.json")
    result=dict(source_digests_lf_sha256={p.relative_to(ROOT).as_posix():sha256(
        p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in files},
        norm="sqrt(sum_t ||rA(t)-rB(t)||_2^2 / 64) at identical absolute exposure times",
        physical_scope="Only the same 49 ball centers, camera, mask, fixed drag, foot proxies, hit windows, two ordinary passages and assumed existence-of-reach constraints",
        continuous="Start from first launch position, reset only velocity at subsequent absolute hits; maximum seam compares this propagated path to archived coordinates",
        accuracy_scope="For this single shared stream the triangle inequality forces one of two compatible truths to incur at least half the separation for any common point estimate. It does not force a change in the output of an estimator or specify error probabilities.",
        streams=streams)
    DEST.mkdir(parents=True,exist_ok=True)
    write_json(DEST/"audit.json",result)
    manual=streams["manual_clean"]
    row=manual["cells"]["continuous_interior_3px"]
    local=row["local_input_control"]["interior_witness_fixed_truth_radius_minus_1e_5_px"]
    errors=np.asarray(local["distances_to_original_left_right_px"])
    figure=Figure(figsize=(9.5,3.4),layout="constrained")
    pixels,separation=figure.subplots(1,2)
    for i,label in enumerate(("Change to original pixel","Distance to court path A","Distance to court path B")):
        pixels.plot(manual["train_times_s"],errors[:,i],".-" if i==0 else ".",label=label,
                    linewidth=1.0,markersize=5 if i==0 else 4)
    pixels.axhline(3,color="gray",linestyle="--",linewidth=1)
    pixels.set(xlabel="Exposure time (s)",ylabel="Euclidean distance (px)",title="49 shared image measurements")
    pixels.legend(fontsize=8)
    separation.plot(row["same_absolute_score_time_s"],row["xyz_distances_at_common_times_m"],color="#285a84")
    for j in (0,1):
        ends=sorted(m["arcs"][j]["end_s"] for m in row["members"].values())
        separation.axvspan(*ends,color="gray",alpha=.32)
    separation.set(xlabel="Exposure time (s)",ylabel="3D distance (m)",title="Separation at 64 shared exposure times")
    figure.savefig(DEST/"near-original.png",dpi=155)


if __name__=="__main__":
    main()
