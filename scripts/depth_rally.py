"""Controlled two-sided reconstruction and monocular player-reach experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json

import numpy as np
from scipy.optimize import least_squares, root
from threadpoolctl import threadpool_limits

from badminton.camera import Camera
from badminton.flight import GRAVITY
from badminton.inverse import LOWER, PRIOR_STD, UPPER
from badminton.observations import ContactWindow, StrokeObservations
from badminton.posterior import fit_map, flight_states
from badminton.rally import RallyObservations, fit_rally
from badminton.reconstruct import ROOT, write_json, write_rows
from scripts.stage7a_simulation import propagate


CFG = json.loads((ROOT / "configs/depth-study/rally.json").read_text())
OUT = ROOT / "results/depth-study/rally"
K = CFG["drag_per_m"]


@dataclass
class Pose:
    foot: np.ndarray
    shoulder: np.ndarray
    wrist_segment: object
    overhead: bool


def make_pose(camera, hit, rng):
    """Generate a feasible shoulder, wrist and contact; observe only monocular proxies."""
    height = rng.uniform(1.66, 1.91)
    jump = rng.uniform(.12, .32) if rng.random() < .35 and hit[2] > 2 else 0.
    shoulder_z = .82 * height + jump
    dz = hit[2] - shoulder_z
    span = max(abs(dz) + .02, rng.uniform(1.02, 1.30))
    azimuth = rng.uniform(-1.2, 1.2) + (np.pi if hit[0] > 0 else 0.)
    reach_xy = np.sqrt(span**2 - dz**2) * np.array([np.cos(azimuth), np.sin(azimuth)])
    shoulder = np.r_[hit[:2] - reach_xy, shoulder_z]
    foot = np.r_[shoulder[:2] + rng.normal(0, .16, 2), jump]
    wrist = hit + rng.uniform(.49, .63) / span * (shoulder - hit)
    foot_uv = camera.project(foot) + rng.normal(0, CFG["foot_pixel_sd"], 2)
    center, ray = camera.rays(foot_uv)
    base = center - center[2] / ray[2] * ray
    estimated_shoulder = np.r_[base[:2], .82 * (height + rng.normal(0, .06))]
    wrist_uv = camera.project(wrist) + rng.normal(0, CFG["wrist_pixel_sd"], 2)
    _, direction = camera.rays(wrist_uv)
    axial = np.dot(estimated_shoulder - center, direction)
    nearest = center + axial * direction
    transverse = np.linalg.norm(estimated_shoulder - nearest)
    half = np.sqrt(max(0., CFG["arm_reach_m"]**2 - transverse**2))
    # A ray geometrically incompatible with the shoulder or an occluded wrist
    # supplies no wrist evidence. The shoulder envelope remains available.
    visible = rng.random() >= CFG["wrist_missing_probability"] and transverse <= CFG["arm_reach_m"]
    segment = (nearest - half * direction, direction, 2 * half) if visible else None
    overhead = bool((hit[2] > 1.8) != (rng.random() < CFG["class_error_probability"]))
    return Pose(base[:2], estimated_shoulder, segment, overhead)


def create(seed, quality):
    geometry, sensor, player, clock = [np.random.default_rng(s)
                                       for s in np.random.SeedSequence(seed).spawn(4)]
    times = np.array(CFG["times_s"])
    contacts = np.array(CFG["waypoints_m"])
    contacts += geometry.uniform(-1, 1, contacts.shape) * CFG["waypoint_jitter_m"]
    frame = np.arange(1, round(times[-1] * CFG["fps"]) + 1)
    t = frame / CFG["fps"]
    owner = np.searchsorted(times[1:-1], t, side="right")
    truth = np.empty((len(t),6))
    states = []
    for j, (start, end, dt) in enumerate(zip(contacts, contacts[1:], np.diff(times))):
        def miss(v):
            return propagate(np.r_[start, v], K, dt)(dt)[:3] - end
        solution = root(miss, (end-start)/dt + [0, 0, GRAVITY*dt/2])
        if not solution.success or np.linalg.norm(solution.fun) > 1e-6:
            raise RuntimeError("Independent truth shooting failed")
        state = np.r_[start, solution.x]
        states.append(state)
        select = owner == j
        truth[select] = propagate(state, K, dt)(t[select] - times[j]).T
    camera = Camera.from_dict(json.loads((ROOT / CFG["camera_file"]).read_text()))
    sigma = np.full(len(t), CFG["pixel_sd"])
    if quality == "sharper_neighbours":
        sigma[owner != 1] = CFG["sharper_neighbours_pixel_sd"]
    uv = camera.project(truth[:, :3]) + sigma[:,None]*sensor.normal(size=(len(t), 2))
    covariance = sigma[:,None,None]**2 * np.eye(2)
    assert np.all((uv >= 0) & (uv < camera.image_size))
    hold = frame % 5 == 0
    # A fixed sensor dropout schedule, shared even when the event clock changes.
    train = ~hold & (np.min(abs(t[:, None]-times[None, 1:-1]), axis=1) > CFG["guard_s"])
    pose = [make_pose(camera, c, player) for c in contacts[:3]]
    oracle = contacts[:3] + player.normal(0, CFG["oracle_contact_sd_m"], (3,3))
    noisy = times[:3].copy()
    noisy[1:] += clock.uniform(-CFG["manual_radius_s"], CFG["manual_radius_s"], 2)
    return camera, t, uv, covariance, train, hold, pose, oracle, noisy, truth, np.array(states), owner


def local_model(camera, t, uv, covariance, train, windows, j, feet, *, both):
    stop = windows[j+1] if j < 2 else None
    observations = StrokeObservations(t, uv, windows[j], stop, source="simulated monocular track",
                                      covariance_px2=covariance)
    return observations.fit_model(camera, train, boundary=False, player=feet[j] if feet is not None else None,
                                  receiver=feet[j+1] if both and stop and feet is not None else None, fixed_k=K,
                                  sigma_px=CFG["pixel_sd"])


def reach_residual(point, pose, mode):
    shoulder_distance = np.linalg.norm(point - pose.shoulder)
    limit = CFG["arm_reach_m"] + CFG["racket_reach_m"]
    r = [max(0., shoulder_distance-limit)/CFG["reach_boundary_sd_m"]]
    if mode != "shoulder" and pose.wrist_segment is not None:
        start, direction, length = pose.wrist_segment
        u = np.clip(np.dot(point-start, direction), 0., length)
        distance = np.linalg.norm(point - (start+u*direction))
        r.append(max(0., distance-CFG["racket_reach_m"])/CFG["reach_boundary_sd_m"])
    if mode == "wrist_class":
        # A deliberately broad noisy binary action indicator, never a true height.
        r.append((point[2] - (2.4 if pose.overhead else 1.25))/.46)
    return r


def fit_player(model, initial, pose, oracle, mode):
    def residual(x):
        r = list(model.residual(x))
        end = model.end_position(x)
        r.append(min(0., end[2])/.005)
        for j, point in zip((1,2), (x[:3], end)):
            if mode == "oracle":
                r.extend((point-oracle[j])/CFG["oracle_contact_sd_m"])
            elif mode != "pixels":
                r.extend(reach_residual(point, pose[j], mode))
        return r
    result = least_squares(residual, initial, bounds=(LOWER, UPPER), x_scale=PRIOR_STD,
                           diff_step=1e-5, max_nfev=150)
    return result.x, bool(result.success and model.final_height(result.x) >= -.005)


def soft_joint(models, initial):
    """Multiple shooting, retaining one independent state per flight and one foot per event."""
    def residual(flat):
        states = flat.reshape(3,6)
        terms = []
        for j, (model, state) in enumerate(zip(models, states)):
            terms.append(model.residual(state))
            end = model.end_position(state)
            if j < 2:
                terms.append((end - states[j+1, :3])/CFG["seam_sd_m"])
            terms.append([min(0., end[2])/.005])
        return np.concatenate(terms)
    result = least_squares(residual, initial.ravel(), bounds=(np.tile(LOWER,3), np.tile(UPPER,3)),
                           x_scale=np.tile(PRIOR_STD,3), diff_step=1e-5, max_nfev=150)
    fitted = result.x.reshape(3,6)
    ok = [result.success and model.final_height(theta) >= -.005 for model, theta in zip(models, fitted)]
    return fitted, ok


def radial_sd(model, fit, end):
    """Local marginal contact SD projected along its viewing ray, conditional on the nominal clock."""
    p = model.end_position(fit.x) if end else fit.x[:3]
    unit = p-model.camera.center
    unit /= np.linalg.norm(unit)
    jac = np.c_[np.eye(3), np.zeros((3,3))]
    if end:
        for i in range(3,6):
            step = max(1., abs(fit.x[i]))*2e-5
            delta = np.eye(6)[i]*step
            jac[:,i] = (model.end_position(fit.x+delta)-model.end_position(fit.x-delta))/(2*step)
    b = unit @ jac
    return float(np.sqrt(max(0., b @ fit.cov @ b)))


def bridge(models, fits, times, fallback, *, force=False):
    """If both neighbours win the endpoint precision test, solve the boundary value problem."""
    left, right = radial_sd(models[0], fits[0], True), radial_sd(models[2], fits[2], False)
    mid_left, mid_right = radial_sd(models[1], fits[1], False), radial_sd(models[1], fits[1], True)
    sd = [left, mid_left, mid_right, right]
    if not force and not (np.all(np.isfinite(sd)) and left < CFG["anchor_sd_ratio"]*mid_left
            and right < CFG["anchor_sd_ratio"]*mid_right):
        return fallback[0], fallback[1], False, sd
    states = np.array([fit.x for fit in fits])
    start = models[0].end_position(states[0])
    target = states[2, :3]
    dt = times[2]-times[1]
    def error(v):
        return flight_states(np.r_[start,v], [dt], K)[0,:3]-target
    solution = least_squares(error, states[1, 3:], bounds=(LOWER[3:], UPPER[3:]),
                             xtol=1e-10, ftol=1e-12, gtol=1e-10)
    if not solution.success or np.linalg.norm(solution.fun) > 1e-6 or min(start[2], target[2]) < 0:
        return fallback[0], fallback[1], False, sd
    states[1] = np.r_[start, solution.x]
    return states, [True]*3, True, sd


def predict(t, times, states, ok):
    owner = np.searchsorted(times[1:],t,side="right")
    prediction = np.full((len(t),6),np.nan)
    for j in range(3):
        selected = (owner == j) & (t >= times[j])
        if ok[j] and selected.any():
            prediction[selected] = flight_states(states[j],t[selected]-times[j],K)
    return prediction


def error_pair(delta, mask):
    good = mask & np.isfinite(delta).all(axis=1)
    return [int(np.sum(good)), int(mask.sum()), float(np.sum(delta[good]**2))]


def score(camera,t,uv,hold,truth,reference,owner,times,states,ok,target_times):
    estimate = predict(t,times,states,ok)
    delta = estimate[:,:3] - truth[:,:3]
    rays = truth[:,:3] - camera.center
    rays /= np.linalg.norm(rays,axis=1)[:, None]
    axial = np.sum(delta*rays,axis=1)[:,None]
    pixel = np.full_like(uv,np.nan)
    valid = np.isfinite(delta).all(axis=1)
    pixel[valid] = camera.project(estimate[valid,:3])-uv[valid]
    all_t = np.ones(len(t),bool)
    mid = owner == 1
    contact = states[:,:3]-reference[:,:3]
    contact[~np.array(ok)] = np.nan
    seams = [float(np.linalg.norm(flight_states(states[j],[times[j+1]-times[j]],K)[0,:3]-states[j+1,:3]))
             for j in range(2) if ok[j] and ok[j+1]]
    scores = dict(xyz=error_pair(delta,all_t),short_xyz=error_pair(delta,mid),long_xyz=error_pair(delta,~mid),
                  short_ray=error_pair(axial,mid),short_cross_ray=error_pair(delta-axial*rays,mid),
                  short_z=error_pair(delta[:,2:],mid),short_speed=error_pair(
                      (np.linalg.norm(estimate[:,3:],axis=1)-np.linalg.norm(truth[:,3:],axis=1))[:,None],mid),
                  contacts=error_pair(contact,np.ones(3,bool)),held_pixels=error_pair(pixel,hold),
                  clock_s=error_pair((times-target_times)[:,None],np.array([False,True,True])),
                  seam=error_pair(np.array(seams)[:,None],np.ones(len(seams),bool)))
    scores["seam"][1] = 2
    return scores, estimate


def run(seed, quality):
    camera,t,raw,covariance,train,hold,pose,oracle,noisy,truth,reference,owner = create(seed, quality)
    exact = np.array(CFG["times_s"][:3])
    feet = np.array([p.foot for p in pose])
    records, poses, example = [], [], {}
    previous = {}
    for clock in ("exact","manual"):
        nominal = exact if clock == "exact" else noisy
        windows = [ContactWindow(s,s-(CFG["manual_radius_s"] if j and clock=="manual" else 0.),
                                 s+(CFG["manual_radius_s"] if j and clock=="manual" else 0.),clock)
                   for j,s in enumerate(nominal)]
        for fault in ("clean","biased_middle"):
            uv = raw.copy()
            if fault != "clean":
                uv[train & (owner==1)] += CFG["detector_bias_px"]
            models = [local_model(camera,t,uv,covariance,train,windows,j,feet,both=True) for j in range(3)]
            fits = [fit_map(model) for model in models]
            individual = np.array([f.x for f in fits])
            methods = {"independent": (nominal,individual,[True]*3)}
            obs = RallyObservations(t,uv,windows,source="synthetic",feet_xy_m=feet,covariance_px2=covariance)
            for vary in ([False,True] if clock == "manual" else [False]):
                fitted = fit_rally(camera,obs,train,estimate_times=vary,use_terminal=False,fixed_k=K)
                methods["strict_window" if vary else "strict"] = (
                    fitted.contact_times_s,fitted.launches,[s=="ok" for s in fitted.segment_status])
            soft_models = [local_model(camera,t,uv,covariance,train,windows,j,feet,both=False) for j in range(3)]
            soft, ok = soft_joint(soft_models,individual)
            methods["soft_5cm"] = nominal, soft, ok
            b, ok, gated, sd = bridge(models,fits,nominal,methods["strict"][1:])
            methods["two_sided"] = nominal, b, ok
            forced_b, forced_ok, _, _ = bridge(models,fits,nominal,methods["strict"][1:],force=True)
            methods["always_bridge"] = nominal, forced_b, forced_ok
            endpoints = np.array([models[0].end_position(individual[0]), individual[1,:3],
                                  models[1].end_position(individual[1]), individual[2,:3]])
            endpoint_rays = endpoints - camera.center
            endpoint_rays /= np.linalg.norm(endpoint_rays,axis=1)[:,None]
            endpoint_errors = np.sum((endpoints-reference[[1,1,2,2],:3])*endpoint_rays,axis=1)
            for name,(times,states,status) in methods.items():
                scores, prediction = score(camera,t,raw,hold,truth,reference,owner,times,states,status,exact)
                key = (clock,name)
                if fault == "clean":
                    previous[key] = prediction
                else:
                    difference = prediction[:,:3] - previous[key][:,:3]
                    scores["neighbour_shift"] = error_pair(difference,owner!=1)
                records.append(dict(seed=seed,quality=quality,clock=clock,fault=fault,method=name,scores=scores,
                                    ok=[bool(s) for s in status],bridge_used=gated if name=="two_sided" else None,
                                    endpoint_ray_sd_m=sd if name=="two_sided" else None,
                                    endpoint_ray_error_m=endpoint_errors.tolist() if name=="two_sided" else None))
                if seed == CFG["sharper_neighbours_seed_first"] and clock == "exact":
                    example[f"{fault}_{name}"] = np.where(np.isfinite(prediction[:,:3]),prediction[:,:3],None).tolist()
            if quality=="uniform" and clock == "exact" and fault == "clean":
                naked = local_model(camera,t,uv,covariance,train,windows,1,None,both=False)
                naked_fit = fit_map(naked)
                for name in ("pixels","feet","shoulder","wrist","wrist_class","oracle"):
                    # All anthropometric arms retain the same 1 m foot proxy.
                    model = naked if name in ("pixels","oracle") else models[1]
                    if name=="pixels":
                        state, ok = naked_fit.x, True
                    elif name=="feet":
                        state, ok = fits[1].x, True
                    else:
                        initial = naked_fit.x if name=="oracle" else individual[1]
                        state, ok = fit_player(model, initial, pose, oracle, name)
                    states = individual.copy()
                    states[1] = state
                    scores, _ = score(camera,t,raw,hold,truth,reference,owner,exact,states,[False,ok,False],exact)
                    poses.append(dict(seed=seed,method=name,scores={k:scores[k] for k in (
                        "short_xyz","short_ray","short_cross_ray","short_z","short_speed")},
                        visible_wrists=int(sum(p.wrist_segment is not None for p in pose[1:]))))
    if example:
        example.update(t=t.tolist(),truth=truth[:,:3].tolist(),short=(owner==1).tolist())
    return records, poses, example


def aggregate(rows, fields):
    by_key = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        group = by_key.setdefault(key,[])
        group.append(row)
    result = []
    for key, group in by_key.items():
        record = dict(zip(fields,key))
        record["rallies"] = len(group)
        if "bridge_used" in group[0]:
            record["full_rallies"] = sum(all(row["ok"]) for row in group)
            record["bridge_used"] = sum(row["bridge_used"] is True for row in group)
        for score in group[0]["scores"]:
            n,total,sse = np.sum([row["scores"][score] for row in group],axis=0)
            record[score+"_n"] = int(n)
            record[score+"_target"] = int(total)
            record[score+"_rmse"] = float(np.sqrt(sse/n)) if n else None
        result.append(record)
    return result


def paired_differences(records):
    """Paired rally bootstrap on complete common grids. Negative means smaller error."""
    rows = []
    for quality in ("uniform","sharper_neighbours"):
        for clock in ("exact","manual"):
            for fault in ("clean","biased_middle"):
                group = [r for r in records if (r["quality"],r["clock"],r["fault"])==(quality,clock,fault)]
                base = {r["seed"]:r for r in group if r["method"]=="strict"}
                for name in sorted({r["method"] for r in group}-{"strict"}):
                    for metric in ("short_xyz","long_xyz"):
                        pairs = []
                        for row in group:
                            if row["method"] != name:
                                continue
                            a, b = (r["scores"][metric] for r in (row,base[row["seed"]]))
                            if a[0] == a[1] == b[0] == b[1] and a[0] > 0:
                                pairs.append([a[2]/a[0],b[2]/b[0]])
                        if not pairs:
                            continue
                        values = np.asarray(pairs)
                        # Each rally contributes the same scheduled number of frames in this design.
                        rng = np.random.default_rng(84290)
                        idx = rng.integers(len(pairs),size=(2000,len(pairs)))
                        estimates = np.sqrt(values[idx].mean(axis=1))
                        boot = estimates[:,0]-estimates[:,1]
                        difference = np.sqrt(values.mean(axis=0))
                        rows.append(dict(quality=quality,clock=clock,fault=fault,method=name,reference="strict",
                                         metric=metric,rallies=len(pairs),scheduled=len(base),
                                         delta_rmse_m=float(difference[0]-difference[1]),
                                         low95_m=float(np.quantile(boot,.025)),high95_m=float(np.quantile(boot,.975))))
    return rows


def verify():
    records = json.loads((OUT/"rallies.json").read_text())
    poses = json.loads((OUT/"player-rallies.json").read_text())
    summary = json.loads((OUT/"summary.json").read_text())
    assert summary == aggregate(records,["quality","clock","fault","method"])
    for row in [*records,*poses]:
        scores = row["scores"]
        left, axial, transverse = (scores[k] for k in ("short_xyz","short_ray","short_cross_ray"))
        assert left[:2] == axial[:2] == transverse[:2]
        assert np.isclose(left[2], axial[2]+transverse[2], rtol=1e-9, atol=1e-12)
        assert all(0 <= n <= target and sse >= 0 for n,target,sse in scores.values())
    for row in records:
        if row["method"] in ("two_sided","always_bridge","strict","strict_window"):
            assert row["scores"]["seam"][2] < 2*(1e-6)**2
    for r in summary:
        assert r["rallies"] == CFG["n_seeds"] and r["xyz_target"] == CFG["n_seeds"]*65
    print(f"Verified {len(records)} rally fits and {len(poses)} contact-cue fits.")


def draw(summary, player, example):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(13.5,4.2),layout="constrained")
    exact = [r for r in summary if r["clock"]=="exact" and r["quality"]=="sharper_neighbours"]
    labels = ["independent","strict","soft_5cm","two_sided"]
    x = np.arange(len(labels))
    for offset,fault in ((-.18,"clean"),(.18,"biased_middle")):
        values = [next(r for r in exact if r["method"]==m and r["fault"]==fault)["short_xyz_rmse"] for m in labels]
        axes[0].bar(x+offset,values,.35,label=fault.replace("_"," "))
    axes[0].set(xticks=x,xticklabels=["free","strict","5 cm","bridge"],ylabel="Short-flight 3D RMSE (m)")
    axes[0].legend(frameon=False)
    axes[1].barh([r["method"] for r in player],[r["short_ray_rmse"] for r in player],color="#278a85")
    axes[1].invert_yaxis()
    axes[1].set(xlabel="Short-flight LOS RMSE (m)")
    for lab,color in (("strict","#CC6677"),("two_sided","#0072B2")):
        clean = np.array(example["clean_"+lab],float)
        biased = np.array(example["biased_middle_"+lab],float)
        axes[2].plot(example["t"],np.linalg.norm(clean-biased,axis=1),label=lab,color=color)
    axes[2].axvspan(*CFG["times_s"][1:3],alpha=.15,color="gray",label="biased shot")
    axes[2].set(xlabel="Time (s)",ylabel="Motion after local corruption (m)")
    axes[2].legend(frameon=False)
    axes[0].set_title("Precise neighbouring shots")
    axes[1].set_title("Simulated contact cues")
    axes[2].set_title(f"Paired rally {CFG['sharper_neighbours_seed_first']}")
    fig.savefig(OUT/"rally.png",dpi=155)
    plt.close(fig)


def worker(job):
    with threadpool_limits(limits=1):
        return run(*job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--verify",action="store_true",help="validate the stored full-grid and seam accounting")
    args = parser.parse_args()
    if args.verify:
        verify()
        return
    jobs = [(start+i, quality) for start,quality in (
        (CFG["seed_first"],"uniform"),(CFG["sharper_neighbours_seed_first"],"sharper_neighbours"))
            for i in range(CFG["n_seeds"])]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        batches = list(pool.map(worker,jobs))
    records = [r for batch,_,_ in batches for r in batch]
    poses = [r for _,batch,_ in batches for r in batch]
    summary = aggregate(records,["quality","clock","fault","method"])
    player = aggregate(poses,["method"])
    coverage = []
    for quality in ("uniform","sharper_neighbours"):
        for clock,fault in [(a,b) for a in ("exact","manual") for b in ("clean","biased_middle")]:
            group = [r for r in records if r["quality"]==quality and r["clock"]==clock
                     and r["fault"]==fault and r["method"]=="two_sided"]
            error = np.array([r["endpoint_ray_error_m"] for r in group])
            sd = np.array([r["endpoint_ray_sd_m"] for r in group])
            for j,name in enumerate(("clear_end","short_start","short_end","lift_start")):
                valid = np.isfinite(sd[:,j]) & (sd[:,j]>0)
                coverage.append(dict(quality=quality,clock=clock,fault=fault,endpoint=name,
                                     n=int(valid.sum()),target=len(group),
                                     covered90=int(np.sum(valid & (abs(error[:,j]) <= 1.644854*sd[:,j]))),
                                     median_sd_m=float(np.median(sd[valid,j])) if valid.any() else None))
    example = next(batch[2] for batch in batches if batch[2])
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT/"rallies.json",records)
    write_json(OUT/"player-rallies.json",poses)
    write_json(OUT/"example.json",example)
    write_json(OUT/"summary.json",summary)
    write_rows(OUT/"player-summary.csv",player)
    write_rows(OUT/"endpoint-coverage.csv",coverage)
    write_rows(OUT/"paired-differences.csv",paired_differences(records))
    draw(summary,player,example)
    verify()


if __name__ == "__main__":
    main()
