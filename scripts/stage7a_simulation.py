"""Blind, paired single-camera reconstruction of three-flight rallies with known 3D truth."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from badminton.camera import look_at_camera
from badminton.flight import DEFAULT_DRAG, GRAVITY
from badminton.observations import ContactWindow, StrokeObservations
from badminton.posterior import fit_map, flight_states
from badminton.reconstruct import ROOT, write_json, write_rows


CONFIG = json.loads((ROOT / "configs/stage7/sim-protocol.json").read_text(encoding="utf-8"))
OUT = ROOT / "results/stage7a/simulation"
METHODS = CONFIG["methods"]


def propagate(initial, k, duration):
    """Independent dense 3D truth integrator; also checks exported junctions."""
    def rate(_, state):
        v = state[3:]
        return np.r_[v, -k * np.linalg.norm(v)*v + [0., 0., -GRAVITY]]

    sol = solve_ivp(rate, (0., duration), initial, rtol=2e-10, atol=1e-11,
                    method="DOP853", dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.sol


@lru_cache(maxsize=16)
def truth_geometry(seed, k, kind):
    geom_rng = np.random.default_rng([seed, 70])
    config = CONFIG["truth"]
    times = np.r_[config["contact_times_s"], config[kind+"_time_s"]]
    hits = np.array([[-4.3,-.6,2.35], [3.85,.85,2.60], [-2.7,-.80,2.28],
                     [3.1,.6,0.] if kind == "ground" else [0.,.65,1.19]])
    hits[:, :2] += geom_rng.uniform(-.22, .22, (len(hits), 2))
    hits[:3, 2] += geom_rng.uniform(-.13, .13, 3)
    if kind == "net":
        hits[-1, 0] = 0.
    paths = []
    for start, end, duration in zip(hits[:-1], hits[1:], np.diff(times)):
        def endpoint_error(velocity):
            return propagate(np.r_[start,velocity], k, duration)(duration)[:3] - end

        guess = (end-start) / duration + [0.,0.,.5*GRAVITY*duration]
        sol = root(endpoint_error, guess)
        if not sol.success or np.linalg.norm(sol.fun) > 1e-6:
            raise ValueError("Synthetic shooting failed to create the prescribed reference")
        paths.append(propagate(np.r_[start,sol.x], k, duration))
    return times, hits, paths


@dataclass
class Input:
    camera: object
    t: np.ndarray
    uv: np.ndarray
    hold: np.ndarray
    contacts: list
    feet: np.ndarray
    terminal: str
    terminal_nominal: float


@dataclass
class Reference:
    times: np.ndarray
    hits: np.ndarray
    k: float
    segment: np.ndarray
    xyz: np.ndarray
    camera_b: object
    b_uv: np.ndarray


def generate(seed, scenario):
    settings = CONFIG["sensors"]
    kind = "net" if scenario == "net_collision" else "ground"
    k = CONFIG["truth"]["mismatched_k" if scenario == "drag_mismatch" else "matched_k"]
    events, hits, paths = truth_geometry(seed,k,kind)
    fps = CONFIG["fps"]
    frame = np.arange(1, int(np.floor((events[-1]+CONFIG["truth"]["tail_s"])*fps))+1)
    t = frame/fps
    owner = np.searchsorted(events[1:], t, side="right")
    # At the instant of terminal contact the final airborne solution still has
    # a defined endpoint. Only strictly later frames belong to post-impact.
    owner[np.isclose(t,events[-1],rtol=0,atol=1e-10)] = 2
    xyz = np.empty((len(t),3))
    for j,path in enumerate(paths):
        mask = owner==j
        xyz[mask] = path(t[mask]-events[j])[:3].T
    post = owner == 3
    xyz[post] = hits[-1]
    if kind=="net":
        dt = t[post]-events[-1]
        xyz[post,2] = np.maximum(0.,hits[-1,2] - 2.*dt -.5*GRAVITY*dt**2)
    assert xyz[:,2].min() >= -1e-6
    a = look_at_camera((-8.5,-13.0,7.5), (0,0,2), 880, (1280,720))
    b = look_at_camera((1.5,15.5,6.5), (0,0,2), 790, (1280,720))
    a_rng,b_rng,foot_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    uv = a.project(xyz) + a_rng.normal(0,settings["a_pixel_sd"],(len(t),2))
    uv_b = b.project(xyz) + b_rng.normal(0,settings["b_pixel_sd"],(len(t),2))
    feet = hits[:3,:2] + foot_rng.normal(0,settings["foot_proxy_sd_m"],(3,2))
    index = CONFIG["seeds"].index(seed)
    hold = frame%4 == index%4
    if scenario=="middle_damage":
        mid = np.flatnonzero((owner==1) & ~hold)
        uv[mid[len(mid)//4:3*len(mid)//4]] = np.nan
        uv[mid[1]] += [36.,27.]
        uv[mid[-2]] -= [36.,27.]
    sign = (-1)**index
    means = events[:3] + sign*np.array([.012,.029,-.024])
    radius = settings["event_radius_s"]
    candidates = [ContactWindow(float(v),float(v-radius),float(v+radius),"synthetic noisy racket event")
                  for v in means]
    assert np.all((uv_b>=0) & (uv_b<b.image_size))
    assert np.all(((uv>=0) & (uv<a.image_size)) | np.isnan(uv))
    obs = Input(a,t,uv,hold,candidates,feet,kind,events[-1]+sign*settings["terminal_nominal_error_s"])
    return obs, Reference(events,hits,k,owner,xyz,b,uv_b)


@dataclass
class Estimate:
    times: np.ndarray
    launches: np.ndarray
    ks: np.ndarray
    xyz: np.ndarray
    status: list
    used: np.ndarray
    segments: list
    contact_sd: np.ndarray
    time_sd: np.ndarray
    end: object
    solver_ok: bool


def independent(obs):
    times = np.array([hit.time_s for hit in obs.contacts])
    xyz = np.full((len(obs.t),3), np.nan)
    status = np.full(len(obs.t),"insufficient_observations",dtype=object)
    owner = np.searchsorted(times[1:],obs.t,side="right")
    used = np.zeros(len(obs.t),dtype=bool)
    launches, segments, sd = [], [], []
    for j,start in enumerate(obs.contacts):
        stop = obs.contacts[j+1] if j+1<len(times) else None
        flight = StrokeObservations(obs.t,obs.uv,start,stop,source="simulated A")
        mask = owner==j
        try:
            model = flight.fit_model(obs.camera,~obs.hold & mask,player=obs.feet[j],
                                     receiver=obs.feet[j+1] if stop else None)
            result = fit_map(model,max_nfev=1500)
            launches.append(result.x)
            segments.append("ok")
            used |= model.fit_mask
            xyz[mask] = flight_states(result.x,obs.t[mask]-start.time_s,DEFAULT_DRAG)[:,:3]
            status[mask] = "ok"
            sd.append(np.sqrt(np.diag(result.cov)[:3]))
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            segments.append(type(exc).__name__+": "+str(exc))
            launches.append(np.full(6,np.nan))
            sd.append(np.full(3,np.nan))
    return Estimate(times,np.array(launches),np.full(3,DEFAULT_DRAG),xyz,status.tolist(),used,
                    segments,np.array(sd),np.zeros(3),None,all(s=="ok" for s in segments))


def fitted(obs, method):
    if method=="single_65":
        return independent(obs)
    from badminton.rally import RallyObservations, TerminalEvent, fit_rally
    end = TerminalEvent(obs.terminal,obs.terminal_nominal,"simulated noisy event",
                        sigma_s=CONFIG["sensors"]["terminal_sigma_s"])
    data = RallyObservations(obs.t, obs.uv, obs.contacts, source="simulated A", feet_xy_m=obs.feet,terminal=end)
    mode = "shared" if method in ("joint_shared","shared_terminal") else "per_stroke" if method=="per_stroke_terminal" else "fixed"
    result = fit_rally(obs.camera,data,~obs.hold,estimate_times=method!="joint_fixed_time",drag=mode,
                       use_terminal=method.endswith("_terminal"),robust=method!="gaussian_terminal")
    xyz,status = result.predict(obs.t)
    return Estimate(np.array(result.contact_times_s),np.array(result.launches),np.array(result.k),
                    np.array(xyz),list(status),np.asarray(result.fit_mask),list(result.segment_status),
                    np.asarray(result.contact_position_sd_m),np.asarray(result.contact_time_sd_s),
                    result.terminal_time_s,bool(result.success))


def rmse_record(error, expected, predicted):
    ok = expected & predicted
    n = int(ok.sum())
    target = int(expected.sum())
    sse = float(np.sum(error[ok]**2))
    available = float(np.sqrt(sse/n)) if n else None
    return dict(n=n,target=target,sse=sse,rmse_available=available,rmse_full=available if n==target else None)


def scores(obs, ref, estimate):
    xyz = estimate.xyz
    seen = np.isfinite(xyz).all(axis=1)
    uv_a = np.full_like(obs.uv,np.nan)
    uv_b = np.full_like(obs.uv,np.nan)
    if seen.any():
        uv_a[seen] = obs.camera.project(xyz[seen])
        uv_b[seen] = ref.camera_b.project(xyz[seen])
    physical = ref.segment < 3
    last = ref.segment==2
    counts = {"a_full":(uv_a-obs.uv,obs.hold), "a_flight":(uv_a-obs.uv,obs.hold & physical),
              "a_last_flight":(uv_a-obs.uv,obs.hold & last), "b_flight":(uv_b-ref.b_uv,physical),
              "xyz_flight":(xyz-ref.xyz,physical), "xyz_last_flight":(xyz-ref.xyz,last)}
    for j in range(3):
        counts["xyz_shot_"+str(j+1)] = (xyz-ref.xyz,ref.segment==j)
    metrics = {k:rmse_record(e,m,seen) for k,(e,m) in counts.items()}
    metrics["xyz_neighbours"] = rmse_record(xyz-ref.xyz,physical & (ref.segment!=1),seen)
    gap = []
    for j,dt in enumerate(np.diff(estimate.times)):
        if np.isfinite(estimate.launches[j:j+2]).all():
            end = propagate(estimate.launches[j],estimate.ks[j],dt)(dt)[:3]
            gap.append(float(np.linalg.norm(end-estimate.launches[j+1,:3])))
    return metrics, seen, gap


def serial(value):
    arr = np.asarray(value)
    if arr.ndim:
        return [serial(v) for v in arr]
    x = float(arr)
    return x if np.isfinite(x) else None


def run(job):
    seed,scenario = job
    obs,ref = generate(seed,scenario)
    fits, frames = [], []
    for method in METHODS:
        tic = perf_counter()
        try:
            est = fitted(obs,method)
            error = None
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
            n = len(obs.t)
            est = Estimate(np.full(3,np.nan),np.full((3,6),np.nan),np.full(3,np.nan),np.full((n,3),np.nan),
                           ["optimizer_failed"]*n,np.zeros(n,dtype=bool),["optimizer_failed"]*3,
                           np.full((3,3),np.nan),np.full(3,np.nan),None,False)
            error = str(exc)
        seconds = perf_counter()-tic
        metrics,seen,gaps = scores(obs,ref,est)
        assert not np.any(obs.hold & est.used)
        airborne = ref.segment<3
        record = dict(seed=seed,scenario=scenario,method=method,seconds=seconds,error=error,fit_accepted=est.solver_ok,
                      segment_status=est.segments,full_flight_scored=bool(seen[airborne].all()),
                      premature_stops=int(np.sum(airborne & ~seen)),post_available=int(np.sum(~airborne & seen)),
                      post_frames=int((~airborne).sum()),true_terminal_s=ref.times[-1],terminal_s=est.end,
                      fit_points=int(est.used.sum()),holdout_count=int(obs.hold.sum()),
                      true_times_s=ref.times[:3].tolist(),estimated_times_s=serial(est.times),
                      true_contacts_m=ref.hits[:3].tolist(),launches=serial(est.launches),true_k=ref.k,k=serial(est.ks),
                      gaps_m=gaps,contact_sd_m=serial(est.contact_sd),time_sd_s=serial(est.time_sd),
                      scores=metrics)
        fits.append(record)
        for i,t in enumerate(obs.t):
            row = dict(seed=seed,scenario=scenario,method=method,frame=round(t*CONFIG["fps"]),t_s=t,
                       holdout=int(obs.hold[i]),in_fit=int(est.used[i]),state=str(est.status[i]))
            row.update(dict(zip(("x","y","z"),serial(est.xyz[i]))))
            frames.append(row)
    return fits,frames


def summarize(fits):
    summary = []
    for scenario in CONFIG["scenarios"]:
        for method in METHODS:
            group = [f for f in fits if f["scenario"]==scenario and f["method"]==method]
            row = dict(scenario=scenario,method=method,attempted=len(group),
                       accepted_rallies=sum(f["fit_accepted"] for f in group),
                       three_supported=sum(f["segment_status"]==["ok"]*3 for f in group),
                       full_preimpact_grids=sum(f["full_flight_scored"] for f in group),
                       missing_preimpact=sum(f["premature_stops"] for f in group),
                       continued_post=sum(f["post_available"] for f in group),
                       post_count=sum(f["post_frames"] for f in group))
            for key in group[0]["scores"]:
                pairs = [f["scores"][key] for f in group]
                n = sum(p["n"] for p in pairs)
                target = sum(p["target"] for p in pairs)
                rms = np.sqrt(sum(p["sse"] for p in pairs)/n) if n else None
                row.update({key+"_rmse_available":rms,key+"_rmse_all":rms if n==target else None,
                            key+"_n":n,key+"_target":target})
            times = np.array([f["estimated_times_s"] for f in group],dtype=float)
            true_t = np.array([f["true_times_s"] for f in group])
            launch = np.array([f["launches"] for f in group],dtype=float)[:,:,:3]
            err = launch - np.array([f["true_contacts_m"] for f in group])
            row["timing_mae_ms"] = serial(1000*np.nanmean(np.abs(times-true_t))) if np.isfinite(times).any() else None
            row["contact_rmse_m"] = serial(np.sqrt(np.nanmean(np.sum(err**2,axis=-1)))) if np.isfinite(err).any() else None
            pos_sd = np.array([f["contact_sd_m"] for f in group],dtype=float)[:,1:]
            time_sd = np.array([f["time_sd_s"] for f in group],dtype=float)[:,1:]
            for label,delta,sd in (("hit_position",err[:,1:],pos_sd),("hit_time",times[:,1:]-true_t[:,1:],time_sd)):
                valid = np.isfinite(delta) & np.isfinite(sd) & (sd>0)
                row[label+"_interval_n"] = int(valid.sum())
                row[label+"_covered90"] = int(np.sum((abs(delta)<=1.64485362695*sd) & valid))
            gaps = [g for f in group for g in f["gaps_m"]]
            row["max_gap_m"] = max(gaps) if gaps else None
            ends = [abs(f["terminal_s"]-f["true_terminal_s"]) for f in group if f["terminal_s"] is not None]
            row["terminal_mae_ms"] = 1000*float(np.mean(ends)) if ends else None
            kvals = np.array([f["k"] for f in group],dtype=float)
            row["mean_k"] = serial(np.nanmean(kvals)) if np.isfinite(kvals).any() else None
            row["mean_seconds"] = float(np.mean([f["seconds"] for f in group]))
            summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    if args.workers<1:
        parser.error("workers must be positive")
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key] = "1"
    jobs = [(seed,scenario) for seed in CONFIG["seeds"] for scenario in CONFIG["scenarios"]]
    if args.workers==1:
        result = [run(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            result = list(pool.map(run,jobs))
    fits = [row for rows,_ in result for row in rows]
    frames = [row for _,rows in result for row in rows]
    OUT.mkdir(exist_ok=True,parents=True)
    write_json(OUT/"fits.json",fits)
    write_rows(OUT/"frames.csv",frames)
    write_rows(OUT/"summary.csv",summarize(fits))


if __name__ == "__main__":
    main()
