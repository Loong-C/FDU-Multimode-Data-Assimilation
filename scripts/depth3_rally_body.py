"""Development-only information value of noisy 2D player joints; no actual pose detector scores."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from scipy.linalg import null_space
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT, SCENARIOS, create_case
from badminton.depth3_body import BodyReach, HandLandmarks
from badminton.depth3_rally import fit_depth3_rally
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read
from scripts.depth3_rally_develop import FROZEN, OUT, summary


def circle_between(a,b,length_a,length_b,phase):
    vector = b-a
    distance = np.linalg.norm(vector)
    direction = vector/distance
    length = (length_a**2-length_b**2+distance**2)/(2*distance)
    radius = np.sqrt(max(0.,length_a**2-length**2))
    tangent = null_space(direction[None,:])
    return a+length*direction+radius*(tangent@np.array([np.cos(phase),np.sin(phase)]))


def make_pose(foot,hit,standing_height,rng):
    # The synthetic rally generator predates body kinematics. A physically
    # impossible contact for this drawn player yields a missing landmark packet.
    sign = -np.sign(foot[0])
    yaw = rng.normal(0.,.5)
    across = sign*np.array([-np.sin(yaw), np.cos(yaw)])
    shoulder_width = .22*standing_height*rng.uniform(.94,1.06)
    upper,fore = standing_height*np.array([.185,.17])*rng.uniform(.94,1.06,2)
    racket = rng.uniform(.565,.655)
    toward = hit[:2]-foot[:2]
    toward /= max(np.linalg.norm(toward),.001)
    lateral = np.array([-toward[1],toward[0]])
    for _ in range(16):
        lean = rng.uniform(.02,.30)*toward+rng.uniform(-.13,.13)*lateral
        shrug = rng.uniform(-.035,.105)
        center = foot+np.r_[lean,.82*standing_height+shrug]
        shoulder = center + np.r_[.5*shoulder_width*across,0.]
        other = 2*center-shoulder
        d = np.linalg.norm(hit-shoulder)
        lo,hi = max(.55*(upper+fore),abs(d-racket)+1e-4),min(.99*(upper+fore),d+racket-1e-4)
        if hi<lo:
            continue
        span = rng.uniform(lo,hi)
        wrist = circle_between(shoulder,hit,span,racket,rng.uniform(-np.pi,np.pi))
        for phase in rng.uniform(-np.pi,np.pi,8):
            elbow = circle_between(shoulder,wrist,upper,fore,phase)
            if np.dot(wrist-elbow,hit-wrist)/(fore*racket)>-.65:
                return np.stack([shoulder,other,elbow,wrist])
    return None


def generate_packets(case):
    """Only the mock camera sees truth; the solver receives noisy landmark pixels and optional scale."""
    feed = np.random.default_rng(np.random.SeedSequence(case.seed).spawn(5)[2])
    heights = np.random.default_rng([case.seed,769321]).uniform(1.62,1.94,2)
    scale_error = np.random.default_rng([case.seed,745132]).normal(0,.09,2)
    packets,labels,signs = [],[],{}
    for j,hit in enumerate(case.true_launches[:,:3]):
        # Recreate the original simulator's physical foot before its camera
        # projection. Its noisy projected coordinate is the shared estimator input.
        orientation = feed.uniform(-np.pi,np.pi)
        reach = feed.uniform(.25,1.1)*np.array([np.cos(orientation),np.sin(orientation)])
        jump = feed.uniform(.12,.32) if feed.random()<.35 else 0.
        foot = np.r_[hit[:2]-reach,jump]
        feed.normal(0.,3.,2)
        rng = np.random.default_rng([case.seed,593144,j])
        pose = make_pose(foot, hit, heights[j%2], rng)
        label = "usable"
        if pose is None:
            label = "no_reachable_articulation"
        elif rng.random()<.15:
            label = "joint_occlusion"
        if label != "usable":
            packets.append(None)
            labels.append(label)
            continue
        signed_view = np.dot(hit-pose[-1],pose[-1]-case.true_camera.center)
        signs[j] = int(np.sign(signed_view)) or 1
        # The nearest video frame can miss contact even with the true event.
        # The wrist moves faster than the elbow over the resulting short offset.
        dt = case.observations.contacts[j].time_s-case.true_contact_times[j]+rng.uniform(-.02,.02)
        swing = rng.normal(size=3)
        swing /= np.linalg.norm(swing)
        pose += dt*np.array([.2,.2,1.5,3.5])[:,None]*swing
        pixels = case.true_camera.project(pose)
        pixels += rng.normal(0,1.5,2)+rng.normal(0,3.5,pixels.shape)
        if rng.random()<.08:
            pixels[2:] += rng.normal(0,15.,(2,2))
            label = "corrupted_distal_joints"
        packets.append(HandLandmarks(pixels,5.,float(heights[j%2]+scale_error[j%2]),.09))
        labels.append(label)
    return packets,labels,signs


def task(job):
    seed,scenario,methods,saved,solver = job
    with threadpool_limits(limits=1):
        case = create_case(seed,scenario)
        packets,labels,signs = generate_packets(case)
        tracks = {row["method"]:np.array([p if p is not None else [np.nan]*3 for p in row["prediction_m"]])
                  for row in saved}
        ess, statuses = {},{}
        for method in methods:
            observations = packets
            if method.startswith("population"):
                observations = [replace(p,height_estimate_m=None) if p is not None else None for p in packets]
            sign_measurements = {}
            if method.startswith("oracle_sign"):
                accuracy=.85 if "85" in method else 1.
                for j,truth_sign in signs.items():
                    if "last" in method and j != len(packets)-1:
                        continue
                    draw=np.random.default_rng([case.seed,283006,j]).random()
                    sign_measurements[j]=(truth_sign if draw<accuracy else -truth_sign,accuracy)
            evidence = BodyReach(case.camera,case.observations.feet_xy_m,observations,
                                 directional=method.endswith("forearm"),moment=method.endswith(("moment","wrist","vector")),
                                 wrist_only=method.endswith("wrist"),viewing_sign=sign_measurements,
                                 vector_residual=method.endswith("vector"))
            fit = fit_depth3_rally(case.camera,case.observations,case.fit_mask,method=solver,body_reach=evidence)
            tracks[method] = fit.predict(case.score_time)[0]
            ess[method] = evidence.diagnostics
            statuses[method] = list(fit.segment_status)
        common = np.logical_and.reduce([np.isfinite(t).all(axis=1) for t in tracks.values()])
        rays = case.true_states[:,:3]-case.true_camera.center
        rays /= np.linalg.norm(rays,axis=1)[:,None]
        rows = []
        for method,p in tracks.items():
            diff = p-case.true_states[:,:3]
            short = common & (case.owner==1)
            depth = np.einsum("ij,ij->i",diff[short],rays[short])
            rows.append(dict(seed=seed,scenario=scenario,method=method,common=int(common.sum()),
                             planned=len(p),available=int(np.isfinite(p).all(axis=1).sum()),
                             xyz_sse=float(np.sum(diff[common]**2)),short=int(short.sum()),
                             short_los_sse=float(depth@depth), landmark_labels=labels,
                             samples=ess.get(method), status=statuses.get(method),
                             segment_sse=[float(np.sum(diff[common & (case.owner==j)]**2)) for j in range(3)],
                             segment_count=[int(np.sum(common & (case.owner==j))) for j in range(3)],
                             rms_move_from_previous=float(np.linalg.norm((p-tracks["feet_posture_white"])[common])/
                                                          np.sqrt(common.sum())) if common.any() else None))
        return rows


def witness():
    case = create_case(87018,"manual_clean")
    source = ROOT/"results/depth2/rally"
    posing = read(source/"ordinary-common-body.json")["poses"]
    worlds = read(source/"ordinary-counterexample.json")
    positions = [np.array(worlds[key]["launches"])[:,:3] for key in ("low","high")]
    packets = []
    for rec in posing:
        foot,shoulder,elbow,wrist = np.array([rec[key] for key in ("foot","shoulder","elbow","wrist")])
        # The earlier witness fixed one shoulder only. Give both worlds the
        # same additional shoulder, a plausible width away on the same torso.
        torso_axis = foot[:2]-shoulder[:2]
        if np.linalg.norm(torso_axis)<1e-8:
            torso_axis = np.array([0.,1.])
        other = shoulder+np.r_[.38*torso_axis/np.linalg.norm(torso_axis),0.]
        uv = case.camera.project(np.array([shoulder,other,elbow,wrist]))
        packets.append(HandLandmarks(uv,5.,1.78,.09))
    results = {}
    for mode in ("shell","forearm","moment","oracle_low_sign","oracle_high_sign"):
        sign={}
        if mode.startswith("oracle"):
            for j,v in enumerate(posing):
                k=0 if mode=="oracle_low_sign" else 1
                sign[j]=(int(np.sign(v["shaft_signed_viewing_depth_m"][k])),1.)
        body = BodyReach(case.camera,case.observations.feet_xy_m,packets,
                         directional=mode=="forearm",moment=mode=="moment" or bool(sign),viewing_sign=sign)
        scores = [body(p)[1] for p in positions]
        results[mode] = dict(
            low_nll=(.5*scores[0]**2).tolist(), high_nll=(.5*scores[1]**2).tolist(),
            all_three_log_likelihood_ratio_low_vs_high=float(.5*np.sum(scores[1]**2-scores[0]**2)))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds",nargs="+",type=int,default=list(range(87001,87025)))
    parser.add_argument("--scenarios",nargs="+",choices=SCENARIOS,default=SCENARIOS)
    parser.add_argument("--methods",nargs="+",choices=("population_shell","height_shell","height_forearm",
                        "population_wrist","population_moment","height_moment",
                        "population_moment_vector","height_moment_vector","oracle_sign85_vector",
                        "oracle_sign85_moment","oracle_sign100_moment","oracle_sign85_last_moment"),
                        default=["population_shell","height_shell","height_forearm"])
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--solver",choices=("replicate","multistart"),default="multistart")
    parser.add_argument("--output",default="landmark-development")
    args=parser.parse_args()
    if any(not 87001<=s<=87024 for s in args.seeds):
        raise ValueError("Only development sports examples are allowed here")
    saved=read(FROZEN)
    jobs=[(s,t,args.methods,[r for r in saved if (r["seed"],r["scenario"])==(s,t)],args.solver)
          for s in args.seeds for t in args.scenarios]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(task,jobs):
            rows.extend(batch)
            print(batch[0]["seed"],batch[0]["scenario"],flush=True)
    directory=OUT/args.output
    directory.mkdir(exist_ok=True,parents=True)
    write_json(directory/"runs.json",rows)
    write_json(directory/"summary.json",summary(rows))
    write_json(directory/"common-body-stress.json",witness())
    counts=Counter(label for r in rows if r["method"]=="baseline" and r["scenario"]==args.scenarios[0]
                   for label in r["landmark_labels"])
    write_json(directory/"protocol.json",dict(source="simulated extra 2D joint observations",seeds=args.seeds,
               scenarios=args.scenarios,methods=args.methods,solver=args.solver,unique_event_packets=dict(counts)))


if __name__=="__main__":
    main()
