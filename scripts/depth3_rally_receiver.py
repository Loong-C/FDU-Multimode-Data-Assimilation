"""Information from an independently visible next reception after the common crop."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import SCENARIOS,create_case
from badminton.depth3_body import BodyReach,HandLandmarks
from badminton.depth3_receiver import ReceiverObservation,cut_update
from badminton.depth3_rally import fit_depth3_rally
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator,read
from scripts.depth2_weak_pixels import amplified_direction
from scripts.depth3_rally_develop import FROZEN,OUT,summary
from scripts.depth3_rally_body import make_pose


def sensor(case,vector_residual=True):
    # Reconstruct the pre-existing generator's fourth target and end clock.
    # These values are used only by the mock measurements and the oracle arms.
    geometry=np.random.default_rng(np.random.SeedSequence(case.seed).spawn(5)[0])
    positions=np.array([[-4.8,-.6,2.15],[4.2,.6,2.63],[-2.5,-.4,1.42],[4.2,.4,2.15]])
    positions+=geometry.uniform(-1.,1.,positions.shape)*[.3,.35,.15]
    durations=np.array([1.20,.36,1.04])*geometry.uniform(.94,1.06,3)
    np.testing.assert_allclose(positions[:3],case.true_launches[:,:3])
    np.testing.assert_allclose(np.r_[0.,np.cumsum(durations[:2])],case.true_contact_times)
    actual=positions[-1]
    rng=np.random.default_rng([case.seed,761440])
    clock=durations.sum()+rng.uniform(-.025,.025)
    angle=rng.uniform(-np.pi,np.pi)
    reach=rng.uniform(.25,1.1)*np.array([np.cos(angle),np.sin(angle)])
    jump=rng.uniform(.12,.32) if rng.random()<.35 else 0.
    foot=np.r_[actual[:2]-reach,jump]
    uv=case.true_camera.project(foot)+rng.normal(0,3.,2)
    centre,ray=case.camera.rays(uv)
    floor=(centre-centre[2]/ray[2]*ray)[:2]
    metric=actual+rng.normal(0,.2,3)
    fate=rng.random()
    status="missing" if fate<.15 else "wrong_association" if fate<.23 else "issued"
    degraded=floor+rng.normal(0,1.3,2) if status=="wrong_association" else floor
    def packet(mode,point=None):
        return ReceiverObservation(clock-.025,clock+.025,mode,point,vector_residual)
    packets=dict(clock_only=packet("clock_only"),recipient_foot=packet("foot",floor),
                degraded_recipient_foot=packet("clock_only") if status=="missing" else packet("foot",degraded),
                oracle_height_20cm=packet("height",metric),oracle_xyz_20cm=packet("xyz",metric))
    depth_axis=floor-case.camera.center[:2]
    depth_axis/=np.linalg.norm(depth_axis)
    sign=np.random.default_rng([case.seed,68157]).choice([-1.,1.])
    packets["recipient_foot_shifted_75cm"]=packet("foot",floor+sign*.75*depth_axis)
    height=np.random.default_rng([case.seed,769321]).uniform(1.62,1.94,2)[1]
    height_error=np.random.default_rng([case.seed,745132]).normal(0,.09,2)[1]
    joints_rng=np.random.default_rng([case.seed,593144,3])
    pose=make_pose(foot,actual,height,joints_rng)
    body_status="unreachable"
    packets["recipient_foot_pose"]=packet("foot",floor)
    if pose is not None:
        body_status="occluded"
        if joints_rng.random()>=.15:
            dt=clock-durations.sum()+joints_rng.uniform(-.02,.02)
            swing=joints_rng.normal(size=3)
            swing/=np.linalg.norm(swing)
            pose+=dt*np.array([.2,.2,1.5,3.5])[:,None]*swing
            pixels=case.true_camera.project(pose)+joints_rng.normal(0,1.5,2)+joints_rng.normal(0,3.5,(4,2))
            body_status="issued"
            if joints_rng.random()<.08:
                pixels[2:]+=joints_rng.normal(0,15.,(2,2))
                body_status="distal_joint_error"
            hand=HandLandmarks(pixels,5.,height+height_error,.09)
            body=BodyReach(case.camera,np.array([floor]),[hand],moment=True)
            center,precision,_=body.gaussian[0]
            packets["recipient_foot_pose"]=ReceiverObservation(clock-.025,clock+.025,"body",center,vector_residual,precision,floor)
    return packets,dict(foot=status,body=body_status)


def task(job):
    seed,scenario,saved,challenge,vector_residual,strategy,requested=job
    with threadpool_limits(limits=1):
        case=create_case(seed,scenario)
        packets,status=sensor(case,vector_residual)
        tracks={r["method"]:np.asarray([p if p is not None else [np.nan]*3 for p in r["prediction_m"]])
                for r in saved}
        changed={}
        if challenge:
            direction,_=amplified_direction(case,fit_estimator("baseline",case))
            challenges=[replace(case,observations=replace(case.observations,uv=case.observations.uv+sign*3*direction))
                        for sign in (-1,1)]
        cases=[case]+(challenges if challenge else [])
        previous=[fit_estimator("feet_posture_white",c) for c in cases] if strategy=="cut" else []
        def estimate(i,packet):
            c=cases[i]
            if strategy=="cut":
                return cut_update(c.camera,c.observations,c.fit_mask,previous[i],packet)
            return fit_depth3_rally(c.camera,c.observations,c.fit_mask,method="replicate",receiver=packet)
        for name,packet in packets.items():
            if name not in requested:
                continue
            method="cut_"+name if strategy=="cut" else name
            fit=estimate(0,packet)
            tracks[method]=fit.predict(case.score_time)[0]
            if challenge:
                perturbed=[estimate(i,packet).predict(case.score_time)[0] for i in (1,2)]
                changed[method]=[]
                for p in perturbed:
                    take=np.isfinite(p).all(axis=1)&np.isfinite(tracks[method]).all(axis=1)
                    changed[method].append(dict(available=int(take.sum()),planned=len(take),
                        path_change_m=float(np.linalg.norm((p-tracks[method])[take])/np.sqrt(take.sum())) if take.any() else None))
        rows=[]
        common=np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in tracks.values()])
        rays=case.true_states[:,:3]-case.true_camera.center
        rays/=np.linalg.norm(rays,axis=1)[:,None]
        for method,p in tracks.items():
            delta=p-case.true_states[:,:3]
            short=common&(case.owner==1)
            radial=np.sum(delta[short]*rays[short],axis=1)
            rows.append(dict(seed=seed,scenario=scenario,method=method,available=int(np.isfinite(p).all(axis=1).sum()),
                             common=int(common.sum()),planned=len(p),xyz_sse=float(np.sum(delta[common]**2)),
                             short=int(short.sum()),short_los_sse=float(radial@radial),
                             segment_sse=[float(np.sum(delta[common&(case.owner==j)]**2)) for j in range(3)],
                             segment_count=[int(np.sum(common&(case.owner==j))) for j in range(3)],
                             degraded_input_status=status["foot"],receiver_pose_status=status["body"],weak_3px_changes=changed.get(method),
                             rms_move_from_previous=float(np.linalg.norm((p-tracks["feet_posture_white"])[common])/
                                                          np.sqrt(common.sum())) if common.any() else None))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--seeds",type=int,nargs="+",default=list(range(87001,87025)))
    parser.add_argument("--scenarios",nargs="+",choices=SCENARIOS,default=["manual_clean","combined"])
    parser.add_argument("--output",default="receiver-vector-development")
    parser.add_argument("--scalar",action="store_true")
    parser.add_argument("--strategy",choices=("joint","cut"),default="joint")
    parser.add_argument("--methods",nargs="+",choices=("clock_only","recipient_foot","degraded_recipient_foot","recipient_foot_pose",
                        "oracle_height_20cm","oracle_xyz_20cm","recipient_foot_shifted_75cm"),
                        default=["clock_only","recipient_foot","degraded_recipient_foot",
                        "oracle_height_20cm","oracle_xyz_20cm"])
    args=parser.parse_args()
    if any(not 87001<=s<=87024 for s in args.seeds):
        raise ValueError("This measurement study uses development inputs only")
    frozen=read(FROZEN)
    jobs=[(s,t,[r for r in frozen if (r["seed"],r["scenario"])==(s,t)],
           t=="manual_clean" and s in (87001,87012,87018),not args.scalar,args.strategy,args.methods) for s in args.seeds for t in args.scenarios]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in pool.map(task,jobs):
            rows.extend(group)
            print(group[0]["seed"],group[0]["scenario"],flush=True)
    directory=OUT/args.output
    directory.mkdir(exist_ok=True,parents=True)
    write_json(directory/"runs.json",rows)
    write_json(directory/"summary.json",summary(rows))
    write_json(directory/"protocol.json",dict(seeds=args.seeds,scenarios=args.scenarios,extra_fact="Confirmed following recipient at a manual +/-25ms time window; original ball frames and three launches retained",
        real_deployment="Use only when reception and its player are observed independently; current inputs simulated",
        vector_residual=not args.scalar,strategy=args.strategy,methods=args.methods,
        oracle=["oracle_height_20cm","oracle_xyz_20cm"]))


if __name__=="__main__":
    main()
