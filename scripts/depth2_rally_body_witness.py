"""Can both ordinary competing rallies admit exactly the same foot, shoulder, elbow and wrist?"""
import json

import numpy as np
from matplotlib.figure import Figure
from scipy.linalg import null_space
from scipy.special import ndtr

from badminton.depth2_cases import create_case,reference_motion
from badminton.reconstruct import write_json,write_rows
from scripts.depth2_rally_dev import OUT


def angle_between(a,b):
    cosine=np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(cosine,-1,1))))


def joint_configuration(camera,floor,a,b):
    arm,forearm,racket=.34,.32,.61
    separation=b-a
    distance=np.linalg.norm(separation)
    if distance>2*racket:
        raise ValueError("The two equal racket-length spheres do not intersect")
    mid=.5*(a+b)
    directions=null_space((separation/distance)[None,:])
    circle=np.sqrt(racket*racket-.25*distance**2)
    lifts=np.linspace(0,.35,36)
    # Both worlds share these exact 3D joints. Only racket orientation changes.
    best=None
    for w_angle in np.linspace(0,2*np.pi,241)[:-1]:
        wrist=mid+circle*(directions@np.array([np.cos(w_angle),np.sin(w_angle)]))
        for lift in lifts:
            foot=np.r_[floor+(camera.center[:2]-floor)*lift/camera.center[2],lift]
            offset=wrist[:2]-foot[:2]
            horizontal=np.linalg.norm(offset)
            lean=min(.25,horizontal)
            shoulder=np.r_[foot[:2]+lean*offset/max(horizontal,1e-12),.82*1.78+lift]
            tangent=wrist-shoulder
            span=np.linalg.norm(tangent)
            if not abs(arm-forearm)<span<arm+forearm:
                continue
            along=(arm**2-forearm**2+span**2)/(2*span)
            perpendicular=np.sqrt(max(0.,arm**2-along**2))
            basis=null_space((tangent/span)[None,:])
            angles=np.linspace(0,2*np.pi,24,endpoint=False)
            elbows=shoulder+along*tangent/span+perpendicular*(basis@np.array([np.cos(angles),np.sin(angles)])).T
            shaft=np.stack((a-wrist,b-wrist))
            alignment=((wrist-elbows)@shaft.T)/(forearm*racket)
            i=int(np.argmax(np.min(alignment,axis=1)))
            worst_angle=float(np.degrees(np.arccos(np.clip(np.min(alignment[i]),-1,1))))
            if worst_angle>125:
                continue
            # Prefer a modest jump and a racket/forearm joint away from extreme flexion.
            merit=lift+.4*abs(span-.50)+.001*worst_angle
            if best is None or merit<best[0]:
                best=(merit,foot,shoulder,elbows[i],wrist)
    if best is None:
        raise RuntimeError("No common articulated body satisfied the stated bounds")
    _,foot,shoulder,elbow,wrist=best
    rays=np.array([a-wrist,b-wrist])
    pixel=camera.project(np.array([wrist,a,b]))
    camera_ray=wrist-camera.center
    camera_ray/=np.linalg.norm(camera_ray)
    values=dict(foot=foot.tolist(),shoulder=shoulder.tolist(),elbow=elbow.tolist(),wrist=wrist.tolist(),
                projected_common_joints_px=camera.project(np.array([foot,shoulder,elbow,wrist])).tolist(),
                upper_arm_m=float(np.linalg.norm(elbow-shoulder)),forearm_m=float(np.linalg.norm(wrist-elbow)),
                identical_racket_lengths_m=np.linalg.norm(rays,axis=1).tolist(),
                actual_jump_m=float(foot[2]),actual_shoulder_lean_m=float(np.linalg.norm(foot[:2]-shoulder[:2])),
                racket_to_forearm_degrees=[angle_between(v,wrist-elbow) for v in rays],
                shaft_3d_angle_degrees=angle_between(rays[0],rays[1]),
                shaft_image_angle_degrees=angle_between(pixel[1]-pixel[0],pixel[2]-pixel[0]),
                contact_tip_pixels=pixel[1:].tolist(),
                contact_tip_gap_px=float(np.linalg.norm(pixel[2]-pixel[1])),
                shaft_signed_viewing_depth_m=(rays@camera_ray).tolist())
    assert np.max(abs(np.asarray(values["identical_racket_lengths_m"])-racket))<1e-9
    assert np.isclose(values["upper_arm_m"],arm) and np.isclose(values["forearm_m"],forearm)
    assert np.linalg.norm(camera.project(foot)-camera.project(np.r_[floor,0.])) < 1e-8
    return values


def position(arm,t):
    tau=np.asarray(arm["times_s"])
    j=np.searchsorted(tau[1:],t,side="right")
    if np.isclose(t,tau[j]):
        return np.array(arm["launches"][j][:3])
    dt=t-tau[j]
    return reference_motion(np.array(arm["launches"][j]),dt,arm["drag_per_m"][j])(dt)[:3]


def main():
    case=create_case(87018,"manual_clean")
    info=json.loads((OUT/"ordinary-counterexample.json").read_text())
    low,high=info["low"],info["high"]
    poses=[]
    for j,(a,b,foot) in enumerate(zip(low["launches"],high["launches"],case.observations.feet_xy_m)):
        evidence=joint_configuration(case.camera,foot,np.array(a[:3]),np.array(b[:3]))
        poses.append(dict(event=j+1,**evidence))
    write_json(OUT/"ordinary-common-body.json",dict(note="Instantaneous common skeletons at the candidate contacts; "
               "no common swinging-motion sequence or precise contact clock is asserted.",poses=poses))
    rows=[]
    for site,t in (("first video frame",case.score_time[0]),("near centre of rapid flight",1.32),
                   ("early final flight",1.60),("late final flight",2.28),("last video frame",case.score_time[-1])):
        a,b=position(low,t),position(high,t)
        ray=a-case.camera.center
        ray/=np.linalg.norm(ray)
        for cue,distance in (("height",abs(a[2]-b[2])),("range",abs(np.linalg.norm(a-case.camera.center)-
                                                                  np.linalg.norm(b-case.camera.center))),
                             ("metric_xyz",np.linalg.norm(a-b))):
            # Equal-prior two-point Gaussian decision problem, not an end-to-end reconstruction accuracy.
            sd=.20
            rows.append(dict(site=site,shared_video_t_s=float(t),cue=cue,sigma_m=sd,difference_m=float(distance),
                             equal_prior_pair_confusion=float(ndtr(-distance/(2*sd)))))
    write_rows(OUT/"ordinary-pair-extra-measurement.csv",rows)
    final=poses[-1]
    skeleton=np.array([final[k] for k in ("foot","shoulder","elbow","wrist")])
    tips=np.array([w["launches"][-1][:3] for w in (low,high)])
    projected=case.camera.project(np.vstack((skeleton,tips)))
    fig=Figure(figsize=(8.2,3.6),layout="constrained")
    world,image=fig.subplots(1,2)
    world.plot(skeleton[:,0],skeleton[:,2],"o-",color="#666666",label="common body")
    image.plot(projected[:4,0],projected[:4,1],"o-",color="#666666",label="common body")
    for j,(style,color,tag) in enumerate((("-","#21618c","low range"),("--","#ce682d","high range"))):
        line=np.stack((skeleton[-1],tips[j]))
        world.plot(line[:,0],line[:,2],style,color=color,linewidth=2,label=tag)
        uv=projected[[3,4+j]]
        image.plot(uv[:,0],uv[:,1],style,color=color,linewidth=2,label=tag)
    world.set(xlabel="Court length (m)",ylabel="Height (m)",title="Same wrist, two racket directions")
    world.set_aspect("equal",adjustable="datalim")
    world.legend(fontsize=8)
    image.set(xlabel="Image u (px)",ylabel="Image v (px)",title="Projection at the final contact")
    image.set_aspect("equal",adjustable="datalim")
    image.invert_yaxis()
    image.legend(fontsize=8)
    fig.savefig(OUT/"ordinary-common-body.png",dpi=170)
    print([(r["event"],r["shaft_3d_angle_degrees"],r["contact_tip_gap_px"],r["shaft_signed_viewing_depth_m"])
           for r in poses])


if __name__=="__main__":
    main()
