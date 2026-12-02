"""Change only the flanking-flight times while preserving the middle flight's observations."""
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq,root

from .court import DOUBLES_HALF_WIDTH,net_height
from .camera import Camera
from .depth2_cases import create_case,reference_motion
from .flight import GRAVITY
from .forward import virtual_camera


def wing_case(seed,scenario,scale,view="fuzhou"):
    if (not 87001<=seed<=87024 or scenario not in ("manual_clean","combined") or scale not in (1.,1.5,2.)
            or view not in ("fuzhou","stage4_oblique")):
        raise ValueError("Unscheduled wing-duration development case")
    old=create_case(seed,scenario)
    generators=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    geometry,pixel,player,_,stress=generators
    waypoints=np.array([[-4.8,-.6,2.15],[4.2,.6,2.63],[-2.5,-.4,1.42],[4.2,.4,2.15]])
    waypoints+=geometry.uniform(-1.,1.,waypoints.shape)*[.3,.35,.15]
    original_duration=np.array([1.2,.36,1.04])*geometry.uniform(.94,1.06,3)
    np.testing.assert_allclose(waypoints[:3],old.true_launches[:,:3],atol=1e-12)
    np.testing.assert_allclose(original_duration[:2],np.diff(old.true_contact_times),atol=1e-12)
    durations=original_duration.copy()
    durations[0]+=np.rint((scale-1)*durations[0]*5)/5
    durations[2]*=scale
    times_hit=np.r_[0.,np.cumsum(durations)]
    ids=np.arange(1,int(np.floor(times_hit[-1]*25))+1)
    t=ids/25
    owner=np.searchsorted(times_hit[1:3],t,side="right")
    innovations=pixel.normal(size=(len(old.score_time),2))
    z=np.empty((len(t),2))
    states=np.empty((len(t),6))
    launches=[]
    geometry_audit=[]
    for j,(start,end,dt,k) in enumerate(zip(waypoints,waypoints[1:],durations,old.true_drag)):
        if j==1 or scale==1.:
            state=old.true_launches[j]
        else:
            def miss(v):
                return reference_motion(np.r_[start,v],dt,k)(dt)[:3]-end
            guess=(end-start)/dt+[0.,0.,.5*GRAVITY*dt]
            opt=root(miss,guess)
            if not opt.success or np.linalg.norm(opt.fun)>1e-6:
                raise RuntimeError("Wing endpoint shooting failed")
            state=np.r_[start,opt.x]
        solution=reference_motion(state,dt,k)
        this=np.flatnonzero(owner==j)
        previous=np.flatnonzero(old.owner==j)
        states[this]=solution(t[this]-times_hit[j]).T
        if j==1:
            np.testing.assert_allclose(states[this],old.true_states[previous],atol=3e-9)
            states[this]=old.true_states[previous]
        overlap=min(len(this),len(previous))
        z[this[:overlap]]=innovations[previous[:overlap]]
        extra=np.random.default_rng([seed,782303,j])
        z[this[overlap:]]=extra.normal(size=(len(this)-overlap,2))
        grid=solution(np.linspace(0.,dt,401)).T
        crossing=solution(brentq(lambda time:solution(time)[0],0.,dt))
        clearance=float(crossing[2]-net_height(crossing[1]))
        if j<2 and (clearance<0 or abs(crossing[1])>DOUBLES_HALF_WIDTH or grid[:,2].min()<0):
            raise ValueError("The generated ordinary return violates a physical fact")
        geometry_audit.append(dict(duration_s=dt,apex_m=float(grid[:,2].max()),launch_speed_m_s=float(np.linalg.norm(state[3:])),
            minimum_height_m=float(grid[:,2].min()),endpoint_miss_m=float(np.linalg.norm(solution(dt)[:3]-end)),
            net_clearance_m=clearance))
        launches.append(state)
    sigma=np.full(len(t),2.5)
    if seed%2:
        sigma[owner!=1]=.8
    true_camera=old.true_camera if view=="fuzhou" else virtual_camera()
    focal_ratio=old.camera.focal_px/old.true_camera.focal_px
    camera=old.camera if view=="fuzhou" else Camera(true_camera.image_size,true_camera.focal_px*focal_ratio,
                                                   true_camera.R,true_camera.t,true_camera.k1)
    uv=true_camera.project(states[:,:3])+sigma[:,None]*z
    visible=np.all((uv>=0)&(uv<camera.image_size),axis=1)
    mask=visible&(ids%5!=0)&(np.min(abs(t[:,None]-times_hit[None,1:3]),axis=1)>.026)
    stress.uniform(-.15,.15,3)
    stress.choice([-1.,1.])
    bias=stress.choice([-1.,1.],2)*stress.uniform([4.,7.],[8.,13.])
    if scenario=="combined":
        mask&=~((t>times_hit[1]+.06)&(t<times_hit[1]+.19))
        uv[mask&(owner==1)]+=bias
    visible=np.all((uv>=0)&(uv<camera.image_size),axis=1)
    mask&=visible
    middle=owner==1
    old_middle=old.owner==1
    if view=="fuzhou":
        np.testing.assert_allclose(uv[middle],old.observations.uv[old_middle],rtol=0.,atol=1e-9)
        np.testing.assert_array_equal(mask[middle],old.fit_mask[old_middle])
        uv[middle]=old.observations.uv[old_middle]
    contacts=[]
    for j,event in enumerate(old.observations.contacts):
        delta=times_hit[j]-old.true_contact_times[j]
        contacts.append(replace(event,time_s=event.time_s+delta,earliest_s=event.earliest_s+delta,latest_s=event.latest_s+delta))
    feet=[]
    for pos in waypoints[:3]:
        angle=player.uniform(-np.pi,np.pi)
        reach=player.uniform(.25,1.1)*np.array([np.cos(angle),np.sin(angle)])
        jump=player.uniform(.12,.32) if player.random()<.35 else 0.
        foot_uv=true_camera.project(np.r_[pos[:2]-reach,jump])+player.normal(0.,3.,2)
        origin,d=camera.rays(foot_uv)
        feet.append((origin-origin[2]/d[2]*d)[:2] if np.all((foot_uv>=0)&(foot_uv<camera.image_size)) else np.full(2,np.nan))
    if view=="fuzhou":
        np.testing.assert_allclose(feet,old.observations.feet_xy_m,atol=1e-9)
    obs=replace(old.observations,times_s=t,uv=uv,contacts=contacts,feet_xy_m=np.array(feet),covariance_px2=sigma[:,None,None]**2*np.eye(2))
    case=replace(old,camera=camera,true_camera=true_camera,observations=obs,score_time=t,fit_mask=mask,owner=owner,true_states=states,
                 true_contact_times=times_hit[:3],true_launches=np.array(launches))
    if scale==1. and view=="fuzhou":
        np.testing.assert_allclose(case.observations.uv,old.observations.uv,rtol=0.,atol=1e-7)
        np.testing.assert_array_equal(case.fit_mask,old.fit_mask)
        # Use precisely the historical likelihood and initialization, bit for bit.
        case=old
    for j,g in enumerate(geometry_audit):
        take=owner==j
        train=t[take&mask]
        g.update(native=int(take.sum()),in_image=int(np.count_nonzero(take&visible)),training=len(train),
            out_of_frame=int(np.count_nonzero(take&~visible)),observation_span_s=float(np.ptp(train)) if len(train)>1 else 0.,
            largest_gap_including_ends_s=float(np.diff(np.r_[times_hit[j],train,times_hit[j+1]]).max()),
            training_before_apex=int(np.sum(train<t[take][np.argmax(states[take,2])])))
    return case,durations,geometry_audit
