"""Neighbouring ground contacts constrain elevation along the current foot ray."""
import numpy as np


def floor_xy(camera, pixels):
    center,ray=camera.rays(np.asarray(pixels))
    return (center-center[2]*ray/ray[...,2,None])[...,:2]


def floor_jac(camera,pixel):
    h=.05
    return np.column_stack([(floor_xy(camera,pixel+h*d)-floor_xy(camera,pixel-h*d))/(2*h)
                            for d in np.eye(2)])


def fit_support_height(camera,foot,packet,settings):
    broad=settings["foot_height_bounds_m"]
    if packet is None:
        return dict(status="missing",interval_m=broad,estimate_m=None,sd_m=None,perpendicular_discrepancy_m=None)
    t=np.array(packet["offsets_s"])
    uv=np.asarray(packet["ground_pixels"])
    if not (t.shape==(2,) and t[0]<0<t[1] and uv.shape==(2,2)):
        raise ValueError("Need two fixed, bracketing ground measurements")
    w=np.array([t[1],-t[0]])/(t[1]-t[0])
    target=w@floor_xy(camera,uv)
    direction=(camera.center[:2]-foot)/camera.center[2]
    # Linearization around the measured hit proxy. The tiny angular noise of
    # the slope itself is ignored; (1-h/Cz) is conservatively set to one.
    hituv=camera.project(np.r_[foot,0.])
    J=floor_jac(camera,hituv)
    cov=settings["nominal_hit_foot_pixel_sd"]**2*J@J.T
    for weight,pixel in zip(w,uv):
        J=floor_jac(camera,pixel)
        cov+=(weight*packet["sd_px"])**2*J@J.T
    if not packet["constant_motion"]:
        drift=settings["horizontal_proxy_drift_sd_m"]**2 + (
            settings["acceleration_sd_m_s2"]*abs(t[0]*t[1])/2)**2
        cov+=np.eye(2)*drift
    prec_direction=np.linalg.solve(cov,direction)
    var=1/(direction@prec_direction)
    h=float(var*(prec_direction@(target-foot)))
    sd=float(np.sqrt(var))
    lo=max(broad[0],h-settings["interval_multiplier"]*sd)
    hi=min(broad[1],h+settings["interval_multiplier"]*sd)
    perp=float(np.linalg.norm(target-foot-direction*h))
    return dict(status="usable" if hi>=lo else "inconsistent",
                interval_m=[lo,hi] if hi>=lo else broad,estimate_m=h,sd_m=sd,
                perpendicular_discrepancy_m=perp)


def body_evidence(camera,feet,intervals,settings):
    # One contact-domain observation; the same two support pixels are not
    # also turned into an independent Gaussian prior on the contact position.
    foot_xy=np.asarray(feet)
    valid=np.flatnonzero(np.isfinite(foot_xy).all(axis=1))
    foot_xy=foot_xy[valid]
    direction=np.c_[(camera.center[:2]-foot_xy)/camera.center[2],np.ones(len(valid))]
    start=np.c_[foot_xy,np.full(len(valid),settings["shoulder_height_m"])]
    low,high=np.asarray(intervals)[valid].T
    def residual(points):
        diff=points[valid]-start
        stationary=(direction*diff).sum(axis=1)/(direction**2).sum(axis=1)
        lift=np.clip(stationary,low,high)
        offset=diff-lift[:,None]*direction
        dist=np.linalg.norm(offset,axis=1)
        excess=dist-settings["contact_reach_m"]
        scale=settings["soft_excess_sd_m"]
        grad=(excess>0)[:,None]*offset/(np.maximum(dist,1e-12)[:,None]*scale)
        return valid,np.maximum(0.,excess)/scale,grad
    return residual


def admissible_heights(contact,foot,camera,settings):
    """Exact intersection of a reach sphere with the shoulder segment in height units."""
    tangent=np.r_[(camera.center[:2]-foot)/camera.center[2],1.]
    displacement=contact-np.r_[foot,settings["shoulder_height_m"]]
    h=tangent@displacement/(tangent@tangent)
    remaining=settings["contact_reach_m"]**2 - np.sum((displacement-h*tangent)**2)
    if remaining<0:
        return None
    d=np.sqrt(remaining/(tangent@tangent))
    low,high=settings["foot_height_bounds_m"]
    lo,hi=max(low,h-d),min(high,h+d)
    return [float(lo),float(hi)] if hi>=lo else None
