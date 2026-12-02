"""Change only drag/calibration supplied to the estimator on the very same combined-pressure pixels."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from badminton.depth2_rally import _foot_model,_solve,_support_between_neighbours
from badminton.depth6_wings import wing_case
from badminton.flight import DEFAULT_DRAG
from badminton.rally import fit_rally
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator,read
from scripts.depth6_wings import CFG,OUT,measurement


def recalibrate_feet(obs,source,destination):
    out=obs.feet_xy_m.copy()
    for j,xy in enumerate(out):
        if np.isfinite(xy).all():
            pixel=source.project(np.r_[xy,0.])
            origin,d=destination.rays(pixel)
            out[j]=(origin-origin[2]/d[2]*d)[:2]
    return replace(obs,feet_xy_m=out)


def known_drag_fit(camera,obs,mask,method,k):
    feet=None
    if method=="feet_posture_white":
        obs,feet=_foot_model(camera,obs)
        obs=replace(obs,covariance_px2=obs.covariance_px2+1.5**2*np.eye(2))
    def solve(p,budget):
        conventional=p.unpack
        def measured(x):
            tau,v,_=conventional(x)
            return tau,v,k
        # Preserve the native initializer (including its single old drag center)
        # and all residuals. Only flight dynamics for the three known drags differ.
        p.unpack=measured
        if method=="baseline":
            return least_squares(lambda x:p.evaluate(x,False)[0],p.x0,jac=lambda x:p.evaluate(x,True)[1],
                                 bounds=(p.low,p.high),x_scale=p.scale,max_nfev=budget,ftol=1e-7,xtol=1e-7,gtol=1e-6)
        return _solve(p,budget,bias_scale=4.,choose=True,time_fraction=0.,average=True,drag_sigma=None,
                      floor=0.,posture=True,replace_foot=False,land_prior=False)
    fit=fit_rally(camera,obs,mask,robust=method=="baseline",fixed_k=DEFAULT_DRAG,use_terminal=False,
                  constrained_solver=solve,contact_evidence=feet)
    return fit if method=="baseline" else _support_between_neighbours(camera,obs,mask,fit)


def run(job):
    seed,view=job
    rows=[]
    with threadpool_limits(limits=1):
        for scale in read(CFG)["wing_scales"]:
            c,_,_=wing_case(seed,"combined",scale,view)
            mid=c.owner==1
            ray=c.true_states[:,:3]-c.true_camera.center
            ray/=np.linalg.norm(ray,axis=1)[:,None]
            fitted={}
            for tag,camera_known,drag_known in (("ordinary",False,False),("camera",True,False),
                                                 ("drag",False,True),("camera_drag",True,True)):
                camera=c.true_camera if camera_known else c.camera
                obs=recalibrate_feet(c.observations,c.camera,camera) if camera_known else c.observations
                for method in ("baseline","feet_posture_white"):
                    fit=known_drag_fit(camera,obs,c.fit_mask,method,c.true_drag.copy()) if drag_known else fit_estimator(
                        method,replace(c,camera=camera,observations=obs))
                    p=fit.predict(c.score_time)[0]
                    fitted[tag,method]=p-c.true_states[:,:3]
            common=np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in fitted.values()])
            for (tag,m),delta in fitted.items():
                a=np.sum(delta[mid]**2,axis=1)
                b=np.sum(delta[mid]*ray[mid],axis=1)**2
                rows.append(dict(seed=seed,view=view,scale=scale,method=m,model=tag,all=measurement(delta,ray,np.ones(len(mid),bool)),
                    short=measurement(delta,ray,mid),common_all=measurement(delta,ray,common),
                    common_short=measurement(delta,ray,mid&common),short_xyz_and_los_squared=[
                    [float(x),float(y)] if np.isfinite(x) else None for x,y in zip(a,b)]))
    print(seed,view,flush=True)
    return rows


def main():
    cfg=read(CFG)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[r for block in pool.map(run,[(seed,v) for seed in cfg["development_seeds"] for v in cfg["views"]]) for r in block]
    OUT.mkdir(exist_ok=True,parents=True)
    write_json(OUT/"model-oracle.json",rows)


if __name__=="__main__":
    main()
