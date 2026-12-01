"""Audit actual nonlinear passage margins on the archived 2.761 m conditional example."""
import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from badminton.court import DOUBLES_HALF_WIDTH,net_height
from badminton.depth2_cases import reference_motion
from badminton.depth3_rally import fit_depth3_rally
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read
from scripts.depth4_landing import ROOT,extend,inputs
from scripts.depth5_landing_diagnose import OUT


def main():
    e=extend(87001,"manual_clean")
    c=e.case
    sources=read(ROOT/"results/depth4/pixel-audit/directions.json")
    cases=[("nominal",0,None)]
    cases.extend((r["method"],sgn,np.array(r["direction"])) for r in sources
                 if r["seed"]==87001 and r["status"]=="ok" for sgn in (-1,1))
    rows=[]
    with threadpool_limits(limits=1):
        for src,sgn,d in cases:
            obs,mask,_=inputs(e,"crop_open",d,sgn)
            est=fit_depth3_rally(c.camera,obs,mask,method="passage_conditional",confirmed_crossings=(0,1))
            pred=est.predict(c.score_time)[0]
            if not np.isfinite(pred).all():
                raise RuntimeError("Conditional result changed its support")
            if not sgn:
                nominal=pred
            crossings=[]
            for j in (0,1):
                length=est.contact_times_s[j+1]-est.contact_times_s[j]
                sol=reference_motion(est.launches[j],length,est.k[j])
                begin,end=sol(0),sol(length)
                side=np.sign(obs.feet_xy_m[j,0]-obs.feet_xy_m[j+1,0])
                sides=bool(side*begin[0]>0 and -side*end[0]>0)
                if begin[0]*end[0]<=0:
                    t=brentq(lambda dt:sol(dt)[0],0.,length)
                    xy=sol(t)
                    inside=bool(abs(xy[1])<=DOUBLES_HALF_WIDTH)
                    clearance=float(xy[2]-net_height(np.clip(xy[1],-DOUBLES_HALF_WIDTH,DOUBLES_HALF_WIDTH)))
                else:
                    inside=False
                    clearance=None
                crossings.append(dict(stroke=j+1,sides_correct=sides,inside_posts=inside,clearance_m=clearance,
                    confirmed_passage_satisfied=bool(sides and inside and clearance is not None and clearance>=0)))
            rows.append(dict(seed=87001,source=src,sign=sgn,common=len(pred),
                path_change_rms_m=float(np.linalg.norm(pred-nominal)/np.sqrt(len(pred))),crossings=crossings))
    OUT.mkdir(exist_ok=True,parents=True)
    write_json(OUT/"passage-interpretation.json",dict(
        method="depth3 local Laplace conditional mean under LINEARIZED passage inequalities",
        audit="Evaluate the final nonlinear path independently with DOP853, bracketing the true net-plane passage",
        examples=rows))
    for r in rows:
        print(r["source"],r["sign"],r["path_change_rms_m"],r["crossings"])


if __name__=="__main__":
    main()
