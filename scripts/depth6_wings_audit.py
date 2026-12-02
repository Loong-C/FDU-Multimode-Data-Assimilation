"""Check input pairing, the camera/drag oracle interface, and recomputed full-estimator pixel probes."""
import hashlib

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth6_wings import wing_case
from badminton.flight import DEFAULT_DRAG
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator,read
from scripts.depth6_wings import OUT,CFG,sensor_change
from scripts.depth6_wings_model_oracle import known_drag_fit,recalibrate_feet


def main():
    schedule=read(CFG)
    records=[]
    oracle=[]
    disk=[]
    with threadpool_limits(limits=1):
        for seed in schedule["development_seeds"]:
            for v in schedule["views"]:
                for sc in schedule["scenarios"]:
                    compact=[]
                    for a in schedule["wing_scales"]:
                        c,_,geo=wing_case(seed,sc,a,v)
                        mid=c.owner==1
                        uv=c.observations.uv
                        if np.any(uv[c.fit_mask]<0) or np.any(uv[c.fit_mask]>=c.camera.image_size):
                            raise AssertionError("Out-of-sensor center used")
                        if max(g["endpoint_miss_m"] for g in geo)>1e-6:
                            raise AssertionError("Contact point changed")
                        compact.append((c.observations.uv[mid],c.fit_mask[mid],c.true_states[mid],
                                        c.score_time[mid]-c.true_contact_times[1],c.observations.feet_xy_m))
                        if seed==87001 and a==2 and sc=="combined":
                            known=recalibrate_feet(c.observations,c.camera,c.true_camera)
                            q=c.camera.project(np.column_stack([c.observations.feet_xy_m,np.zeros(3)]))
                            q2=c.true_camera.project(np.column_stack([known.feet_xy_m,np.zeros(3)]))
                            for m in ("baseline","feet_posture_white"):
                                one=known_drag_fit(c.camera,c.observations,c.fit_mask,m,np.full(3,DEFAULT_DRAG))
                                two=fit_estimator(m,c)
                                p1=one.predict(c.score_time)[0]
                                p2=two.predict(c.score_time)[0]
                                np.testing.assert_allclose(p1,p2,rtol=0.,atol=1e-8,equal_nan=True)
                                oracle.append(dict(seed=seed,view=v,method=m,maximum_prediction_coordinate_error_m=float(np.nanmax(abs(p1-p2))),
                                    maximum_raw_foot_pixel_discrepancy_after_recalibration=float(abs(q-q2).max())))
                    values=[]
                    for i in range(len(compact[0])):
                        base=compact[0][i]
                        values.append(max(float(np.max(np.abs(x[i].astype(float)-base.astype(float)))) for x in compact))
                    if max(values)>1e-8:
                        raise AssertionError("Middle-flight schedule, estimated feet, or local pixel realization changed")
                    records.append(dict(seed=seed,view=v,scenario=sc,middle_pixels_max_delta_px=values[0],middle_mask_disagreement=values[1],
                        true_states_max_delta=values[2],time_since_middle_hit_max_delta_s=values[3],estimated_foot_max_delta_m=values[4]))
        for r in read(OUT/"full-direction/summary.json"):
            if r["status"]!="ok":
                continue
            c,_,_=wing_case(r["seed"],r["scenario"],r["scale"],r["view"])
            for row in r["records"]:
                ideal=np.array(row["direction"])*row["sign"]*3
                uv,n=sensor_change(c,ideal)
                use=c.fit_mask
                raw=float(np.max(np.linalg.norm((uv-c.observations.uv)[use],axis=1)))
                if raw>3+1e-10 or np.any(uv[use]<0) or np.any(uv[use]>=c.camera.image_size) or n!=row["clipped_centers"]:
                    raise AssertionError("Reapplied shift violates sensor or disk bound")
                disk.append(dict(scale=r["scale"],method=r["method"],aim=row["aim"],sign=row["sign"],
                                 clipped_centers=n,max_raw_delta_px=raw))
    write_json(OUT/"audit.json",dict(middle_invariant=records,oracle_interface=oracle,full_pixel_bounds=disk,
        matrix_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/"full-direction").glob("*.npz")}))


if __name__=="__main__":
    main()
