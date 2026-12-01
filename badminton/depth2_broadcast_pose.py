"""Alternative real image contact observations, conditional on foot association and manual clocks."""
import numpy as np


class BodyContact:
    def __init__(self, camera, rows, mode, config):
        self.groups={}
        self.mode=mode
        self.cfg=cfg=config["pose"]
        self.mix=mix=config["mixture"]
        for j,row in enumerate(rows):
            if not row["wrists"] or row["foot_xy"] is None:
                continue
            axis=np.r_[np.array(row["foot_xy"])-camera.center[:2],0.]
            axis/=np.linalg.norm(axis)
            depth,transverse=cfg["body_depth_radius_m"],cfg["body_transverse_radius_m"]
            if mode in ("forearm_tip","moving_shaft"):
                depth,transverse=cfg["tip_depth_radius_m"],cfg["tip_transverse_radius_m"]
            elif mode=="swing_mixture":
                depth,transverse=mix["depth_sd_m"],mix["transverse_sd_m"]
            transform=np.eye(3)/transverse+np.outer(axis,axis)*(1/depth-1/transverse)
            # Priors use original detector training coordinates only for association.
            # The shuttle proxy is never an extra independent residual.
            uv=row["refined_uv"] or row["ball_proxy_uv"]
            frame=row["refined_frame"] if row["refined_frame"] is not None else row["frame"]
            centres,weights=[],[]
            for w in row["wrists"]:
                centre=np.array(w["xyz"])+cfg["relative_depth_weight"]*np.array(w["wrist_shift"])
                if mode in ("forearm_tip","moving_shaft","swing_mixture") and w["elbow_visible"]>=config["features"]["landmark_score"]:
                    elbow=np.array(w["elbow_xyz"])+cfg["relative_depth_weight"]*np.array(w["elbow_shift"])
                    arm=centre-elbow
                    length=np.linalg.norm(arm)
                    if .12<length<.55:
                        centre=centre+arm*(cfg["tip_offset_m"]/length)
                if mode=="moving_shaft" and w["shaft"] is not None:
                    tip=np.array(w["shaft"]["tip_xyz"])+cfg["relative_depth_weight"]*np.array(w["wrist_shift"])
                    centre+=(tip-centre)*config["shaft"]["shift_weight"]*w["shaft"]["score"]
                centres.append(centre)
                weight=w["visibility"]*np.exp(-.5*((w["frame"]-frame)/mix["frame_sd"])**2)
                if uv is not None:
                    px_per_m=camera.focal_px/(camera.R[2]@centre+camera.t[2])
                    gap=np.linalg.norm(camera.project(centre)-uv)/px_per_m
                    weight*=max(.02,np.exp(-.5*(gap/mix["swing_pixel_weight_scale_m"])**2))
                weights.append(weight)
            self.groups[j]=(np.array(centres),transform,np.array(weights)/sum(weights))

    def __call__(self,positions):
        ids,values,grads=[],[],[]
        for j,(centres,transform,weight) in self.groups.items():
            d=(positions[j]-centres)@transform
            squared=np.sum(d*d,axis=1)
            if self.mode=="swing_mixture":
                # A bounded loss preserves the shuttle-only fit when all candidate hands disagree.
                e=self.mix["contamination"]
                evidence=(1-e)*weight*np.exp(-.5*squared)
                p=e+evidence.sum()
                value=np.sqrt(max(0.,-2*np.log(p)))
                grad=(evidence@d)@transform/(p*value) if value>1e-9 else np.zeros(3)
            else:
                i=np.argmin(squared)
                r=np.sqrt(squared[i])
                value=max(0.,r-1)/self.cfg["outer_slack"]
                grad=d[i]@transform/(r*self.cfg["outer_slack"]) if r>1 else np.zeros(3)
            ids.append(j)
            values.append(value)
            grads.append(grad)
        return np.array(ids,int),np.array(values),np.array(grads).reshape(-1,3)

    def widths(self,camera,rows):
        # A common geometric diagnostic, not a probability interval. Two mixture
        # SDs define its reporting envelope; no contact is rejected for missing it.
        depth=np.arange(.005,80.,.01)
        records=[]
        for j,row in enumerate(rows):
            rec={}
            if j in self.groups:
                centres,transform,_=self.groups[j]
                for label in ("ball_proxy_uv","refined_uv"):
                    uv=row[label]
                    if uv is None:
                        continue
                    c,ray=camera.rays(uv)
                    pts=c+depth[:,None]*ray
                    foot=np.linalg.norm(pts[:,:2]-row["foot_xy"],axis=1)<=2.
                    length=np.linalg.norm((pts[:,None]-centres)@transform,axis=2).min(axis=1)
                    allowed=foot & (length<=(2 if self.mode=="swing_mixture" else 1))
                    rec[label]=dict(foot_m=.01*int(foot.sum()),person_m=.01*int(allowed.sum()))
            records.append(rec)
        return records
