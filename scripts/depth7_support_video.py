"""Read two development RGB landmark series; do not treat stationary shoes as true support."""
import json

import numpy as np

from badminton.camera import Camera
from badminton.depth7_ground_support import fit_support_height,floor_xy
from badminton.reconstruct import write_json
from scripts.depth7_ground_support import ROOT,DEST,CONFIG
from scripts.depth2_broadcast_features import source


def pixel(row,idx):
    joints=row.get("joints")
    return None if joints is None or joints[idx] is None else np.asarray(joints[idx])


def frame_measure(row):
    points=[pixel(row,i) for i in (0,1,6,7)]
    if any(p is None for p in points) or row.get("mask_xywh") is None:
        return None
    a,b,c,d=points
    return dict(shoulder_width=np.linalg.norm(a-b),torso_length=np.linalg.norm((a+b-c-d)/2),
                silhouette_height=row["mask_xywh"][3])


def same_shoe_still(frames,t,idx):
    if t<=0 or t>=len(frames)-1:
        return False
    series=[pixel(frames[i],idx) for i in (t-1,t,t+1)]
    if any(p is None for p in series):
        return False
    return np.linalg.norm(np.diff(series,axis=0),axis=1).max()<=.025*frames[t]["crop_width_px"]


def nearest(candidates,target):
    return min(candidates,key=lambda i:abs(i-target)) if candidates else None


def estimate_clip(clip,settings):
    obs,_,_,_=source(clip["tag"])
    camera=Camera.from_dict(obs["camera"])
    rows=[]
    for hit in clip["hits"]:
        if hit["left_censored_placeholder"]:
            continue
        f=hit["frame"]
        track=clip["frame_rows_far_near"][hit["side"]]
        center=track[f]
        ankles={}
        for name,idx in (("left_toe",14),("right_toe",15)):
            before=[i for i in hit["pre_still_frames"] if same_shoe_still(track,i,idx)]
            after=[i for i in hit["post_still_frames"] if same_shoe_still(track,i,idx)]
            pre,post=nearest(before,f-7),nearest(after,f+7)
            mid=pixel(center,idx)
            if pre is None or post is None or mid is None:
                continue
            packet=dict(ground_pixels=np.array([pixel(track[i],idx) for i in (pre,post)]),
                        offsets_s=(np.array([pre,post])-f)/clip["native_fps"],sd_px=3.,constant_motion=False)
            ankles[name]=dict(frames=[pre,f,post],**fit_support_height(camera,floor_xy(camera,mid),packet,settings))
        pre,post=nearest(hit["pre_still_frames"],f-7),nearest(hit["post_still_frames"],f+7)
        sizes={}
        resolution={}
        if pre is not None and post is not None and frame_measure(center) is not None:
            ordered=[track[pre],center,track[post]]
            dimensions=[frame_measure(r) for r in ordered]
            if all(d is not None for d in dimensions):
                rec=np.array([floor_xy(camera,r["detector_foot_px"]) for r in ordered])
                ground_depth=(np.c_[rec,np.zeros(3)]@camera.R[2]+camera.t[2])
                weights=np.array([post-f,f-pre])/(post-pre)
                for key,reference_height in (("shoulder_width",1.4),("torso_length",1.15),("silhouette_height",.88)):
                    measured=np.array([r[key] for r in dimensions])
                    z=ground_depth+reference_height*camera.R[2,2]
                    # Rigid, constant projected metric length is a strong diagnostic assumption.
                    # These three collinear image-size hypotheses share the same pose inference.
                    apparent_reference=weights@(measured[[0,2]]*z[[0,2]])
                    inferred_depth=apparent_reference/max(measured[1],1e-6)
                    sizes[key]=(z[1]-inferred_depth)*camera.center[2]/ground_depth[1]
                    z_if_air=z[1]-.22*ground_depth[1]/camera.center[2]
                    resolution[key]=abs(measured[1]*(z[1]/z_if_air-1))
        rows.append(dict(tag=clip["tag"],center=f,side=hit["side"],sizes_pre_post=[pre,post],shoes=ankles,
                         depth_from_constant_projected_body_length_m=sizes,
                         size_change_px_for_22cm_height_at_fixed_foot_ray=resolution))
    return rows


def main():
    bank=json.loads((ROOT/"results/depth7/player-cache/inventory.json").read_text())
    cfg=json.loads(CONFIG.read_text())
    rows=[r for clip in bank["clips"] for r in estimate_clip(clip,cfg["estimator"])]
    def sample(v):
        return dict(count=len(v),median=float(np.median(v)) if v else None,
                    p90=float(np.percentile(v,90)) if v else None)
    widths=[r for r in rows if len(r["depth_from_constant_projected_body_length_m"])==3]
    paired=[r for r in rows if len(r["shoes"])==2]
    vals=[abs(r["shoes"]["left_toe"]["estimate_m"]-r["shoes"]["right_toe"]["estimate_m"]) for r in paired]
    data=dict(total=len(rows),one_or_more_shoe_pairs=sum(bool(r["shoes"]) for r in rows),both_shoe_pairs=len(paired),
        left_right_elevation_disagreement_m=sample(vals),complete_body_scale=len(widths),
        body_scale_range_per_hit_m=sample([np.ptp(list(r["depth_from_constant_projected_body_length_m"].values())) for r in widths]),
        by_scale={k:dict(within_0_to_35cm=int(sum(0<=r["depth_from_constant_projected_body_length_m"][k]<=.35 for r in widths)),
            observed_signal_px_for_22cm=sample([r["size_change_px_for_22cm_height_at_fixed_foot_ray"][k] for r in widths]))
            for k in ("shoulder_width","torso_length","silhouette_height")},
        observations="Low image-motion only. No floor contact, metric body lengths, jump or 3D shuttle truth measured.",
        rows=rows)
    DEST.mkdir(exist_ok=True,parents=True)
    write_json(DEST/"real-support.json",data)


if __name__=="__main__":
    main()
