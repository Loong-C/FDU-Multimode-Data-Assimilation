"""Fixed-RGB sensitivity of the three early guide pixels under the 0.48 s dropout."""
import numpy as np

from badminton.camera import Camera
from badminton.depth9_ground_dropout import associate, fit_associations, hide_tail
from badminton.reconstruct import write_json
from scripts.depth2_broadcast_features import source, OUT as OLD
from scripts.depth2_evaluate import read, source_digest
from scripts.depth9_ground_dropout import CONFIG, OUT, ROOT


def main():
    config = read(CONFIG)
    tag = config["tag"]
    automatic, _, _, _ = source(tag)
    features = read(OLD/"features"/(tag+".json"))
    times = np.asarray(automatic["times_s"])
    training = np.asarray(automatic["fit_mask"],bool) & np.asarray(automatic["view_mask"],bool)
    uv, mask, hidden = hide_tail(times, automatic["uv"], training, features["terminal"], .48)
    cache = read(OUT/(tag+"-RGB-candidates.json"))
    pixel = read(ROOT/config["pixel_extraction_parent"])
    impact = {**pixel, **read(ROOT/config["impact_parent"])}
    camera = Camera.from_dict(automatic["camera"])
    baseline = associate(cache["rows"],times,uv,mask,features["contacts"][-1],features["terminal"],config)
    shifts = [[0.,0.]] + [[float(sign*size) if axis == j else 0. for j in range(2)]
        for axis in range(2) for size in (1,2,3) for sign in (-1,1)]
    rows = []
    nominal_points = None
    for shift in shifts:
        changed = uv.copy()
        changed[baseline["seed_frames"]] += shift
        assert not np.isfinite(changed[hidden]).any()
        linked = associate(cache["rows"],times,changed,mask,features["contacts"][-1],features["terminal"],config)
        result = fit_associations(linked,times,features["terminal"],camera,impact,config)
        points = [dict(frame=p["frame"],uv=p["uv"]) for p in result.get("selected",[])
                  if p["time_s"] < features["terminal"]["time_s"]-features["terminal"]["sigma_s"] and hidden[p["frame"]]]
        if nominal_points is None:
            nominal_points = points
        rows.append(dict(guide_shift_px=shift, seed_frames=linked["seed_frames"], status=result["status"],
            restored_preimpact_pixels=points, identical_to_nominal=points==nominal_points,
            anchor_uv=result["anchor"]["uv"] if result["anchor"] else None))
    write_json(OUT/"guide-sensitivity.json",dict(duration_s=.48,rows=rows,
        success_count=sum(r["status"]=="accepted" for r in rows),
        identical_recovered_pixels_count=sum(r["identical_to_nominal"] for r in rows),
        interpretation="Three visible early guides are shifted together by +/-1/2/3 px on each axis. The RGB images/candidates, manual windows and camera are fixed. Invariance is local guide/association robustness, not an upper bound on actual RGB localization error or a 3D accuracy claim.",
        source_hashes={p:source_digest(ROOT/p) for p in ["scripts/depth9_ground_dropout_guides.py",
            "badminton/depth9_ground_dropout.py", "results/depth9/ground-dropout/fuzhou_3_02_00-RGB-candidates.json"]}))
    print("guide perturbations",len(rows),"accepted",sum(r["status"]=="accepted" for r in rows),
          "identical recovery",sum(r["identical_to_nominal"] for r in rows))


if __name__ == "__main__":
    main()
