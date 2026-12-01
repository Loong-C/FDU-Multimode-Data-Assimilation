"""Test whether reciprocal starts remove the largest observed Bangkok one-pixel jump."""
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_broadcast_pose import BodyContact
from badminton.rally import fit_rally
from badminton.reconstruct_rally import from_bundle
from scripts.depth2_broadcast_features import CFG, OUT, read_json, source, write_json
from scripts.depth2_broadcast_stability import stroke_mask


def separation(first, second, times, active, camera):
    xyz, _ = first.predict(times)
    other, _ = second.predict(times)
    mask = active & np.isfinite(xyz).all(1) & np.isfinite(other).all(1)
    delta = xyz[mask] - other[mask]
    ray = xyz[mask] - camera.center
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    distance = np.linalg.norm(delta, axis=1)
    along = np.abs(np.sum(delta * ray, axis=1))
    return dict(n=int(mask.sum()), rms_m=float(np.sqrt(np.mean(distance**2))),
                p90_m=float(np.quantile(distance, .9)), max_m=float(distance.max()),
                ray_p90_m=float(np.quantile(along, .9)), ray_max_m=float(along.max()))


def main():
    rows = read_json(OUT / "stability-confirmation.json")["rows"]
    worst = max((r for r in rows if abs(r["signed_amplitude_px"]) == 1), key=lambda r: r["xyz_rms_m"])
    tag = worst["tag"]
    auto = source(tag)[0]
    feat = read_json(OUT / "features" / (tag+".json"))
    original = read_json(OUT / "fits" / (tag+"-forearm_tip.json"))
    t = np.asarray(auto["times_s"])
    tau = np.array([c["time_s"] for c in feat["contacts"]])
    active = (t >= tau[0]-1e-7) & (t <= feat["terminal"]["time_s"]+1e-7)
    uv = np.array(auto["uv"], float)
    mask = np.asarray(auto["fit_mask"], bool) & np.asarray(auto["view_mask"], bool)
    _, short = stroke_mask(t,tau,mask,uv,feat["left_censored"])
    use = mask & np.isfinite(uv).all(1)
    if worst["region"] == "short_flight":
        use &= short
    changed = uv.copy()
    changed[use,"uv".index(worst["axis"])] += worst["signed_amplitude_px"]
    data = {}
    for label, pixels in (("nominal",uv), ("perturbed",changed)):
        bundle = dict(camera=auto["camera"], times_s=t, uv=pixels, fit_mask=mask,
                      feet_xy_m=original["feet_xy_m"], contacts=feat["contacts"], terminal=feat["terminal"],
                      source="archived training points; reciprocal initialization sensitivity")
        camera, obs, valid = from_bundle(bundle)
        data[label] = (obs,valid)
    pose = BodyContact(camera,feat["rows"],"forearm_tip",CFG)
    fits = {}
    traces = []
    with threadpool_limits(limits=1):
        for label, start in (("nominal-cold",None), ("perturbed-cold",None),
                             ("nominal-cross","perturbed-cold"), ("perturbed-cross","nominal-cold"),
                             ("nominal-self","nominal-cold"), ("perturbed-self","perturbed-cold")):
            points = label.split("-")[0]
            obs, valid = data[points]
            fit = fit_rally(camera,obs,valid, fixed_k=CFG["fit"]["fixed_drag"],
                            max_nfev=CFG["fit"]["max_nfev"],contact_evidence=pose,
                            warm_start=fits[start] if start else None)
            fits[label] = fit
            traces.append(dict(label=label, initialization=start, points=points, cost=float(fit.cost),
                               nfev=int(fit.nfev), status=fit.segment_status, message=fit.optimizer_message))
    pairs = [("nominal-cold","perturbed-cold"), ("nominal-cross","nominal-self"),
             ("perturbed-cross","perturbed-self"), ("nominal-cross","perturbed-self"),
             ("nominal-self","perturbed-cross")]
    best = [min((s for s in fits if s.startswith(key)),key=lambda s: fits[s].cost) for key in ("nominal","perturbed")]
    pairs.append(tuple(best))
    comparisons = {a+" / "+b:separation(fits[a],fits[b],t,active,camera) for a,b in pairs}
    write_json(OUT/"reciprocal-starts.json",dict(challenge=worst, fits=traces,
                                               comparisons=comparisons, best_pair=best))
    print([(r["label"], round(r["cost"],4)) for r in traces], best, comparisons[best[0]+" / "+best[1]])


if __name__ == "__main__":
    main()
