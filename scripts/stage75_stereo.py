"""NYCU 004–009 pre-cut single flights: test spurious internal contacts and metric accuracy."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from badminton.joint_events import infer_events
from badminton.posterior import flight_states
from badminton.reconstruct import ROOT, write_json
from badminton.reconstruct_rally import finite_values
from badminton.video_hits import detect_hits

# Earlier NYCU ingestion scripts use sibling imports.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage65_nycu import RAW, reference, stream


TRIALS = [f"{i:03d}" for i in range(4,10)]
METHODS = ["frozen_fixed", "visual", "extra_proposals"]


def nomination(tag, t, radius):
    return dict(id=tag, time_s=float(t), earliest_s=float(t-radius), latest_s=float(t+radius),
                source=tag, confidence=0., side=None, feet_xy_m=[None,None], sources=["measurement"],
                baseline=False, audio_confidence=0.)


def fit_left(path, archived):
    camera, _, t, seen, native = stream(path,"L")
    pixels = np.full_like(native, np.nan)
    pixels[seen] = camera.rectify(native[seen])
    bundle = dict(times_s=t.tolist(), uv=finite_values(pixels), camera=camera.ideal.to_dict(),
                  source="published left camera labels, rectified; truncated measurement window",
                  fit_mask=[True]*len(t))
    _, visual = detect_hits(t, pixels, np.full((len(t),2,2),np.nan), np.zeros((len(t),2)),
                            camera.ideal, return_pool=True)
    # Origin labels the measurement clock, never an observed racket contact.
    origin = nomination("measurement_origin",t[0],0.)
    pool = [origin]+[c for c in visual if c["time_s"] > .04]
    extra = list(pool)
    for when in np.arange(.20,t[-1]-.10,.20):
        if all(abs(c["time_s"]-when) > .04 for c in extra):
            extra.append(nomination("uniform_challenge",when,.035))
    outputs = {}
    assert archived["status"] == "ok" and archived["k_m_inv"] == .217
    xyz = flight_states(archived["theta"],t,.217)[:, :3]
    outputs["frozen_fixed"] = dict(position_m=finite_values(xyz), selected=[], extra_contacts=0,
                                   origin_retained=True, status="known pre-cut measurement segment")
    for method, candidates in zip(METHODS[1:],(pool,extra)):
        candidates = sorted(candidates,key=lambda c:c["time_s"])
        fit = infer_events(bundle,candidates,geometry=False,terminal=False)
        chosen = [candidates[i] for i in fit["selected_indices"]]
        outputs[method] = dict(position_m=fit["position_m"], selected=fit["contact_times_s"],
                               candidate_sources=[c["source"] for c in candidates],
                               candidate_times_s=[c["time_s"] for c in candidates], selected_indices=fit["selected_indices"],
                               origin_retained=any(c["id"]=="measurement_origin" for c in chosen),
                               extra_contacts=sum(c["id"]!="measurement_origin" for c in chosen),
                               status=fit["conditional_reliability"])
    return outputs


def metric(errors, expected, common):
    valid = np.isfinite(errors).all(axis=1)
    def score(mask):
        n = int(mask.sum())
        sse = float(np.square(errors[mask]).sum())
        return dict(n=n, sse=sse, rmse=float(np.sqrt(sse/n)) if n else None)
    return dict(target=int(expected.sum()), available=score(valid & expected), common=score(common & expected))


def main():
    raw = RAW/"vicon_dataset"
    fixed = json.loads((ROOT/"results/stage65/nycu/blind-fits.json").read_text())
    fits = {trial:fit_left(raw/trial,fixed[trial]["fixed_robust"]) for trial in TRIALS}
    def digest(value):
        return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    sealed = digest(fits)
    config = json.loads((ROOT/"configs/stage65/nycu.json").read_text())
    rows = {}
    for trial in TRIALS:
        clock, ref, right, seen, uv, exclusions = reference(raw/trial,config)
        errors, scopes = {}, {}
        for method in METHODS:
            xyz = np.asarray(fits[trial][method]["position_m"],float)
            assert len(xyz)==len(clock)
            valid = np.isfinite(xyz).all(axis=1) & (xyz@right.R[2]+right.t[2]>0)
            residual = np.full_like(uv, np.nan)
            if valid.any():
                residual[valid] = right.project(xyz[valid])-uv[valid]
            errors[method] = dict(right=residual, xyz=xyz-ref)
        for name, expected in (("right",seen),("xyz",np.isfinite(ref).all(axis=1))):
            common = np.logical_and.reduce([np.isfinite(err[name]).all(axis=1) for err in errors.values()])
            scopes[name] = {m:metric(errors[m][name],expected,common) for m in METHODS}
        rows[trial] = dict(metrics=scopes, reference_exclusions=exclusions)
    assert sealed == digest(fits)
    pooled = {}
    for m in METHODS:
        totals = dict(internal_spurious=sum(fits[t][m]["extra_contacts"] for t in TRIALS),
                      origin_retained=sum(fits[t][m]["origin_retained"] for t in TRIALS))
        for scope in ("right","xyz"):
            rr = [r["metrics"][scope][m] for r in rows.values()]
            vals = dict(target=sum(r["target"] for r in rr))
            for group in ("available","common"):
                n = sum(r[group]["n"] for r in rr)
                sse = sum(r[group]["sse"] for r in rr)
                vals[group] = dict(n=n,sse=sse,rmse=float(np.sqrt(sse/n)) if n else None)
            totals[scope] = vals
        pooled[m] = totals
    write_json(ROOT/"results/stage75/stereo.json",dict(trials=TRIALS,
        protocol="Six pre-cut independent single flights (first six Stage 7A diagnostic IDs). Use all author-labelled rectified left pixels and the authors' calibrated left camera. No right camera, stereo points, physical launch times, players or outcomes enter event search. Clock zero is a measurement-window origin, not an annotated strike. Extra_proposals adds uninformative interior nominations spaced .20 s if no visual nomination within .04 s. A selected interior event is a spurious split under the dataset single-flight protocol. No rally continuity between trials. Fixed drag .217 throughout.",
        reference="Published synchronized native-clock right labels and both camera calibrations. Native right pixels are independent of left fitting; ray-midpoint reference shares left labels. Same 2-degree parallax and 6px consistency gates as Stage 6.5. Dataset has appeared in prior work. Laboratory diagnostic using supplied centres/calibration, not a new raw-video broadcast test.",
        fit_sha256_before_right=sealed, left_fits=fits, scores=rows, pooled=pooled))
    print(json.dumps(pooled,indent=2))


if __name__ == "__main__":
    main()
