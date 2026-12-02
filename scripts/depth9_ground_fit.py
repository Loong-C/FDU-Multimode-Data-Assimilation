"""Matched-data ablation of an automatic RGB impact point, with no double counting."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT
from badminton.depth2_broadcast_ground import ground_solver
from badminton.depth2_broadcast_pose import BodyContact
from badminton.rally import fit_rally
from badminton.reconstruct import write_json
from badminton.reconstruct_rally import from_bundle, finite_values
from scripts.depth2_broadcast import inputs_for_score
from scripts.depth2_broadcast_features import CFG, OUT as OLD, source
from scripts.depth2_evaluate import read, source_digest
from scripts.stage7a_real_net import crossing


CONFIG = ROOT/"configs/depth9/ground-fit.json"
OUT = ROOT/"results/depth9/ground-fit"


def work(job):
    method, pattern, offset = job
    cfg = read(CONFIG)
    tag = cfg["tag"]
    auto, _, _, _ = source(tag)
    feature = read(OLD/"features"/f"{tag}.json")
    anchor = read(OUT/"anchor-input.json")["anchor"]
    assert feature["terminal"]["kind"] == "ground" and anchor["kind"] == "first_ground_impact"
    times = np.array(auto["times_s"])
    uv = np.array(auto["uv"], float)
    mask = np.array(auto["fit_mask"], bool)&np.array(auto["view_mask"], bool)
    if method != "full_pixels":
        mask[np.array(anchor["fit_frames_to_remove"], int)] = False
        assert not mask[np.array(anchor["source_frames"], int)].any()
    affected = mask.copy()
    if pattern == "short_translation":
        hits = np.array([r["time_s"] for r in feature["contacts"]])
        eligible = [(hits[j+1]-hits[j], j) for j in range(1, len(hits)-1)
                    if np.sum(mask&(times >= hits[j])&(times < hits[j+1])) >= 3]
        _, j = min(eligible)
        affected &= (times >= hits[j])&(times < hits[j+1])
    uv[affected] += offset
    bundle = dict(camera=auto["camera"], times_s=times, uv=uv, fit_mask=mask,
        contacts=feature["contacts"], feet_xy_m=[r["foot_xy"] or [None, None] for r in feature["rows"]],
        terminal=feature["terminal"], source="Depth9 automatic impact ablation, unchanged manual windows")
    camera, observed, mask = from_bundle(bundle)
    body = BodyContact(camera, feature["rows"], "forearm_tip", CFG)
    with threadpool_limits(limits=1):
        fit = fit_rally(camera, observed, mask, fixed_k=CFG["fit"]["fixed_drag"],
            max_nfev=CFG["fit"]["max_nfev"], contact_evidence=body,
            constrained_solver=ground_solver(anchor) if method == "automatic_impact_anchor" else None)
        positions, statuses = fit.predict(times)
    available = np.isfinite(positions).all(axis=1)
    reference, _ = inputs_for_score(tag, feature)
    active = (times >= feature["contacts"][0]["time_s"]-1e-7)&(times <= feature["terminal"]["time_s"]+1e-7)
    panel = active&(np.arange(len(times))%4 == 2)&np.isfinite(reference).all(axis=1)
    used = panel&available
    assert not np.any(panel&fit.fit_mask)
    difference = camera.project(positions[used])-reference[used]
    net = [crossing(fit.launches[j], fit.k[j], dt) if fit.segment_status[j] == "ok" else dict(status="unavailable")
        for j, dt in enumerate(np.diff(fit.contact_times_s))]
    result = dict(tag=tag, method=method, pattern=pattern, offset_px=offset, camera=auto["camera"],
        source="automatic RGB impact within reviewed ground event" if method == "automatic_impact_anchor" else "control",
        video_sha256=feature["video_sha256"], contacts=feature["contacts"], reviewed_terminal=feature["terminal"],
        times_s=times.tolist(), position_m=finite_values(positions), launches=finite_values(fit.launches),
        k_m_inv=fit.k.tolist(), contact_times_s=fit.contact_times_s.tolist(), frame_status=statuses.tolist(),
        segment_status=fit.segment_status, terminal_kind=fit.terminal_kind, terminal_time_s=fit.terminal_time_s,
        nfev=int(fit.nfev), optimizer_message=fit.optimizer_message, net=net,
        source_available=int(np.sum(active&available)), source_planned=int(active.sum()),
        heldout_available=int(used.sum()), heldout_planned=int(panel.sum()), heldout_sse=float(np.sum(difference**2)),
        heldout_frames=np.flatnonzero(used).tolist(), training_frames=np.flatnonzero(fit.fit_mask).tolist(),
        removed_source_frames=anchor["fit_frames_to_remove"] if method != "full_pixels" else [],
        automatic_anchor=anchor if method == "automatic_impact_anchor" else None)
    print(method, pattern, offset, "heldout", result["heldout_available"], np.sqrt(result["heldout_sse"]/max(1, used.sum())), flush=True)
    return result


def main():
    cfg = read(CONFIG)
    OUT.mkdir(parents=True, exist_ok=True)
    anchor_source = ROOT/cfg["anchor_source"]
    write_json(OUT/"anchor-input.json", dict(anchor=read(anchor_source)["variants"][0]["anchor"],
        original_source=cfg["anchor_source"], original_source_sha256=source_digest(anchor_source)))
    jobs = [(method, "original", [0., 0.]) for method in cfg["methods"]]
    jobs += [(method, pattern, [float(sign*amp if axis == 0 else 0), float(sign*amp if axis == 1 else 0)])
        for method in cfg["methods"] for pattern in cfg["challenge_patterns"] for amp in cfg["challenge_amplitudes_px"]
        for sign in (-1, 1) for axis in (0, 1)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(work, jobs))
    for row in rows:
        if row["pattern"] == "original":
            write_json(OUT/(row["tag"]+"-"+row["method"]+".json"), row)
    files = ["configs/depth9/ground-fit.json", "scripts/depth9_ground_fit.py", "results/depth9/ground-fit/anchor-input.json",
             "badminton/depth2_broadcast_ground.py", "badminton/rally.py", "badminton/depth2_broadcast_pose.py"]
    write_json(OUT/"runs.json", dict(config=cfg, rows=rows, source_hashes={s:source_digest(ROOT/s) for s in files}))


if __name__ == "__main__":
    main()
