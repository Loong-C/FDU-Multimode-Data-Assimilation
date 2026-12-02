"""Track RGB foreground after early seeding, without consulting hidden shuttle UV."""
from copy import deepcopy

import numpy as np

from .depth9_ground import ground_anchor, impact_fit


def hide_tail(times, uv, training, terminal, duration_s):
    """After the manual terminal minus duration, every original UV is unavailable.

    Post-terminal UV is always hidden, including at duration=0. No copy of the
    hidden values is returned to downstream association or fitting.
    """
    hidden = np.asarray(times) >= terminal["time_s"] - duration_s - 1e-9
    masked_uv = np.array(uv, float, copy=True)
    masked_uv[hidden] = np.nan
    masked_training = np.asarray(training, bool).copy()
    masked_training[hidden] = False
    return masked_uv, masked_training, hidden


def associate(rows, times, masked_uv, training, last_contact, terminal, config, shift=(0., 0.)):
    """Beam search with local constant velocity; permit a collision in its window.

    Only the first few available post-contact UV initialize the tracker. Later
    original UV, including still-visible ones, are deliberately never queried.
    Every subsequent location is a member of the independent RGB candidate set.
    """
    t = np.asarray(times)
    eligible = np.flatnonzero(np.asarray(training, bool) & np.isfinite(masked_uv).all(axis=1)
        & (t > last_contact["time_s"] + 1e-9) & (t < terminal["time_s"] - terminal["sigma_s"]))
    seeds = eligible[:config["seed_points"]]
    if len(seeds) < config["seed_points"]:
        return dict(status="rejected", reason="insufficient_unhidden_early_guide", seed_frames=seeds.tolist())
    if t[seeds[-1]] - t[seeds[0]] > config["seed_maximum_span_s"]:
        return dict(status="rejected", reason="early_guide_not_contiguous", seed_frames=seeds.tolist())
    seed = [(int(f), float(t[f]), (masked_uv[f]+shift).tolist()) for f in seeds]
    # Each beam keeps the seed history separate from selected RGB observations.
    beams = [dict(history=seed, selected=[], cost=0., skips=0)]
    for row in rows:
        if row["time_s"] <= seed[-1][1] or row["time_s"] > terminal["time_s"] + config["track_postterminal_s"]:
            continue
        choices = []
        for beam in beams:
            history = beam["history"]
            previous, latest = history[-2:]
            dt = row["time_s"] - latest[1]
            velocity = (np.asarray(latest[2])-previous[2]) / (latest[1]-previous[1])
            predicted = np.asarray(latest[2]) + dt*velocity
            scale = config["innovation_sd_px"] + config["process_acceleration_px_s2"]*dt*dt
            limit = config["maximum_innovation_px"] + config["process_acceleration_px_s2"]*dt*dt
            ranked = []
            if dt <= config["maximum_gap_s"]:
                for index, point in enumerate(row["points"]):
                    distance = float(np.linalg.norm(np.asarray(point["uv"])-predicted))
                    if distance <= limit:
                        ranked.append((distance, index, point))
            for distance, index, point in sorted(ranked, key=lambda x:x[0])[:config["candidates_per_beam"]]:
                item = (row["frame"], row["time_s"], point["uv"])
                match = dict(frame=row["frame"], time_s=row["time_s"], uv=point["uv"],
                    candidate_index=index, prediction_uv=predicted.tolist(), innovation_px=distance)
                choices.append(dict(history=history+[item], selected=beam["selected"]+[match], skips=0,
                    cost=beam["cost"] + .5*(distance/scale)**2 - config["association_reward"]))
            # A white line or a human mask may legitimately remove the shuttle.
            choices.append(dict(history=history, selected=beam["selected"], skips=beam["skips"]+1,
                cost=beam["cost"] + config["skip_cost"]))
        beams = sorted(choices, key=lambda x:x["cost"])[:config["beam_width"]]
    unique = []
    identities = set()
    for beam in beams:
        identity = tuple((x["frame"], x["candidate_index"]) for x in beam["selected"])
        if identity not in identities:
            identities.add(identity)
            unique.append(dict(cost=beam["cost"], selected=beam["selected"]))
    return dict(status="associated", seed_frames=seeds.tolist(), seed_uv=[s[2] for s in seed],
        hypotheses=unique, original_uv_usage="Only listed seed frames are read; all subsequent associations use RGB candidates.")


def fit_associations(association, times, terminal, camera, impact_config, track_config):
    """Profile a shared-time, continuous two-phase image curve for each beam."""
    if association["status"] != "associated":
        return dict(status="rejected", reason=association["reason"], anchor=None, association=association)
    candidates = []
    for hypothesis in association["hypotheses"]:
        selected = hypothesis["selected"]
        # Reuse only the old curve profiler. Its pixel lookup receives the new
        # RGB positions themselves, never the unavailable TrackNet observations.
        rgb_uv = np.full((len(times), 2), np.nan)
        rgb_mask = np.zeros(len(times), bool)
        rows = []
        for point in selected:
            frame = point["frame"]
            rgb_uv[frame] = point["uv"]
            rgb_mask[frame] = True
            rows.append(dict(frame=frame, time_s=point["time_s"], points=[dict(uv=point["uv"])]))
        fit = impact_fit(rows, np.asarray(times), rgb_uv, rgb_mask, terminal, impact_config)
        acceptable = fit.get("status") == "accepted_motion_kink" and fit["rmse_px"] <= track_config["maximum_impact_rmse_px"]
        candidates.append(dict(association_cost=hypothesis["cost"], fit=fit, selected=selected, acceptable=acceptable))
    supported = [c for c in candidates if c["acceptable"]]
    if not supported:
        return dict(status="rejected", reason="no_supported_RGB_impact", anchor=None,
            association=association, impact_candidates=candidates)
    chosen = min(supported, key=lambda c:c["association_cost"])
    anchor = ground_anchor(camera, chosen["fit"], terminal, impact_config)
    if anchor is not None:
        anchor = deepcopy(anchor)
        anchor["source"] = "RGB temporal track seeded by early unhidden UV; automatic motion kink within manual ground window"
        anchor["guide_frames"] = association["seed_frames"]
        anchor["profile_frames"] = anchor["source_frames"]
        anchor["source_frames"] = sorted({p["frame"] for p in chosen["selected"]})
        anchor["fit_frames_to_remove"] = sorted(set(anchor["source_frames"] + association["seed_frames"]))
        anchor["reuse_policy"] = "Both 3D arms remove the same union of all selected causal RGB track frames and the three original-UV seed frames, in addition to the full detector dropout. Profile frames are listed separately."
    return dict(status="accepted" if anchor is not None else "rejected",
        reason=None if anchor is not None else "not_ground_termination", anchor=anchor,
        association=association, selected=chosen["selected"], impact=chosen["fit"],
        competing_impact_count=len(supported), impact_candidates=candidates)
