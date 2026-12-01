"""Joint inference of racket contacts, termination and continuous fixed-drag flights.

Use infer_events with Stage 7 frame observations and the independent proposal
list. Candidate IDs and source frame indices survive editing and refinement.
"""
import argparse
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from .camera import Camera
from .crossing import passage_residual
from .event_structure import (CandidateGraph, SearchSettings, end_hypotheses, normal_return,
                              observation_cost, terminal_cost)
from .flight import DEFAULT_DRAG
from .inverse import LOWER, PRIOR_MEAN, PRIOR_STD, UPPER
from .observations import ContactWindow, FOOT_SD
from .posterior import flight_states, landing_event
from .rally import AudioTime, RallyObservations, TerminalEvent, fit_rally
from .reconstruct import write_json
from .reconstruct_rally import finite_values

_ERRORS = (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError)


def _empty(bundle, reason, score=0.):
    n = len(bundle["times_s"])
    return dict(source=bundle.get("source", "observations"), times_s=bundle["times_s"], camera=bundle["camera"],
                fit_mask=bundle.get("fit_mask", [True]*n), position_m=[[None]*3 for _ in range(n)],
                frame_status=[reason]*n, selected_indices=[], contact_times_s=[], launches=[], k_m_inv=[],
                segment_status=[], segment_audit=[], alternatives=[], terminal_kind="unknown", terminal_time_s=None,
                reliability="unrecoverable", success=False, optimizer_message=reason, timings={}, cost=float(score),
                conditional_reliability="unrecoverable", full_rally_supported=False,
                whole_rally_issues=[reason], score_terms={"background": float(score)}, nfev=0)


def _shot_to_target(state, target, duration):
    """Initialize continuity with two shooting corrections in the original ODE."""
    velocity = state[3:].copy()
    for _ in range(3):
        def endpoint(v):
            return flight_states(np.r_[state[:3], v], [duration], DEFAULT_DRAG)[0, :3]
        p = endpoint(velocity)
        if np.linalg.norm(target-p) < .025:
            break
        derivatives = [(endpoint(velocity+dv)-p)/.002 for dv in .002*np.eye(3)]
        step = np.linalg.lstsq(np.array(derivatives).T, target-p, rcond=1e-7)[0]
        velocity = np.clip(velocity+step, LOWER[3:]+1e-5, UPPER[3:]-1e-5)
    return velocity


class SequenceFit:
    def __init__(self, bundle, camera, times, uv, train, view, graph, settings):
        self.bundle, self.camera, self.t, self.uv = bundle, camera, times, uv
        self.train, self.view, self.graph, self.s = train, view, graph, settings
        self.shot = lru_cache(maxsize=None)(_shot_cached)
        self.window = lru_cache(maxsize=None)(self._window)

    def _window(self, indices, end_id, clip_stop, anchor):
        graph, settings = self.graph, self.s
        records = [graph.candidates[i] for i in indices]
        windows = [ContactWindow(c["time_s"], c["earliest_s"], c["latest_s"], c["source"]) for c in records]
        event = graph.ends[end_id]
        local_end = clip_stop is not None
        if local_end:
            event = dict(kind="unknown", time_s=None, sigma_s=.08, source="local window")
        stop = clip_stop if local_end else event["time_s"]
        if stop is None:
            stop = graph.t[-1]
        if anchor:
            when, *position = anchor
            windows[0] = ContactWindow(when, when, when, "shared contact from preceding window")
        else:
            position = None
        feet = graph.floor[list(indices)] if graph.use_geometry else None
        mask = self.train & (self.t <= stop)
        audio = []
        for j, c in enumerate(records):
            if c.get("audio_time_s") is not None and (c.get("audio_confidence") or 0.) > 0:
                audio.append(AudioTime(j, c["audio_time_s"], max(.015, c["audio_sigma_s"]),
                                       c["audio_confidence"], "within-video transient"))
        obs = RallyObservations(self.t, self.uv, windows, source=self.bundle.get("source", "observations"),
                                covariance_px2=self.bundle.get("covariance_px2"), feet_xy_m=feet,
                                terminal=TerminalEvent(**{k:event[k] for k in ("kind","source","time_s","sigma_s")}),
                                audio=tuple(audio))
        starts = []
        for a, b in zip(indices, indices[1:]):
            starts.append(graph.edge(a, b)[1].copy())
        starts.append(graph.edge(indices[-1], None, end_id)[1].copy())
        if anchor:
            starts[0][:3] = position
        times = np.array([w.time_s for w in windows])
        for j in range(len(starts)-1):
            starts[j][3:] = self.shot(tuple(starts[j]), tuple(starts[j+1][:3]), times[j+1]-times[j])
        warm = SimpleNamespace(launches=np.asarray(starts), contact_times_s=times,
                               k=np.full(len(times), DEFAULT_DRAG))
        crossings = [j for j in range(len(records)-1)
                     if graph.use_geometry and normal_return(records[j], records[j+1])]
        budget = settings.local_nfev if local_end or anchor else (
            settings.long_nfev if len(records) > 6 else settings.max_nfev)
        fit = fit_rally(self.camera, obs, mask, fixed_k=DEFAULT_DRAG, max_nfev=budget,
                        confirmed_crossings=crossings, warm_start=warm, fixed_start_position=position)
        status = list(fit.segment_status)
        for j, audit in enumerate(fit.segment_audit):
            audit["nfev"] = int(fit.nfev)
            if status[j] == "optimizer_failed":
                status[j] = ("budget_exhausted" if fit.nfev >= budget else "numerical_nonconvergence")
            elif status[j] == "infeasible":
                status[j] = "physical_infeasibility"
            elif status[j] == "ok":
                if audit["largest_unobserved_gap_s"] > settings.weak_gap_s:
                    status[j] = "insufficient_observations"
                elif audit["median_whitened_radius"] > settings.weak_residual:
                    status[j] = "structural_misfit"
        return fit, status

    def solve(self, indices, end_id):
        n = len(indices)
        graph, end = self.graph, self.graph.ends[end_id]
        tau = graph.hits[list(indices)].copy()
        launches = np.full((n, 6), np.nan)
        status = ["numerical_nonconvergence"]*n
        audits = [{} for _ in indices]
        nfev = 0
        attempts = []
        def attempt(ix, e, limit, anchor):
            nonlocal nfev
            try:
                fit, labels = self.window(tuple(ix), e, limit, anchor)
            except _ERRORS as exc:
                attempts.append(dict(indices=list(ix), outcome="fit_exception", detail=str(exc)))
                return None
            nfev += int(fit.nfev)
            attempts.append(dict(indices=list(ix), outcome=labels, nfev=int(fit.nfev)))
            return fit, labels

        full = attempt(indices, end_id, None, None)
        if full is not None:
            fit, status = full
            status = list(status)
            tau, launches = fit.contact_times_s.copy(), fit.launches.copy()
            audits = [dict(a, solution="full_rally") for a in fit.segment_audit]
        # Recover short, overlapping windows only when the full fit cannot
        # produce a trusted path. Connected blocks share the same fitted time
        # and 3-D contact. Failed blocks break the chain explicitly.
        if (full is None or not all(label == "ok" for label in status)) and n > 1:
            local_tau, local_states = graph.hits[list(indices)].copy(), np.full((n, 6), np.nan)
            local_labels, local_audits = ["numerical_nonconvergence"]*n, [{} for _ in indices]
            anchor, start = None, 0
            while start < n:
                # If a 3-flight window fails, reduce to one flight with one
                # look-ahead contact. Skip only that flight on a second failure.
                for width in dict.fromkeys([min(3, n-start), 1]):
                    stop = min(n, start+width)
                    has_next = stop < n
                    look = stop+1 if has_next else stop
                    limit = None
                    if has_next:
                        limit = min(graph.hits[indices[stop]]+.30, graph.t[-1])
                        if stop+1 < n:
                            limit = min(limit, graph.hits[indices[stop+1]]-.002)
                    window = attempt(indices[start:look], end_id, limit, anchor)
                    if window is None:
                        labels = ["numerical_nonconvergence"]*width
                    else:
                        fit, labels = window
                        labels = labels[:width]
                    if width == 1 or all(s == "ok" for s in labels):
                        local_labels[start:stop] = labels
                        if window is not None:
                            local_tau[start:stop] = fit.contact_times_s[:width]
                            local_states[start:stop] = fit.launches[:width]
                            local_audits[start:stop] = [dict(a, solution="local_window")
                                                        for a in fit.segment_audit[:width]]
                        if has_next and window is not None and labels[-1] == "ok":
                            anchor = tuple([fit.contact_times_s[width], *fit.launches[width, :3]])
                            # A following local solve pins this same time and position.
                            local_tau[stop] = anchor[0]
                        else:
                            anchor = None
                        start = stop
                        break
            # Keep one coherent solution. Copying individual full/local shots
            # across unsupported joins would create fictitious contact jumps.
            def count_ok(ts, labels):
                owner = np.searchsorted(ts, self.t[self.view], side="right")-1
                return sum(np.count_nonzero(owner == j) for j, s in enumerate(labels) if s == "ok")
            if full is None or count_ok(local_tau, local_labels) > count_ok(tau, status):
                tau, launches, status, audits = local_tau, local_states, local_labels, local_audits
        # For a lost local anchor the adjacent *untrusted* interval remains a
        # gap. An estimated clock must still respect the preceding valid block.
        return self.score(indices, end, tau, launches, status, audits, attempts, nfev)

    def score(self, indices, end, tau, launches, status, audits, attempts, nfev):
        graph, settings = self.graph, self.s
        xyz = np.full((len(self.t), 3), np.nan)
        frame_status = np.full(len(self.t), "before_first_contact", object)
        terms = dict(pixel=0., background=0., missing=0., failures=0., state=0., event=0., geometry=0.,
                     terminal=0., complexity=float(len(indices)*graph.penalty))
        active = np.searchsorted(tau, self.t, side="right")-1
        end_time = end["time_s"]
        physical_root = None
        if np.isfinite(launches[-1]).all() and launches[-1,2] >= 0:
            physical_root = tau[-1]+landing_event(launches[-1], DEFAULT_DRAG)[0]
        if end["kind"] == "ground" and physical_root is not None:
            end_time = float(physical_root)
        stop = end_time
        if physical_root is not None:
            stop = physical_root if stop is None else min(stop, physical_root)
        if end["kind"] == "unknown":
            # No impact was observed. Predictions stop at the conditional floor
            # root, or the last supported training observation when tracking is lost.
            stop = min(stop if stop is not None else np.inf, graph.t[-1]+.16)
        for j, i in enumerate(indices):
            take = active == j
            if j == len(indices)-1 and stop is not None:
                frame_status[take & (self.t > stop+1e-8)] = "after_"+end["kind"]
                take &= self.t <= stop+1e-8
            frame_status[take] = status[j]
            if not np.isfinite(launches[j]).all():
                terms["failures"] += 6.
                continue
            terms["state"] += .5*np.square((launches[j]-PRIOR_MEAN)/PRIOR_STD).sum()
            c = graph.candidates[i]
            spread = max(1e-6, (c["latest_s"]-c["earliest_s"])/np.sqrt(12))
            terms["event"] += .5*((tau[j]-c["time_s"])/spread)**2
            terms["event"] += graph.event_cost(i)-graph.penalty
            if c.get("audio_time_s") is not None and c.get("audio_confidence", 0.) > 0:
                d = (tau[j]-c["audio_time_s"])/max(.015, c["audio_sigma_s"])
                p = min(.999, c["audio_confidence"])
                terms["event"] -= np.log((1-p)+p*np.exp(-.5*d*d))
            if graph.has_floor[i]:
                terms["geometry"] += .5*np.square((launches[j,:2]-graph.floor[i])/FOOT_SD).sum()
            if j+1 < len(indices):
                following = indices[j+1]
                terms["geometry"] += graph.same_side(i, following)
                if graph.use_geometry and normal_return(c, graph.candidates[following]):
                    path = flight_states(launches[j], np.linspace(0, tau[j+1]-tau[j], 48), DEFAULT_DRAG)[:, :3]
                    terms["geometry"] += .5*np.square(passage_residual(path, np.sign(graph.floor[i,0]))).sum()
            if status[j] != "ok":
                terms["failures"] += 6.
                continue
            points = flight_states(launches[j], self.t[take]-tau[j], DEFAULT_DRAG)[:, :3]
            below = points[:,2] < -1e-6
            frame_ids = np.flatnonzero(take)
            xyz[frame_ids[~below]] = points[~below]
            frame_status[frame_ids[below]] = "physical_infeasibility"
        xyz[~self.view] = np.nan
        frame_status[~self.view] = "outside_stable_view"
        take = self.train & np.isfinite(self.uv).all(axis=1)
        positions = xyz[take]
        predicted = np.isfinite(positions).all(axis=1)
        pre = graph.t < tau[0]
        after = (graph.t > end["time_s"]) if end["time_s"] is not None else np.zeros(len(graph.t), bool)
        # Use exactly one observation model per scheduled training detection.
        # Contacts after impact incur a flight likelihood for any static tail
        # they claim to explain, just like actively moving trajectories.
        predicted &= ~after
        terms["background"] = graph.static(0, int(pre.sum())) + graph.background(end)
        supported = ~pre & ~after
        terms["missing"] = settings.missing_cost * int(np.count_nonzero(supported & ~predicted))
        if predicted.any():
            try:
                uvhat = self.camera.project(positions[predicted])
                r = np.einsum("nij,nj->ni", graph.W[predicted], uvhat-graph.uv[predicted])
                terms["pixel"] = observation_cost(r, settings).sum()
            except ValueError:
                terms["missing"] += settings.missing_cost * np.count_nonzero(predicted)
                xyz[:] = np.nan
                frame_status[self.view] = "physical_infeasibility"
                status = ["physical_infeasibility"]*len(indices)
        impact = None
        if end["time_s"] is not None and np.isfinite(launches[-1]).all():
            impact = flight_states(launches[-1], [max(0., end["time_s"]-tau[-1])], DEFAULT_DRAG)[0]
        terms["terminal"] = terminal_cost(end, impact)
        cost = sum(terms.values())
        good = sum(s == "ok" for s in status)
        reliability = "complete" if good == len(status) else "partial" if good else "unrecoverable"
        return dict(source=self.bundle.get("source", "observations"), camera=self.bundle["camera"],
                    fit_mask=self.train.tolist(), times_s=self.t.tolist(), position_m=finite_values(xyz),
                    frame_status=frame_status.tolist(), contact_times_s=tau.tolist(), launches=finite_values(launches),
                    k_m_inv=[DEFAULT_DRAG]*len(indices), selected_indices=list(indices), segment_status=status,
                    segment_audit=audits, optimizer_attempts=attempts, nfev=nfev, reliability=reliability,
                    success=reliability == "complete", optimizer_message=reliability,
                    terminal_kind=end["kind"], terminal_time_s=end_time, terminal_hypothesis=end,
                    conditional_ground_time_s=None if physical_root is None else float(physical_root),
                    score_terms={k:float(v) for k,v in terms.items()}, cost=float(cost))


def _shot_cached(state, target, duration):
    return _shot_to_target(np.asarray(state), np.asarray(target), duration)


def classify_rally(bundle, fit):
    """Attach conservative whole-rally and conditional support to a saved fit.

    Uses inference inputs and per-frame outputs only. May be rerun when a
    reporting schema changes without recomputing or changing any trajectory.
    """
    if not fit["selected_indices"]:
        reason = (fit.get("whole_rally_issues") or [fit.get("optimizer_message","no_racket_event")])[0]
        fit.update(conditional_reliability="unrecoverable", reliability="unrecoverable",
                   full_rally_supported=False, whole_rally_issues=[reason], success=False)
        return fit
    times = np.asarray(bundle["times_s"], float)
    uv = np.asarray(bundle["uv"], float)
    view = np.asarray(bundle.get("view_mask", np.ones(len(times), bool)), bool)
    train = np.asarray(bundle.get("fit_mask", np.ones(len(times), bool)), bool)
    first = fit["contact_times_s"][0]
    pre = train & view & np.isfinite(uv).all(axis=1) & (times < first)
    ok = sum(s == "ok" for s in fit["segment_status"])
    conditional = "complete" if ok == len(fit["selected_indices"]) else "partial" if ok else "unrecoverable"
    issues = []
    if conditional != "complete":
        issues.append("untrusted_flight_segments")
    if fit["terminal_kind"] not in {"ground","net","collision"}:
        issues.append("impact_unconfirmed")
    if len(fit["alternatives"]) > 1 and fit["alternatives"][1]["delta_cost"] <= 2.:
        issues.append("competing_structures")
    if first-times[view][0] < .10:
        issues.append("possibly_left_censored")
    elif pre.any():
        from .posterior import pixel_whitener
        from .observations import PIXEL_SD
        W = pixel_whitener(uv, pre, sigma_px=PIXEL_SD, R=bundle.get("covariance_px2"))
        white = np.einsum("nij,nj->ni", W, uv[pre]-np.median(uv[pre], axis=0))
        prefix = observation_cost(white, SearchSettings(**fit.get("settings", {}))).sum()+np.log(max(2,pre.sum()))
        if prefix > 4*pre.sum():
            issues.append("unexplained_motion_before_first_contact")
    final = fit["terminal_time_s"]
    if final is None:
        final = times[train & view & np.isfinite(uv).all(axis=1)][-1]
    domain = (times >= first) & (times <= final)
    if not domain.any() or any(x != "ok" for x in np.asarray(fit["frame_status"])[domain]):
        issues.append("incomplete_frame_support")
    fit.update(conditional_reliability=conditional, full_rally_supported=not issues, whole_rally_issues=issues,
               reliability=("partial" if conditional == "complete" and issues else conditional), success=not issues)
    fit["optimizer_message"] = fit["reliability"]
    return fit


def infer_events(bundle, candidates, *, geometry=True, terminal=True, config=None, fixed_sequence=False):
    """Search candidate subsequences. Human annotations in legacy bundle fields are ignored.

    Returned indices address the original candidate list. Reliability describes
    the accepted flight segments conditional on this path, not detection recall.
    Alternatives are relative profile scores on the retained shortlist.
    """
    started = perf_counter()
    s = SearchSettings(**(config or {}))
    times, uv = np.asarray(bundle["times_s"], float), np.asarray(bundle["uv"], float)
    train = np.asarray(bundle.get("fit_mask", np.ones(len(times), bool)))
    view = np.asarray(bundle.get("view_mask", np.ones(len(times), bool)))
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or uv.shape != (len(times),2) or train.shape != times.shape or train.dtype != bool
            or view.shape != times.shape or view.dtype != bool):
        raise ValueError("Ordered frame times, aligned pixels and boolean fit/view schedules are required")
    train = train & view
    # Hide coordinates at inference entry, including from terminal classification.
    uv = uv.copy()
    uv[~train] = np.nan
    mask = train & np.isfinite(uv).all(axis=1)
    cleaned = []
    for ix, item in enumerate(candidates):
        record = dict(item)
        record.setdefault("source", "proposal")
        record.setdefault("earliest_s", record["time_s"])
        record.setdefault("latest_s", record["time_s"])
        ContactWindow(**{k:record[k] for k in ("time_s","earliest_s","latest_s","source")})
        if view.any() and times[view][0]-.30 <= record["time_s"] <= times[view][-1]:
            cleaned.append((ix, record))
    cleaned.sort(key=lambda x: x[1]["time_s"])
    if bundle.get("camera") is None:
        return _empty(bundle, "camera_rejected")
    if not mask.any():
        return _empty(bundle, "insufficient_observations")
    camera = Camera.from_dict(bundle["camera"])
    ends = end_hypotheses(times[mask], uv[mask], camera, times[view][-1], terminal,
                          bundle.get("terminal_candidates"))
    with threadpool_limits(limits=1):
        graph = CandidateGraph(camera, times, uv, mask, bundle.get("covariance_px2"),
                               [c for _,c in cleaned], geometry, ends, s)
        proposed = graph.proposals(fixed_sequence)
        screen_time = perf_counter()-started
        runner = SequenceFit(bundle, camera, times, uv, train, view, graph, s)
        fits = [] if fixed_sequence and proposed else [_empty(bundle, "no_racket_event", graph.static(0, len(graph.t)))]
        seen = set()
        for proxy, path, e in proposed:
            signature = (path,e)
            if signature in seen:
                continue
            seen.add(signature)
            fit = runner.solve(path,e)
            fit["screen_cost"] = float(proxy)
            fit["selected_indices"] = [cleaned[i][0] for i in fit["selected_indices"]]
            fits.append(fit)
            if len(seen) >= s.finalists:
                break
    fits.sort(key=lambda x:x["cost"])
    best = fits[0]
    # Conditional on the searched shortlist and delta objective. These are
    # profile weights, not calibrated marginal posterior probabilities.
    diff = np.array([x["cost"]-best["cost"] for x in fits])
    weights = np.exp(-diff)
    weights /= weights.sum()
    best["alternatives"] = [dict(selected_indices=x["selected_indices"], contact_times_s=x["contact_times_s"],
                                 terminal_kind=x["terminal_kind"], terminal_time_s=x["terminal_time_s"],
                                 cost=x["cost"], delta_cost=float(d), profile_weight=float(w),
                                 reliability=x["reliability"], score_terms=x["score_terms"])
                            for x,d,w in zip(fits,diff,weights)]
    best["near_tie"] = bool(len(diff)>1 and diff[1] <= 2.)
    best["settings"] = asdict(s)
    classify_rally(bundle, best)
    best["terminal_candidates"] = ends
    best["timings"] = dict(screen_s=screen_time, total_s=perf_counter()-started,
                           cached_edges=graph.edge.cache_info().currsize, exact_hypotheses=len(seen),
                           unique_window_fits=runner.window.cache_info().misses,
                           reused_window_fits=runner.window.cache_info().hits)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-geometry", action="store_true")
    parser.add_argument("--no-terminal", action="store_true")
    args = parser.parse_args()
    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))
    records = read(args.candidates)
    result = infer_events(read(args.observations), records if isinstance(records,list) else records["candidates"],
                          geometry=not args.no_geometry, terminal=not args.no_terminal)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output,result)


if __name__ == "__main__":
    main()
