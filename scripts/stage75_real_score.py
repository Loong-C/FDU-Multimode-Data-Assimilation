"""Open independent real labels only after all automatic predictions have been sealed."""
from collections import Counter
from itertools import pairwise

import numpy as np
from scipy.optimize import linear_sum_assignment

from badminton.event_scores import event_metrics
from badminton.real_shots import read_json
from badminton.reconstruct import ROOT, write_json
from scripts.stage7a_real_net import crossing
from scripts.stage7b_study import pixel_score, projection
from scripts.stage75_real import PROTOCOL, OUT, output_file, text_digest
from scripts.stage75_real_review import native_track


def reference(tag, n):
    item = read_json(PROTOCOL)["rallies"][tag]
    if tag in ("kapal","victor","yonex"):
        from scripts.stage7c_reference import load_reference
        r = load_reference(tag)
        assert r["status"]=="ok" and r["n_frames"]==n
        return dict(hits=r["hit_times_s"], hit_frames=r["hit_frames"], active=r["active_mask"],
                    fps=r["fps"], uv=r["uv"], end=r["terminal_time_s"], kind=r["terminal_kind"],
                    source_complete=True, breaks=[], clock="BFMD manually marked hits", pixels=r["uv_source"])
    if tag.startswith("match1"):
        info = read_json(ROOT/"configs/stage75/real-reference.json")[tag]
    else:
        # Bangkok's reviewed event clock was initially proposed using training-only turn points.
        old = read_json(ROOT/"configs/stage7/real_events.json")[tag]
        info = dict(hit_frames=old["contact_frames"],terminal_frame=old["terminal"]["frame"],
                    source_complete=True,terminal_kind=old["terminal"]["kind"],fps=old["fps"])
    hits = np.asarray(info["hit_frames"])
    fps = info["fps"]
    frame = np.arange(n)
    return dict(hits=hits/fps,hit_frames=hits,uv=native_track(ROOT/item["movie"],n),
                active=(frame>=info.get("first_active_frame",hits[0])) & (frame<=info["terminal_frame"]),
                end=info["terminal_frame"]/fps,kind=info["terminal_kind"],fps=fps,source_complete=info["source_complete"],
                breaks=info.get("omitted_video_transitions",[]),clock=info.get("provenance","Bangkok Stage 7 reviewed clock"),
                pixels="published native TrackNetV2 centre labels")


def event_score(truth, detected):
    score = event_metrics(truth,detected)
    score["count_error"] = len(detected)-len(truth)
    score["absolute_count_error"] = abs(score["count_error"])
    score["unmatched_reference_indices"] = sorted(set(range(len(truth)))-{i for i,_ in score["matches"]})
    score["tp_50ms"] = event_metrics(truth,detected,.05)["tp"]
    return score


def pool_score(truth, pool):
    report = event_score(truth,[c["time_s"] for c in pool])
    lo=np.array([c["earliest_s"] for c in pool])
    hi=np.array([c["latest_s"] for c in pool])
    delta=np.abs(np.subtract.outer(truth,[c["time_s"] for c in pool]))
    inside=(truth[:,None]>=lo-1e-10)&(truth[:,None]<=hi+1e-10)
    i,j=linear_sum_assignment(np.where(inside,delta,1e6))
    valid=inside[i,j]
    joined={a for a in i[valid]}
    report["inside_window_one_to_one"]=len(joined)
    report["absent_from_every_window_s"]=[float(t) for t,any_in in zip(truth,inside.any(axis=1)) if not any_in]
    report["unmatched_window_references_s"]=[float(t) for a,t in enumerate(truth) if a not in joined]
    report["source_combinations"]=dict(Counter("+".join(c.get("sources",["stage7"])) for c in pool))
    return report


def net_checks(ref, fit, matches):
    match = dict(matches)
    outcomes=[]
    for j,(a,b) in enumerate(pairwise(ref["hit_frames"])):
        if any(a<=lo<b for lo,_ in ref["breaks"]):
            outcomes.append("source_splice")
            continue
        k=match.get(j)
        l=match.get(j+1)
        if (k is None or l!=k+1 or k>=len(fit["segment_status"]) or fit["segment_status"][k]!="ok"
                or l>=len(fit.get("contact_times_s",[])) or k>=len(fit.get("launches",[]))):
            outcomes.append("not_supported")
            continue
        duration=fit["contact_times_s"][l]-fit["contact_times_s"][k]
        outcomes.append(crossing(np.asarray(fit["launches"][k],float),fit["k_m_inv"][k],duration)["status"])
    return dict(Counter(outcomes))


def score_one(tag, mode, arms):
    obs = read_json(output_file(tag,mode))
    n = len(obs["times_s"])
    ref = reference(tag,n)
    truth = ref["hits"]
    panel = (np.arange(n)%4==2)&np.isfinite(ref["uv"]).all(axis=1)
    active_panel = panel&ref["active"]
    tracks={}
    results={}
    for arm in arms:
        fit = read_json(output_file(tag,mode,arm))
        selected_times=fit["selected_event_times_s"]
        event = event_score(truth,selected_times)
        matched_predictions={j for _,j in event["matches"]}
        extras=[t for j,t in enumerate(selected_times) if j not in matched_predictions]
        after=[t for t in extras if t>ref["end"]+.100000000001]
        before=[t for t in extras if t<truth[0]-.100000000001] if ref["source_complete"] else []
        event["false_positive_phase"]=dict(after_dead_ball=len(after),before_serve=len(before) if ref["source_complete"] else None,
                                          other=len(extras)-len(after)-len(before),after_dead_ball_s=after,
                                          before_serve_s=before if ref["source_complete"] else None)
        out = dict(events=event, seconds=fit["stage75_elapsed_s"],archived_pipeline_seconds=fit.get("archived_pipeline_seconds"))
        results[arm] = out
        if "position_m" not in fit:
            continue
        track = projection(fit)
        tracks[arm]=track
        available=np.isfinite(track).all(axis=1)
        flight=pixel_score(track,ref["uv"],active_panel)
        end=fit.get("terminal_time_s")
        correct_kind=fit["terminal_kind"]==ref["kind"] and ref["kind"] in ("ground","net","collision")
        out.update(all_panel=pixel_score(track,ref["uv"],panel), active_panel=flight,
                   active_frames=dict(expected=int(ref["active"].sum()),predicted=int((available&ref["active"]).sum())),
                   complete_success=bool(ref["source_complete"] and event["fp"]==0 and event["fn"]==0
                              and correct_kind and end is not None and abs(end-ref["end"])<=.1
                              and len(fit["segment_status"])>0 and all(s=="ok" for s in fit["segment_status"])
                              and flight["predicted"]==flight["expected"]),
                   terminal=dict(kind=fit["terminal_kind"],time_s=end,correct_kind=correct_kind,
                                 conditional_floor_root=fit["terminal_kind"] in ("inferred_ground","inferred_ground_root"),
                                 signed_error_s=None if end is None else end-ref["end"]),
                   segment_status=dict(Counter(fit["segment_status"])),
                   frame_status=dict(Counter(fit["frame_status"])),net=net_checks(ref,fit,event["matches"]))
        if tag in ("kapal","victor","yonex"):
            from scripts.stage7c_study import manual_centres
            manual,_=manual_centres(tag,n)
            out["manual_active_panel"]=pixel_score(track,manual,np.isfinite(manual).all(axis=1)&ref["active"])
        # Attribute insertions/deletions to actual reference identities, independent of pool membership.
        base_matches=dict(event_metrics(truth,[c["time_s"] for c in obs["contacts"]])["matches"])
        selected=dict(event["matches"])
        out["newly_matched_vs_stage7_raw_frames"]=[int(ref["hit_frames"][j]) for j in sorted(selected.keys()-base_matches.keys())]
        out["newly_missed_vs_stage7_raw_frames"]=[int(ref["hit_frames"][j]) for j in sorted(base_matches.keys()-selected.keys())]
    subsets=[("all_track_methods",list(tracks)),("baseline_final",["stage7","audio"]),
             ("search_geometry",["search","geometry_terminal"]),("geometry_audio",["geometry_terminal","audio"])]
    common={}
    for name,methods in subsets:
        mask=active_panel.copy()
        for method in methods:
            mask &= np.isfinite(tracks[method]).all(axis=1)
        common[name]={arm:pixel_score(tracks[arm],ref["uv"],mask) for arm in methods}
    pools={key:pool_score(truth,obs[field]) for key,field in
           (("frozen_detector","contacts"),("vision","candidates"),("audio_visual","candidates_av"))}
    return dict(group=read_json(PROTOCOL)["rallies"][tag]["group"],source_complete=ref["source_complete"],
                source_frames=n,reference_hit_s=truth.tolist(),reference_hit_frames=ref["hit_frames"].tolist(),
                reference_terminal=dict(time_s=ref["end"],kind=ref["kind"]),pixel_reference=ref["pixels"],
                clock_reference=ref["clock"],source_splices=ref["breaks"],proposals=pools,methods=results,
                audio_status=obs["audio_status"],audio_delay=obs["audio_delay"],candidate_seconds=obs["candidate_seconds"],
                detector_seconds=obs["detector_seconds"],common=common)


def pixel_total(scores):
    predicted=sum(x["predicted"] for x in scores)
    sse=sum(x["sse"] for x in scores)
    return dict(expected=sum(x["expected"] for x in scores),predicted=predicted,sse=sse,
                available_rmse_px=(sse/predicted)**.5 if predicted else None)


def event_total(scores):
    tp,fp,fn=[sum(s[k] for s in scores) for k in ("tp","fp","fn")]
    errors=[abs(e) for s in scores for e in s["signed_error_s"]]
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                count_error=fp-fn,mean_absolute_count_error=float(np.mean([s["absolute_count_error"] for s in scores])),
                timing_mae_ms=1000*float(np.mean(errors)) if errors else None,tp_50ms=sum(s["tp_50ms"] for s in scores))


def aggregate(rows):
    result={}
    for arm in rows[0]["methods"]:
        entries=[r["methods"][arm] for r in rows]
        out=dict(events=event_total([x["events"] for x in entries]),seconds=sum(x["seconds"] for x in entries))
        phases=[x["events"]["false_positive_phase"] for x in entries]
        out["events"]["false_positive_phase"]={k:sum(p[k] or 0 for p in phases) for k in ("after_dead_ball","before_serve","other")}
        out["events"]["false_positive_phase"]["clips_with_observed_serve"]=sum(p["before_serve"] is not None for p in phases)
        if "active_panel" in entries[0]:
            out.update(active_panel=pixel_total([x["active_panel"] for x in entries]),
                       all_panel=pixel_total([x["all_panel"] for x in entries]),
                       active_frames={k:sum(x["active_frames"][k] for x in entries) for k in ("expected","predicted")},
                       completed=sum(x["complete_success"] for x in entries),
                       complete_eligible=sum(r["source_complete"] for r in rows),
                       net=dict(sum((Counter(x["net"]) for x in entries), Counter())),
                       archived_pipeline_seconds=sum(x.get("archived_pipeline_seconds") or 0. for x in entries))
            out["all_methods_common"]=pixel_total([r["common"]["all_track_methods"][arm] for r in rows])
            if all("manual_active_panel" in x for x in entries):
                out["manual_active_panel"]=pixel_total([x["manual_active_panel"] for x in entries])
        result[arm]=out
    common={k:{a:pixel_total([r["common"][k][a] for r in rows]) for a in group}
            for k,group in rows[0]["common"].items()}
    pools={}
    for k in rows[0]["proposals"]:
        entries=[r["proposals"][k] for r in rows]
        pools[k]=dict(**event_total(entries), inside_windows=sum(s["inside_window_one_to_one"] for s in entries),
                      absent_every_window=sum(len(s["absent_from_every_window_s"]) for s in entries),
                      reference_count=sum(s["reference_count"] for s in entries))
    return dict(methods=result,proposals=pools,common=common)


def main():
    seal = read_json(OUT/"seal.json")["sha256"]
    for path, expected in seal.items():
        if text_digest(ROOT/path)!=expected:
            raise ValueError("Changed since seal: "+path)
    protocol=read_json(PROTOCOL)
    all_scores={mode:{tag:score_one(tag,mode,protocol["arms"]) for tag in protocol["rallies"]}
                for mode in protocol["modes"]}
    write_json(OUT/"per-rally.json",all_scores)
    summary={mode:{group:aggregate([r for r in scores.values() if r["group"]==group])
                   for group in ("independent","diagnostic")} for mode,scores in all_scores.items()}
    for mode,scores in all_scores.items():
        summary[mode]["audible_diagnostic"]=aggregate([scores[k] for k in ("kapal","victor","yonex")])
    write_json(OUT/"summary.json",summary)


if __name__=="__main__":
    main()
