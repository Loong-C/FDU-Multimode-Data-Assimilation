"""Exercise Stage 7.5 structural and physical edge cases without opening test labels."""
import numpy as np

from badminton.event_structure import end_hypotheses
from badminton.forward import virtual_camera
from badminton.joint_events import classify_rally, infer_events
from badminton.posterior import flight_states, landing_event
from badminton.reconstruct import ROOT, write_json
from scripts.stage75_simulation import inputs


def run():
    camera = virtual_camera()
    t = np.arange(17)/25
    uv = np.tile([500., 310.], (len(t), 1))
    base = dict(source="static synthetic object", times_s=t.tolist(), camera=camera.to_dict(),
                uv=uv.tolist(), fit_mask=[True]*len(t))
    hit = dict(time_s=.16, earliest_s=.12, latest_s=.20, source="unmatched transient", audio_confidence=.9)
    empty = infer_events(base, [hit], config={"finalists":1})
    assert empty["selected_indices"] == [] and not empty["full_rally_supported"]
    missing = infer_events(dict(base, uv=[[None,None]]*len(t)), [hit])
    camera_loss = infer_events(dict(base,camera=None), [hit])
    assert missing["frame_status"] == ["insufficient_observations"]*len(t)
    assert camera_loss["frame_status"] == ["camera_rejected"]*len(t)
    few = np.array([[410,240],[430,241],[460,245]])
    def kinds(x, clock=t[:3]):
        return {v["kind"] for v in end_hypotheses(clock,x,camera,t[-1],True,[])}
    assert kinds(few) == {"unknown","interruption"}
    near_edge = few.copy()
    near_edge[:,0] = np.array([.96,.98,.997])*camera.image_size[0]
    assert kinds(near_edge) == {"unknown","out_of_view"}
    rest = np.vstack((np.column_stack((np.linspace(100,180,6), np.zeros(6)+250)),
                      np.tile([190,250], (11,1))))
    stationary = kinds(rest,t)
    assert {"unknown","ground","net","collision"} == stationary
    # Build a three-flight development fixture. Force a one-evaluation global
    # budget; recovery must exercise a short fit anchored to its predecessor.
    _, _, bundle, visual, _, _ = inputs(7311, "clean")
    pool = [c for c in visual if c["baseline"]]
    recovered = infer_events(bundle,pool, fixed_sequence=True,
                             config={"max_nfev":1, "local_nfev":80, "finalists":1})
    assert any("budget_exhausted" in a["outcome"] for a in recovered["optimizer_attempts"])
    assert any(a.get("solution") == "local_window" for a in recovered["segment_audit"])
    launches, times = np.asarray(recovered["launches"],float), np.array(recovered["contact_times_s"])
    xyz = np.asarray(recovered["position_m"],float)
    gaps = []
    for i in range(len(pool)):
        assert pool[i]["earliest_s"]-1e-9 <= times[i] <= pool[i]["latest_s"]+1e-9
        if i+1<len(pool) and recovered["segment_status"][i:i+2] == ["ok","ok"]:
            endpoint = flight_states(launches[i], [times[i+1]-times[i]], recovered["k_m_inv"][i])[0,:3]
            gaps.append(np.linalg.norm(endpoint-launches[i+1,:3]))
    assert gaps and max(gaps) < 1e-6
    finite = np.isfinite(xyz).all(axis=1)
    assert finite.any() and np.min(xyz[finite,2]) >= -1e-6
    floor = times[-1]+landing_event(launches[-1], recovered["k_m_inv"][-1])[0]
    after_floor = np.asarray(bundle["times_s"])>floor+1e-7
    assert not finite[after_floor].any()
    # Distinguish a conditionally supported path from a witnessed entire rally.
    nominal = dict(recovered, terminal_kind="unknown", alternatives=[],
                   segment_status=["ok"]*len(pool), frame_status=["ok"]*len(xyz))
    classify_rally(bundle,nominal)
    assert nominal["conditional_reliability"]=="complete" and not nominal["full_rally_supported"]
    assert "impact_unconfirmed" in nominal["whole_rally_issues"]
    return dict(passed=True, inference_cases=dict(static_audio_only=empty["selected_indices"],
                missing=missing["frame_status"][0], camera_rejection=camera_loss["frame_status"][0]),
                end_candidates=dict(interior_gap=sorted(kinds(few)), outward_gap=sorted(kinds(near_edge)),
                                    visible_stop=sorted(stationary)),
                local_recovery=dict(training_seed=7311, global_budget=1, statuses=recovered["segment_status"],
                    original_failure=recovered["optimizer_attempts"][0]["outcome"],
                    windows=len(recovered["optimizer_attempts"]), neighboring_ok_gaps_m=[float(x) for x in gaps],
                    minimum_exported_height_m=float(np.min(xyz[finite,2])), exported_after_first_ground=0,
                    conditional_reliability=recovered["conditional_reliability"],
                    whole_rally_issues=recovered["whole_rally_issues"], fitted_contact_times_s=times.tolist()))


if __name__ == "__main__":
    report = run()
    dest = ROOT/"results/stage75/core-validation.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_json(dest, report)
    print(report)
