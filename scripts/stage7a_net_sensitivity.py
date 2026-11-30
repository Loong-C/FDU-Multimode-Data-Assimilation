"""Post-hoc assisted sensitivity on two independently reviewed Bangkok passages.

Run with python -m scripts.stage7a_net_sensitivity. The two selected flights
had conspicuous negative clearance in the published 7A fit. Source video
establishes the opposing returns, without a metric clearance measurement.
"""
import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.rally import fit_rally
from badminton.reconstruct import write_json
from scripts.stage7a_real import MOVIES, OUT, load_reference, read_json_preserving_bom, score
from scripts.stage7a_real_net import crossing


CASE = "bangkok_1_03_02"
PASSAGES = (7, 8)  # Zero-based stroke indices, each ending in an observed return.
VISUAL_EVIDENCE = {
    "8": "Far player in black reaches forward near frame 256. The shuttle arcs inside the right post, "
         "descends toward the near forecourt and the player in white lunges to lift it near frame 285.",
    "9": "The near player's lift from the right forecourt travels high toward the far backcourt. "
         "The player in black retreats and returns it overhead near frame 329; play continues.",
}


def review_sheet(ref):
    frames = [252, 255, 258, 261, 265, 269, 274, 281, 284, 287, 291, 295, 302, 310, 318, 325, 328, 331]
    cap = cv2.VideoCapture(str(ref.movie))
    panels = []
    try:
        for frame in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Missing review frame {frame}")
            panel = cv2.resize(image[65:650, 415:990], (320, 326))
            cv2.putText(panel, str(frame), (6, 24), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2)
            panels.append(panel)
    finally:
        cap.release()
    sheet = np.vstack([np.hstack(panels[j:j+6]) for j in range(0, len(panels), 6)])
    MOVIES.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(MOVIES/"net-sensitivity-review.jpg"), sheet):
        raise OSError("Could not write source-frame evidence sheet")


def metrics(ref, passages):
    fit = fit_rally(ref.camera, ref.obs, ~ref.hold_schedule, drag="shared", use_terminal=True,
                    confirmed_crossings=passages)
    xyz, status = fit.predict(ref.obs.times_s)
    scores, _, _, rows = score(ref, xyz, status, fit.contact_times_s, fit.launches, fit.k, fit.segment_status)
    nominal = ref.event_info["contact_frames"]
    strokes = []
    for j, first in enumerate(nominal):
        stop = nominal[j+1] if j+1 < len(nominal) else ref.event_info["terminal"]["frame"]+1
        eligible = [r for r in rows[first:stop] if r["visible"] and r["scheduled_holdout"]]
        errors = [r["holdout_sse_px2"] for r in eligible if r["holdout_sse_px2"] is not None]
        per_stroke = dict(flight=j+1, nominal_frame_interval=[first, stop],
                          segment_status=fit.segment_status[j], expected=len(eligible), predicted=len(errors),
                          available_rmse_px=float(np.sqrt(np.mean(errors))) if errors else None)
        if j+1 < len(nominal) and fit.segment_status[j] == "ok":
            duration = fit.contact_times_s[j+1]-fit.contact_times_s[j]
            per_stroke["net"] = crossing(fit.launches[j], fit.k[j], duration)
        strokes.append(per_stroke)
    return dict(scores=scores, strokes=strokes, nfev=fit.nfev, shared_k_m_inv=fit.k[0],
                contacts_s=fit.contact_times_s.tolist(), terminal_kind=fit.terminal_kind,
                terminal_time_s=fit.terminal_time_s, all_segments_supported=fit.success)


def main():
    ref = load_reference(CASE)
    review_sheet(ref)
    with threadpool_limits(limits=1):
        baseline = metrics(ref, ())
        conditional = metrics(ref, PASSAGES)
    archived = read_json_preserving_bom(OUT/(CASE+".json"))["variants"]["joint_terminal"]
    if (not np.allclose(baseline["contacts_s"], archived["contact_times_s"], atol=1e-7, rtol=0)
            or not np.isclose(baseline["scores"]["all_flight"]["sse_px2"],
                              archived["scores"]["all_flight"]["sse_px2"], rtol=1e-6)):
        raise ValueError("Unconditioned rerun differs from frozen Stage 7A baseline")
    write_json(OUT/"net-sensitivity.json", dict(
        design="Post-hoc, selected after seeing the two largest negative clearances. Source-frame-only visual "
               "review confirms ordinary returns between the posts on these intervals. No measured net heights. "
               "Both fits use the same manual inputs, terminal, shared-k prior, training pixels, initialisation "
               "and budget. Per-flight holdouts are grouped by fixed nominal candidate frames [start, stop).",
        evidence=VISUAL_EVIDENCE, local_review="artifacts/stage7/net-sensitivity-review.jpg",
        condition="Stage 6.5 one-sided half-court 0.10 m margin at 0.15 m, "
               "lateral excess at 0.15 m and top shortfall at 0.08 m, evaluated on a 240 Hz or finer grid.",
        scope="Single case diagnostic. No independent 3D truth. Figured clearance is imposed evidence for "
              "the two selected flights. No changes to the frozen 7A/B/C inference settings.",
        baseline=baseline, conditional=conditional))
    for output in (baseline, conditional):
        print(output["scores"]["all_flight"], [(s["flight"], s.get("net", {}).get("clearance_m"),
               s["available_rmse_px"]) for s in output["strokes"][6:10]])


if __name__ == "__main__":
    main()
