"""Independent checks on archived event matching, frame denominators, projections, and provenance."""
from collections import Counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from badminton.reconstruct import ROOT, write_json
from badminton.real_shots import read_json
from scripts.stage75_real import OUT, PROTOCOL, digest, text_digest, output_file
from scripts.stage75_real_score import reference


def assigned_errors(ref, det):
    delta = np.abs(np.subtract.outer(ref,np.asarray(det,float)))
    i,j=linear_sum_assignment(np.where(delta<=.100000000001,delta,1e9))
    return delta[i,j][delta[i,j]<=.100000000001]


def main():
    protocol=read_json(PROTOCOL)
    scores=read_json(OUT/"per-rally.json")
    n_fits = n_arms = frames = projection_points = 0
    max_sse_difference=0.
    status=Counter()
    for path, checksum in read_json(OUT/"seal.json")["sha256"].items():
        assert text_digest(ROOT/path)==checksum, path
    for tag,item in protocol["rallies"].items():
        movie=ROOT/item["movie"]
        cap=cv2.VideoCapture(str(movie))
        try:
            n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        ref=reference(tag,n)
        for mode in protocol["modes"]:
            obsfile=output_file(tag,mode)
            obs=read_json(obsfile)
            t=np.asarray(obs["times_s"])
            assert len(t)==n and np.all(np.diff(t)>0)
            assert obs["video_sha256"]==obs["input_sha256"]==digest(movie)
            assert all(digest(ROOT/item["cache"]/path)==checksum for path,checksum in obs["feature_sha256"].items())
            uv=np.asarray(obs["uv"],float)
            if mode=="holdout":
                assert np.isnan(uv[2::4]).all() and not any(obs["fit_mask"][2::4])
            else:
                assert obs["fit_mask"]==obs["view_mask"]
            for arm in protocol["arms"]:
                n_arms+=1
                fit=read_json(output_file(tag,mode,arm))
                result=scores[mode][tag]["methods"][arm]
                assert fit["observations_sha256"]==text_digest(obsfile)
                det=fit["selected_event_times_s"]
                errors=assigned_errors(ref["hits"],det)
                event=result["events"]
                assert (int(errors.size),len(det)-len(errors),len(ref["hits"])-len(errors))==(event["tp"],event["fp"],event["fn"])
                assert np.isclose(errors.sum(),np.abs(event["signed_error_s"]).sum(),atol=1e-9)
                phase=event["false_positive_phase"]
                # Outside either 100ms boundary no predicted time can have a legal reference match.
                assert phase["after_dead_ball"]==sum(t>ref["end"]+.100000000001 for t in det)
                if ref["source_complete"]:
                    assert phase["before_serve"]==sum(t<ref["hits"][0]-.100000000001 for t in det)
                else:
                    assert phase["before_serve"] is None
                assert phase["other"]+phase["after_dead_ball"]+(phase["before_serve"] or 0)==event["fp"]
                if arm=="visual_candidates":
                    continue
                n_fits+=1
                assert len(fit["position_m"])==len(fit["frame_status"])==n
                xyz=np.asarray(fit["position_m"],dtype=float)
                good=np.isfinite(xyz).all(axis=1)
                assert np.isnan(xyz[~good]).all()
                panel=np.isfinite(ref["uv"]).all(axis=1)&ref["active"]&(np.arange(n)%4==2)
                selected=panel&good
                if good.any():
                    cam=fit["camera"]
                    points=xyz[selected]
                    if len(points):
                        pixels,_=cv2.projectPoints(points,cv2.Rodrigues(np.asarray(cam["R"]))[0],np.asarray(cam["t"]),
                                                   np.asarray(cam["K"]),np.array([cam["k1"],0.,0.,0.,0.]))
                        sse=np.sum((pixels.reshape(-1,2)-ref["uv"][selected])**2)
                    else:
                        sse=0.
                else:
                    sse=0.
                table=result["active_panel"]
                assert int(panel.sum())==table["expected"] and int(selected.sum())==table["predicted"]
                assert np.isclose(sse,table["sse"],atol=1e-6,rtol=1e-9),(tag,mode,arm)
                max_sse_difference=max(max_sse_difference,abs(float(sse)-table["sse"]))
                if arm!="stage7":
                    seq=fit["selected_indices"]
                    candidates=obs["candidates_av" if arm=="audio" else "candidates"]
                    assert len(seq)==len(set(seq))==len(det) and all(0<=i<len(candidates) for i in seq)
                    for when,i in zip(det,seq):
                        assert candidates[i]["earliest_s"]-1e-6<=when<=candidates[i]["latest_s"]+1e-6
                    assert all(np.isclose(k,.217) for k in fit["k_m_inv"])
                    assert np.isclose(sum(fit["score_terms"].values()),fit["cost"])
                status.update(fit["frame_status"])
                frames+=n
                projection_points+=int(selected.sum())
    write_json(OUT/"validation.json",dict(passed=True,clips=len(protocol["rallies"]),arms_checked=n_arms,
               framewise_fits_checked=n_fits,total_frame_records=frames,independent_projected_panel_points=projection_points,
               max_abs_projection_sse_difference_px2=max_sse_difference,frame_status_counts=dict(status),
               methods=["MP4 frame counts and digests against archived inputs, independent source-label loading",
                        "Hungarian one-to-one assignment with infeasible penalty against original ordered DP counts and costs",
                        "OpenCV projectPoints on archived world coordinates; verify full active panel denominators and SSE",
                        "Proposal window and fixed-drag checks, rejection frames, objective decomposition, mode masks"],
               limits="Tests evaluate timing and monocular projections. They provide no metric 3D truth."))


if __name__=="__main__":
    main()
