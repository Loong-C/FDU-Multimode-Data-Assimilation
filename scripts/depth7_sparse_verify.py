"""Reapply archived two-view pixel inputs through the cold estimator."""
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest
from scripts.depth7_sparse_challenge import inputs, predict, OUT


def main():
    record=read(OUT/"augmented-challenge.json")
    case,packet=inputs()
    n=int(case.fit_mask.sum())
    count=n+len(packet.times_s)
    results=[]
    with threadpool_limits(limits=1):
        nominal=predict(np.zeros((count,2)))
        nominal_error=float(np.max(abs(nominal-np.array(record["nominal"]["prediction_m"]))))
        assert nominal_error<1e-8
        for row in record["records"]:
            if row["amplitude_px"]!=3:
                continue
            direction=np.array(next(d["direction"] for d in record["directions"] if d["source"]==row["source"]))
            delta=3*row["sign"]*direction
            assert np.linalg.norm(delta,axis=1).max()<=3+1e-10
            if row["source"]=="left_only":
                assert not delta[n:].any()
            left=case.observations.uv[case.fit_mask]+delta[:n]
            right=packet.pixels+delta[n:]
            assert np.all((left>=0)&(left<case.camera.image_size))
            assert np.all((right>=0)&(right<packet.camera.image_size))
            new=predict(delta)
            maximum=float(np.max(abs(new-np.array(row["prediction_m"]))))
            assert maximum<1e-8
            score=float(np.linalg.norm(new-nominal)/np.sqrt(len(new)))
            assert abs(score-row["path_change_m"])<1e-8
            results.append(dict(source=row["source"],sign=row["sign"],maximum_prediction_coordinate_difference_m=maximum,
                                maximum_score_difference_m=abs(score-row["path_change_m"])))
    write_json(OUT/"cold-refit-verification.json",dict(nominal_coordinate_difference_m=nominal_error,rows=results,
        source_hashes={p:source_digest(ROOT/p) for p in ["scripts/depth7_sparse_verify.py","badminton/depth7_sparse_view.py",
            "results/depth7/sparse-view/augmented-challenge.json"]}))


if __name__=="__main__":
    main()
