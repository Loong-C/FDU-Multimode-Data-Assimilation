"""Audit grouped drag predictions using native video timestamps and DOP853."""
import json

import numpy as np
from stage65_nycu_validate import paired, integrate
from stage7a_stereo import CONFIG, OUT, RAW, ROOT
from badminton.reconstruct import write_json


def main():
    fit = json.loads((OUT/"left-fits.json").read_text(encoding="utf-8"))
    scores = json.loads((OUT/"scores.json").read_text(encoding="utf-8"))
    stereo = json.loads((ROOT/"configs/stage65/nycu.json").read_text(encoding="utf-8"))
    ids = [f"{i:03d}" for i in range(CONFIG["trials"][0],CONFIG["trials"][1]+1)]
    assert [trial for batch in fit["batches"] for trial in batch["ids"]]==ids
    totals = {m:np.zeros(4) for m in CONFIG["fit"]}
    decoded = 0
    for key in ids:
        a,b,xyz,_,ref = paired(RAW/"vicon_dataset",key,stereo)
        decoded += len(a.seconds)+len(b.seconds)
        for m in totals:
            item, row = fit["fits"][key][m],scores["by_trial"][key][m]
            assert item["status"]==row["status"] and row["right_visible"]==b.seen.sum()
            if item["status"]!="ok":
                continue
            pos = integrate(item["theta"],item["k_m_inv"],a.seconds)
            front = b.seen & (pos@b.extrinsic[2,:3]+b.extrinsic[2,3]>0)
            uv = b.project(pos[front])
            totals[m] += [np.sum((uv-b.pixels[front])**2),front.sum(),np.sum((pos[ref]-xyz[ref])**2),ref.sum()]
            assert front.sum()==row["right_scored"] and ref.sum()==row["reference_scored"]
    audit={}
    for method,(b_sse,b_n,xyz_sse,xyz_n) in totals.items():
        expected=scores["pooled"][method]
        np.testing.assert_allclose([np.sqrt(b_sse/b_n),np.sqrt(xyz_sse/xyz_n)],
                                   [expected["available_right_rmse_px"],expected["available_stereo_rmse_m"]],
                                   rtol=0,atol=2e-4)
        audit[method]=dict(b_points=int(b_n),xyz_points=int(xyz_n),b_px=float(np.sqrt(b_sse/b_n)),
                           xyz_m=float(np.sqrt(xyz_sse/xyz_n)))
    write_json(OUT/"validation.json",dict(passed=True,decoded_frames=decoded,independent=audit))


if __name__=="__main__":
    main()
