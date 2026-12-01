"""Small integrity checks for perturbation experiments and final-evaluation gates."""

from copy import deepcopy
from unittest.mock import patch

import numpy as np

from badminton.depth2_cases import SCENARIOS, create_case
from scripts.depth2_evaluate import ACCEPTANCE, SELECTION, read, validate_manifest
from scripts.depth2_stability import perturb


def main():
    case=create_case(87001,"manual_clean")
    before=case.observations.uv.copy()
    for pattern in read(ACCEPTANCE)["finite_pixel_stability"]["patterns"]:
        changed,count=perturb(case,pattern,3.)
        norm=np.linalg.norm(changed.observations.uv-before,axis=1)
        moved=norm>1e-10
        assert moved.sum()==count and count>0
        assert np.allclose(norm[moved],3.)
        assert not np.any(moved & ~case.fit_mask)
        assert np.array_equal(changed.observations.feet_xy_m,case.observations.feet_xy_m)
        assert changed.camera is case.camera
        assert changed.observations.contacts is case.observations.contacts
        assert np.array_equal(changed.observations.covariance_px2,case.observations.covariance_px2)
    assert np.array_equal(before,case.observations.uv)

    acceptance=deepcopy(read(ACCEPTANCE))
    acceptance["simulation"]["test_count"]=1
    selection={"method":"candidate","sources":{}}
    first=acceptance["simulation"]["test_seed_first"]
    methods=["baseline","candidate"]
    rows=[dict(seed=first,scenario=s,method=m,planned=10,available=10)
          for s in SCENARIOS for m in methods]
    protocol=dict(phase="test",methods=methods,count=1,selection=selection,acceptance=acceptance)
    def fake_read(path):
        if path==ACCEPTANCE:
            return acceptance
        if path==SELECTION:
            return selection
        raise AssertionError(path)
    with patch("scripts.depth2_evaluate.read",fake_read):
        assert validate_manifest(rows,protocol,"test",methods)
        for bad in ([],rows[:-1],rows+[rows[0]]):
            try:
                validate_manifest(bad,protocol,"test",methods)
            except ValueError:
                pass
            else:
                raise AssertionError("Incomplete or duplicate results were accepted")
        for field,value in (("phase","development"),("count",2),("selection",{})):
            wrong=dict(protocol)
            wrong[field]=value
            try:
                validate_manifest(rows,wrong,"test",methods)
            except ValueError:
                pass
            else:
                raise AssertionError("Mismatched result provenance was accepted")
    print("Perturbation isolation and evaluation integrity checks passed")


if __name__=="__main__":
    main()
