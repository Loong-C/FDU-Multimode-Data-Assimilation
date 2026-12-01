"""Audit sealed Stage 7.5 broadcast flights with independent DOP853 integration."""
from hashlib import sha256
import json

import numpy as np
from scipy.integrate import solve_ivp

from badminton.flight import GRAVITY
from badminton.reconstruct import ROOT, write_json


def validate(item):
    times = np.array(item["times_s"],float)
    xyz = np.asarray(item["position_m"],float)
    finite = np.isfinite(xyz).all(axis=1)
    assert np.array_equal(finite,np.array(item["frame_status"])=="ok")
    launches = np.asarray(item["launches"],float).reshape(-1,6)
    contacts = np.array(item["contact_times_s"])
    labels = item["segment_status"]
    owner = np.searchsorted(contacts,times,side="right")-1
    assert (not finite.any() or np.all(owner[finite]>=0)) and np.all(np.diff(contacts)>0)
    maximum, join_errors, after_floor = 0., [], 0
    for j in range(len(contacts)):
        frames = np.flatnonzero((owner==j)&finite)
        seam = j+1<len(labels) and labels[j:j+2]==["ok","ok"]
        if not len(frames) and not seam:
            continue
        k = item["k_m_inv"][j]
        assert k == .217 and labels[j]=="ok" and np.isfinite(launches[j]).all()
        horizon = max(float(times[frames[-1]]-contacts[j]) if len(frames) else 0.,
                      contacts[j+1]-contacts[j] if seam else 0., 1e-7)
        def rhs(s,state):
            v = state[3:]
            return np.r_[v,-k*np.linalg.norm(v)*v-[0.,0.,GRAVITY]]
        def floor(s,state):
            return state[2]
        floor.direction = -1.
        sol = solve_ivp(rhs,[0.,horizon],launches[j],method="DOP853",rtol=2e-10,atol=2e-12,
                        dense_output=True,events=[floor])
        assert sol.success
        if len(frames):
            elapsed = times[frames]-contacts[j]
            points = sol.sol(elapsed)[:3].T
            maximum = max(maximum,float(np.max(np.linalg.norm(points-xyz[frames],axis=1))))
            if len(sol.t_events[0]):
                after_floor += int(np.sum(elapsed>sol.t_events[0][0]+1e-6))
        if seam:
            join_errors.append(float(np.linalg.norm(sol.sol(horizon)[:3]-launches[j+1,:3])))
    minimum = float(np.min(xyz[finite,2])) if finite.any() else None
    assert maximum<2e-5 and max(join_errors,default=0.)<2e-5
    assert after_floor==0 and (minimum is None or minimum>=-1e-6)
    return dict(exported_frames=int(finite.sum()), supported_adjacent_joins=len(join_errors),
                maximum_join_error_m=max(join_errors,default=0.), maximum_ode_error_m=maximum,
                minimum_exported_height_m=minimum, exported_after_ground=after_floor)


def main():
    base = ROOT/"results/stage75/real"
    seal = json.loads((base/"seal.json").read_text())["sha256"]
    records = {}
    for name,digest in seal.items():
        if "/predictions/" not in name or not name.endswith(("-search.json","-audio.json","-geometry_terminal.json")):
            continue
        path = ROOT/name
        assert sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==digest
        item = json.loads(path.read_text())
        records[path.stem] = validate(item)
    assert len(records)==36
    write_json(ROOT/"results/stage75/real-dynamics-validation.json",dict(passed=True,
            protocol="Validate the SHA-256 of every search, geometry-terminal and audio prediction against the pre-scoring seal. Reintegrate each accepted release independently on source times using DOP853; check its next accepted release and all finite exported samples. Repeated arms/modes contribute repeated checks. No human event or pixel reference read.",
            fits=len(records), exported_frames=sum(r["exported_frames"] for r in records.values()),
            adjacent_verified=sum(r["supported_adjacent_joins"] for r in records.values()),
            max_join_error_m=max(r["maximum_join_error_m"] for r in records.values()),
            max_ode_error_m=max(r["maximum_ode_error_m"] for r in records.values()),
            min_exported_height_m=min(r["minimum_exported_height_m"] for r in records.values()
                                      if r["minimum_exported_height_m"] is not None),
            exported_after_ground=sum(r["exported_after_ground"] for r in records.values()), records=records))


if __name__=="__main__":
    main()
