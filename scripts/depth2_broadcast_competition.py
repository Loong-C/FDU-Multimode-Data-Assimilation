"""Archive competing per-input trajectories and decompose transfer-tail displacement at fixed video times."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from badminton.posterior import flight_states
from scripts.depth2_broadcast_features import read_json,write_json
from scripts.depth2_broadcast_rgb import DEST
from scripts.depth2_broadcast_rgb_stability import run


def archive(job):
    tag,region,axis,amp,weight=job
    condition="challenge" if amp else "nominal"
    prefix=DEST/"competition"/(tag+"-"+condition)
    run((tag,region,axis,amp,weight,True),archive_prefix=prefix)


def decompose(a,b):
    t=np.array(a["times_s"])
    start=np.array(a["contact_times_s"]);other=np.array(b["contact_times_s"])
    p=np.array(a["position_m"],float);q=np.array(b["position_m"],float)
    origin=np.array(a["camera"]["center_world_m"])
    active=(t>=a["contacts"][0]["time_s"]-1e-7)&(t<=a["reviewed_terminal"]["time_s"]+1e-7)
    ids=np.flatnonzero(active&np.isfinite(p).all(1)&np.isfinite(q).all(1))
    norm=np.linalg.norm(q[ids]-p[ids],axis=1)
    largest=ids[np.argsort(norm)[-2:][::-1]]
    out=[]
    for i in largest:
        j=int(np.searchsorted(start,t[i],"right")-1)
        k=int(np.searchsorted(other,t[i],"right")-1)
        age=t[i]-start[j]
        newage=t[i]-other[k]
        u=flight_states(a["launches"][j],[age],a["k_m_inv"][j])[0]
        v=flight_states(b["launches"][k],[newage],b["k_m_inv"][k])[0]
        diff=q[i]-p[i]
        ray=(p[i]-origin)/np.linalg.norm(p[i]-origin)
        travel=u[3:]/np.linalg.norm(u[3:])
        entry=dict(frame=int(i),t_s=float(t[i]),nominal_stroke=j+1,perturbed_stroke=k+1,
                   nominal_age_s=float(age),perturbed_age_s=float(newage),delta_xyz_m=diff.tolist(),
                   nominal_speed_m_s=float(np.linalg.norm(u[3:])),perturbed_speed_m_s=float(np.linalg.norm(v[3:])),
                   signed_radial_m=float(ray@diff),transverse_m=float(np.linalg.norm(diff-ray*(ray@diff))),
                   along_nominal_velocity_m=float(travel@diff),orthogonal_nominal_velocity_m=float(np.linalg.norm(diff-travel*(travel@diff))),
                   fixed_time_difference_m=float(np.linalg.norm(diff)))
        if j==k:
            equal_age=flight_states(b["launches"][k],[age],b["k_m_inv"][k])[0,:3]
            time_effect=q[i]-equal_age
            state_effect=equal_age-p[i]
            np.testing.assert_allclose(diff,time_effect+state_effect,atol=1e-8,rtol=0)
            entry.update(hit_time_shift_s=float(other[k]-start[j]),time_vector_m=time_effect.tolist(),
                         equal_age_state_vector_m=state_effect.tolist(),time_component_m=float(np.linalg.norm(time_effect)),
                         state_component_m=float(np.linalg.norm(state_effect)),time_component_ray_m=float(ray@time_effect),
                         state_component_ray_m=float(ray@state_effect),same_stroke_at_equal_age=bool(k==len(other)-1 or other[k]+age<other[k+1]),
                         launch_position_difference_m=float(np.linalg.norm(np.array(a["launches"][j][:3])-b["launches"][k][:3])),
                         launch_velocity_difference_m_s=float(np.linalg.norm(np.array(a["launches"][j][3:])-b["launches"][k][3:])))
        out.append(entry)
    return out


if __name__=="__main__":
    challenge=read_json(DEST/"transfer-tail.json")["best"]
    tags=["fuzhou_3_07_05","fuzhou_3_02_00","bangkok_1_03_02","victor"]
    w=read_json(DEST/"selection.json")["weight"]
    jobs=[(tag,"global",0,0,w) for tag in tags]
    tag=challenge["tag"]
    jobs.append((tag,challenge["region"],"uv".index(challenge["axis"]),challenge["amplitude_px"],w))
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(archive,jobs))
    prefix=DEST/"competition"
    trials={kind:read_json(prefix/(tag+"-"+kind+"-selected.json")) for kind in ("nominal","challenge")}
    alt=read_json(prefix/(tag+"-challenge-alternative.json"))
    scores=dict(fixed_video_times=decompose(trials["nominal"],trials["challenge"]),
                same_challenged_data_different_start=decompose(alt,trials["challenge"]),
                decomposition="At fixed video time, delta = (challenged at its actual age minus challenged at nominal flight age) + (challenged at nominal age minus nominal at nominal age). The former changes elapsed time at fixed challenged dynamics. The latter includes changed contact origin and launch velocity. Radial direction and velocity use the nominal comparison state. Norms need not add.")
    write_json(prefix/"decomposition.json",scores)
    print(scores["fixed_video_times"])
