"""Post-seal audits for body observations and DOP853 free-flight reconstruction."""
import json

import numpy as np
from matplotlib.figure import Figure
from scipy.integrate import solve_ivp

from badminton.camera import Camera
from badminton.depth2_broadcast_pose import BodyContact
from badminton.flight import GRAVITY
from scripts.depth2_broadcast import CFG,OUT,ROOT,digests,read_json,source,write_json
from scripts.depth2_broadcast_features import archive_hash


def model_audit(selected):
    records={}
    max_xyz=max_seam=max_grad=0.
    usable_positions=0
    for group in ("development","confirmation","external_reviewed","external_publisher_manual"):
        modes=CFG["development_methods"] if group=="development" else list(dict.fromkeys(["feet","wrist_v1",selected]))
        for tag in CFG[group]:
            f=read_json(OUT/"features"/(tag+".json"))
            auto,path,_,_=source(tag)
            assert archive_hash(path)==f["archive_sha256"]
            rows=f["rows"]
            record=dict(contacts=len(rows),pose_windows=sum(bool(r["wrists"]) for r in rows),
                        moving_line_windows=sum(any(w["shaft"] is not None for w in r["wrists"]) for r in rows))
            records[tag]=record
            fits={m:read_json(OUT/"fits"/f"{tag}-{m}.json") for m in modes}
            for method,fit in fits.items():
                clock=np.array(fit["times_s"])
                valid=np.isfinite(np.array(fit["position_m"],float)).all(1)
                assert not any(i%4==2 for i in fit["training_frames"])
                assert np.array_equal(valid,np.array(fit["frame_status"])=="ok")
                if not f["camera_accepted"]:
                    assert not valid.any() and fit["segment_status"]==["camera_rejected"]*len(rows)
                    continue
                xyz=np.array(fit["position_m"],float)
                tau=np.array(fit["contact_times_s"])
                states=np.array(fit["launches"])
                if method not in ("feet","wrist_v1"):
                    reach=BodyContact(Camera.from_dict(fit["camera"]),rows,method,CFG)
                    test=states[:,:3]+[.59,-.83,.31]
                    _,_,grad=reach(test)
                    for axis in range(3):
                        step=np.zeros_like(test);step[:,axis]=1e-5
                        finite=(reach(test+step)[1]-reach(test-step)[1])/2e-5
                        max_grad=max(max_grad,float(np.max(abs(finite-grad[:,axis]),initial=0)))
                owner=np.searchsorted(tau,clock,side="right")-1
                for j,theta in enumerate(states):
                    query=(owner==j)&valid
                    elapsed=clock[query]-tau[j]
                    stop=tau[j+1]-tau[j] if j+1<len(tau) else max(np.max(elapsed,initial=0),.001)
                    k=fit["k_m_inv"][j]
                    def ode(t,s):
                        v=s[3:]
                        return np.r_[v,-k*np.linalg.norm(v)*v-[0.,0.,GRAVITY]]
                    sol=solve_ivp(ode,(0,stop),theta,method="DOP853",rtol=1e-10,atol=1e-12,dense_output=True)
                    assert sol.success
                    if query.any():
                        max_xyz=max(max_xyz,np.max(np.linalg.norm(sol.sol(elapsed)[:3].T-xyz[query],axis=1)))
                        usable_positions+=int(query.sum())
                    if j+1<len(tau):
                        max_seam=max(max_seam,np.linalg.norm(sol.sol(stop)[:3]-states[j+1,:3]))
            # Compare geometric supports on identical event IDs and identical measured rays.
            pair={}
            for name in ("ball_proxy_uv","refined_uv"):
                values=[(v1[name],best[name]) for v1,best in zip(fits["wrist_v1"]["widths"],fits[selected]["widths"])
                        if v1.get(name) and best.get(name)]
                pair[name]=dict(n=len(values),feet=[a["foot_m"] for a,b in values],
                                old=[a["person_m"] for a,b in values],selected=[b["person_m"] for a,b in values])
            record["paired_ray_widths"]=pair
    assert max_xyz<1e-4 and max_seam<1e-4 and max_grad<1e-5
    return dict(cases=records,verified_positions=usable_positions,maximum_integration_difference_m=float(max_xyz),
                maximum_continuity_difference_m=float(max_seam),maximum_local_gradient_error_per_m=float(max_grad))


def plot(selected):
    dev=read_json(OUT/"development.json")["pooled"]
    confirm=read_json(OUT/"confirmation.json")["groups"]
    groups=[dev]+[confirm[g]["pooled"] for g in ("confirmation","external_reviewed","external_publisher_manual")]
    labels=["Fuzhou (dev)","Bangkok","match1*","BFMD"]
    fig=Figure(figsize=(10,4),layout="constrained")
    ax,bx=fig.subplots(1,2)
    for i,(method,title,col) in enumerate((("feet","Feet","#9ca79d"),("wrist_v1","Image wrists","#52677e"),
                                            (selected,"Selected on Fuzhou","#bb512e"))):
        pos=np.arange(4)+(i-1)*.23
        ax.bar(pos,[g[method]["net"].get("above_net",0)/sum(g[method]["net"].values()) for g in groups],
               width=.22,label=title,color=col)
        bx.bar(pos,[g[method]["ray_sd_median_m"] if g[method]["ray_sd_median_m"] is not None else np.nan for g in groups],
               width=.22,color=col)
    for axis in (ax,bx):
        axis.set_xticks(range(4),labels)
        axis.tick_params(axis="x",labelsize=9)
    ax.set(ylabel="Above-net / all expected return intervals",ylim=(0,1.02))
    ax.legend(fontsize=8)
    bx.set(ylabel="Conditional contact range SD (m), supported hits")
    fig.savefig(OUT/"cross-match.png",dpi=150)


if __name__=="__main__":
    seal=read_json(OUT/"selection.json")
    assert seal["sha256"]==digests()
    assert read_json(OUT/"confirmation.json")["selection_sha256"]==archive_hash(OUT/"selection.json")
    report=model_audit(seal["chosen"])
    write_json(OUT/"validation.json",report)
    plot(seal["chosen"])
    print(json.dumps({k:v for k,v in report.items() if k!="cases"}))
