"""Re-integrate published broadcasts independently of the fitter and check wrist gradients."""
import json

import numpy as np
from scipy.integrate import solve_ivp

from badminton.camera import Camera
from badminton.court import net_height
from badminton.depth_broadcast import WristReach
from badminton.flight import GRAVITY
from badminton.reconstruct import write_json
from scripts.depth_broadcast_features import CFG, OUT, read_json


def check():
    largest=seam=gradient=0.
    count=frames=eligible=0
    min_clearance=np.inf
    for tag in CFG["rallies"]:
        feat=read_json(OUT/"features"/(tag+".json"))
        for mode in CFG["methods"]:
            fit=read_json(OUT/"fits"/f"{tag}-{mode}.json")
            assert feat["video_sha256"]==fit["video_sha256"]
            assert all(i%4!=2 for i in fit["fit_frame_ids"])
            tau=np.array(fit["contact_times_s"])
            states=np.array(fit["launches"])
            clock=np.array(fit["times_s"])
            xyz=np.array(fit["position_m"],float)
            good=np.isfinite(xyz).all(axis=1)
            assert np.array_equal(good,np.array(fit["frame_status"])=="ok")
            owner=np.searchsorted(tau,clock,side="right")-1
            for j,state in enumerate(states):
                query=good & (owner==j)
                ts=clock[query]-tau[j]
                stop=tau[j+1]-tau[j] if j+1<len(tau) else max(max(ts,default=0.),.001)
                k=fit["k_m_inv"][j]

                def ode(t,s):
                    v=s[3:]
                    return np.r_[v,-k*np.linalg.norm(v)*v-[0.,0.,GRAVITY]]
                def net(t,s):
                    return s[0]
                ref=solve_ivp(ode,(0.,stop),state,dense_output=True,events=net,method="DOP853",rtol=1e-11,atol=1e-12)
                assert ref.success
                if len(ts):
                    largest=max(largest,np.max(np.linalg.norm(ref.sol(ts)[:3].T-xyz[query],axis=1)))
                    frames+=len(ts)
                if j+1<len(tau):
                    seam=max(seam,np.linalg.norm(ref.sol(stop)[:3]-states[j+1,:3]))
                    if mode=="feasible_passage" and j>=int(feat["left_censored"]):
                        assert len(ref.y_events[0])==1
                        y,z=ref.y_events[0][0,1:3]
                        clearance=z-net_height(y)
                        assert np.isfinite(clearance) and clearance>=CFG["net_margin_m"]-.0001
                        eligible+=1
                        min_clearance=min(clearance,min_clearance)
                count+=1
            if mode=="wrist_reach":
                reach=WristReach(Camera.from_dict(fit["camera"]),feat["rows"],CFG)
                # An off-centre probe tests non-zero and zero branches together.
                p=states[:,:3]+np.array([.73,-.61,.57])
                _,_,deriv=reach(p)
                for j in range(3):
                    step=np.zeros_like(p)
                    step[:,j]=1e-5
                    diff=(reach(p+step)[1]-reach(p-step)[1])/2e-5
                    gradient=max(gradient,np.max(abs(diff-deriv[:,j]),initial=0))
    assert largest<.0001 and seam<.0001 and gradient<1e-5 and eligible==48
    return dict(fits=len(CFG["methods"])*len(CFG["rallies"]),launches=count,source_frame_predictions=frames,
                max_independent_integration_difference_m=float(largest),max_seam_m=float(seam),
                max_cartesian_wrist_gradient_difference_per_m=float(gradient),ordinary_inequalities_verified=eligible,
                lowest_verified_clearance_m=float(min_clearance))


if __name__=="__main__":
    result=check()
    write_json(OUT/"validation.json",result)
    print(json.dumps(result))
