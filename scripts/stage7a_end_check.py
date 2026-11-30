"""Score an inferred terminal candidate without passing the generator's event into the classifier."""
import numpy as np
from dataclasses import asdict
from badminton.forward import virtual_camera
from badminton.rally_end import infer_end
from badminton.reconstruct import ROOT, write_json
from scripts.stage7a_simulation import CONFIG,generate


def main():
    results=[]
    for mode in CONFIG["scenarios"]:
        for seed in CONFIG["seeds"]:
            s,truth=generate(seed,mode)
            candidate=infer_end(s.camera,s.t,s.uv,s.contacts[-1].time_s,training=~s.hold)
            changed=s.uv.copy()
            changed[s.hold]=[-1e5,1e5]
            assert candidate==infer_end(s.camera,s.t,changed,s.contacts[-1].time_s,training=~s.hold)
            results.append(dict(scenario=mode,seed=seed,reference_event=s.terminal,
                                reference_time_s=float(truth.times[-1]),**asdict(candidate)))
    camera=virtual_camera()
    t=np.arange(25)/25
    visibility={}
    for tag,origin,step,start_after in (("out_of_view",[1100.,420.],[11.,0.],16),
                                       ("interruption",[650.,350.],[6.,0.],12)):
        uv=origin+np.arange(len(t))[:,None]*np.array(step)
        uv[start_after:]=np.nan
        c=infer_end(camera,t,uv,0)
        assert c.kind==tag
        visibility[tag]=asdict(c)
    # A short internal hole alone must not terminate a recovered trajectory.
    uv=np.c_[500.+250.*t,300.+30.*t]
    uv[5:12]=np.nan
    assert infer_end(camera,t,uv,0.).kind=="unknown"
    out=ROOT/"results/stage7a/terminal"
    out.mkdir(exist_ok=True,parents=True)
    write_json(out/"validation.json",dict(cases=results,visibility=visibility,resumed_after_gap=True,
               changed_holdouts_left_candidates_identical=True))


if __name__=="__main__":
    main()
