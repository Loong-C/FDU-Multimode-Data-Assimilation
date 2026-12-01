"""Independent finite differences and scalar/vector cost equality for the new observations."""
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import create_case
from badminton.depth3_body import BodyReach
from badminton.flight import DEFAULT_DRAG
from badminton.rally import _RallyProblem
from badminton.reconstruct import write_json
from scripts.depth3_rally_body import generate_packets
from scripts.depth3_rally_receiver import sensor
from scripts.depth3_rally_develop import OUT


def check(seed):
    case=create_case(seed,"manual_clean")
    p=_RallyProblem(case.camera,case.observations,case.fit_mask,True,"fixed",DEFAULT_DRAG,False,False,None)
    fixed,_=sensor(case,False)
    vector,_=sensor(case,True)
    observed,_labels,_sign=generate_packets(case)
    poses=[BodyReach(case.camera,case.observations.feet_xy_m,observed,moment=True,vector_residual=v)
           for v in (False,True)]
    x=p.x0
    def receiver(measurement,q,derivative):
        _,_,contacts,jac=p.evaluate(q,derivative)
        return np.atleast_2d(measurement.evaluate(p,q,contacts,jac,derivative)) if derivative else np.atleast_1d(
            measurement.evaluate(p,q,contacts,jac,False))
    rows=[]
    for key,measurement in vector.items():
        val=receiver(measurement,x,False)
        base=receiver(fixed[key],x,False)
        actual=receiver(measurement,x,True)
        h=np.eye(len(x))*1e-6
        fd=np.stack([(receiver(measurement,x+e,False)-receiver(measurement,x-e,False))/(2e-6) for e in h],axis=-1)
        rows.append(dict(seed=seed,method=key,squared_cost_gap=float(abs(val@val-base@base)),
                         jacobian_max_absolute=float(np.max(abs(actual-fd)))))
    pos=p.evaluate(x,False)[2]
    if poses[0].groups:
        base=poses[0](pos)[1]
        ids,val,actual=poses[1](pos)
        fd=np.stack([(poses[1](pos+e)[1]-poses[1](pos-e)[1])/(2e-6) for e in np.eye(3)*1e-6],axis=-1)
        rows.append(dict(seed=seed,method="body",squared_cost_gap=float(abs(val@val-base@base)),
                         jacobian_max_absolute=float(np.max(abs(actual-fd)))))
    return rows


if __name__=="__main__":
    with threadpool_limits(limits=1):
        rows=[r for seed in (87001,87012,87018) for r in check(seed)]
    assert max(r["squared_cost_gap"] for r in rows)<1e-10
    assert max(r["jacobian_max_absolute"] for r in rows)<3e-4
    write_json(OUT/"auxiliary-jacobian.json",rows)
