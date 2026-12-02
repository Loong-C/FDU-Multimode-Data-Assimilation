"""Choose sparse views for average uncertainty or the worst single exposure."""
import numpy as np

from .depth7_sparse_view import choose_times, projection_jacobian, states_and_jacobian


def compare_designs(problem,likelihood,mean,weights,times,camera,clock_sd,count=3):
    reference=choose_times(problem,likelihood,mean,weights,times,camera,clock_sd,count)
    state,jac=states_and_jacobian(problem,mean[:problem.d],times,True)
    matrices=[likelihood.base.evaluate(mean[:problem.d],True,bool(i))*problem.scale for i in (0,1)]
    information=sum(w*j.T@j for w,j in zip(weights,matrices))
    d=problem.d+int(clock_sd>0)
    cov=np.zeros((d,d))
    cov[:problem.d,:problem.d]=np.linalg.inv(information)
    target=np.zeros((len(times),3,d))
    target[:,:,:problem.d]=jac*problem.scale
    dp=projection_jacobian(camera,state[:,:3])
    extra=np.zeros((len(times),2,d))
    extra[:,:,:problem.d]=dp@(jac*problem.scale)
    if clock_sd:
        cov[-1,-1]=1.
        extra[:,:,-1]=np.einsum("nij,nj->ni",dp,state[:,3:])*clock_sd
    def summary(matrix):
        variance=np.einsum("tad,de,tae->t",target,matrix,target)
        return dict(mean_position_variance_m2=float(variance.mean()),
                    maximum_position_variance_m2=float(variance.max()),
                    maximum_variance_time_s=float(times[np.argmax(variance)]))
    def augment(matrix,index):
        h=extra[index]
        return matrix-matrix@h.T@np.linalg.solve(np.eye(2)+h@matrix@h.T,h@matrix)
    selected,curve=[],[summary(cov)]
    remaining=reference["all_candidate_indices"].copy()
    current=cov.copy()
    for _ in range(count):
        candidates=[]
        for i in remaining:
            updated=augment(current,i)
            out=summary(updated)
            candidates.append((out["maximum_position_variance_m2"],i,updated,out))
        _,index,current,out=min(candidates,key=lambda r:r[0])
        selected.append(index)
        remaining.remove(index)
        curve.append(out)
    base=cov.copy()
    reference_curve=[summary(base)]
    for i in reference["indices"]:
        base=augment(base,i)
        reference_curve.append(summary(base))
    return dict(mean=dict(indices=reference["indices"],times_s=reference["times_s"],curve=reference_curve),
                worst=dict(indices=selected,times_s=times[selected].tolist(),curve=curve))
