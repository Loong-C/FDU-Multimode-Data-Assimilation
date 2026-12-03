"""Training-only refinement of existing positive membership and peak timing."""
import copy
import numpy as np
from scipy.special import expit


def filter_positive_timing(times_s, projected_frames, groups, bounds_s, *, radius_s=.05):
    """Keep existing members whose isolated outputs meet their contact bounds.

    No new positive or negative members are invented. Every event must retain
    support; otherwise preparation raises rather than dropping the event. Bounds
    can be existing points or closed uncertainty intervals. Returned comparisons
    rank the retained members above removed timing alternatives of the same
    event; the alternatives are not labeled as physical non-contacts.
    """
    t=np.asarray(times_s,float);p=np.asarray(projected_frames);bounds=np.asarray(bounds_s,float)
    if (t.ndim!=1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t)<=0)
            or p.shape!=t.shape or not np.issubdtype(p.dtype,np.integer) or p.min() < -1 or p.max()>=len(t)
            or not groups or bounds.shape!=(len(groups),2) or not np.isfinite(bounds).all()
            or np.any(bounds[:,0]>bounds[:,1]) or not np.isfinite(radius_s) or radius_s<=0):
        raise ValueError('Expected native clocks, projections and existing positive event bounds')
    result=[];pairs=[];seen=set()
    for i,(group,bound) in enumerate(zip(groups,bounds)):
        members=np.asarray(group['frames'])
        if (members.ndim!=1 or not len(members) or not np.issubdtype(members.dtype,np.integer)
                or members.min()<0 or members.max()>=len(t) or np.any(np.diff(members)<=0)
                or seen.intersection(members.tolist())):
            raise ValueError('Expected disjoint ordered positive groups')
        seen.update(members.tolist());distance=np.full(len(members),np.inf);valid=p[members]>=0
        distance[valid]=np.maximum(0,np.maximum(bound[0]-t[p[members[valid]]],t[p[members[valid]]]-bound[1]))
        keep=distance<=radius_s+1e-9;good=members[keep].tolist();bad=members[~keep].tolist()
        if not good:raise ValueError(f'Positive event {i} would lose all timing support')
        revised=copy.deepcopy(group);revised['frames']=good;result.append(revised)
        if bad:pairs.append(dict(group_index=i,aligned_frames=good,misaligned_frames=bad,output_interval_s=bound.tolist()))
    return dict(positive_groups=result,timing_pairs=pairs,removed_members=sum(len(p['misaligned_frames']) for p in pairs))


def positive_timing_objective(correction, base_logits, aligned, misaligned, *, coefficient=.05):
    """Weighted softplus(max misaligned - max aligned) and local derivatives.

    Equal maxima share gradients. The diagonal curvature is a fitting surrogate
    at ties and omits cross-coordinate Hessian terms; full-loss backtracking is
    required. No absolute negative label or arbitrary logit margin is imposed.
    """
    d=np.asarray(correction,float);base=np.asarray(base_logits,float)
    if (d.ndim!=1 or not len(d) or base.shape!=d.shape or not np.isfinite(d).all()
            or not np.isfinite(base).all() or not np.isfinite(coefficient) or coefficient<0):
        raise ValueError('Expected finite matching logits and a nonnegative coefficient')
    logits=base+d;packed=[]
    for group in (aligned,misaligned):
        ids,valid,w=(np.asarray(group[k]) for k in ('indices','valid','weights'))
        if (ids.ndim!=2 or not len(ids) or not np.issubdtype(ids.dtype,np.integer)
                or valid.shape!=ids.shape or valid.dtype!=bool or not valid.any(axis=1).all()
                or ids.min()<0 or ids.max()>=len(d) or w.shape!=(len(ids),)
                or not np.isfinite(w).all() or (w<=0).any()):
            raise ValueError('Expected supported aligned/misaligned groups')
        values=np.where(valid,logits[ids],-np.inf);peaks=values.max(axis=1)
        selected=valid&(values==peaks[:,None]);responsibility=selected/selected.sum(axis=1)[:,None]
        packed.append((ids,valid,w,peaks,responsibility))
    a,b=packed
    if not np.array_equal(a[2],b[2]):raise ValueError('Timing pair weights must agree')
    if any(set(ai[av].tolist())&set(bi[bv].tolist()) for ai,av,bi,bv in zip(a[0],a[1],b[0],b[1])):
        raise ValueError('Timing pair members must be disjoint')
    difference=b[3]-a[3];scale=coefficient*a[2]/a[2].sum();probability=expit(difference)
    loss=float(np.dot(scale,np.logaddexp(0,difference)));gradient=np.zeros(len(d));curvature=np.zeros(len(d))
    for sign,(ids,valid,w,peaks,responsibility) in ((-1,a),(1,b)):
        g=(sign*scale*probability)[:,None]*responsibility
        h=(scale*probability*(1-probability))[:,None]*responsibility
        np.add.at(gradient,ids[valid],g[valid]);np.add.at(curvature,ids[valid],h[valid])
    return loss,gradient,curvature
