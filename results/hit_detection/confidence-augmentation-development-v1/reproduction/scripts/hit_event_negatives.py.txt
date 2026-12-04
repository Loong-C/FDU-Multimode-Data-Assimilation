"""Training-only negative bags outside a protected contact-time neighborhood."""
import numpy as np


def guarded_negative_bags(times_s, reference_frames, candidates, loss_mask,
                          positive_bags, projected_frames, *, guard_s=.1, span_s=.22):
    """Group known candidates whose projected output is farther than guard_s.

    Existing positive bags are never relabeled. All supplied references protect
    their neighborhoods, even when their own frame is excluded from supervision.
    The projection must stay in the same candidate/supervision run. No new
    negatives are inferred outside loss_mask, across cuts or >50 ms clock gaps.
    """
    t=np.asarray(times_s,dtype=float);refs=np.asarray(reference_frames)
    c,m,p=np.asarray(candidates),np.asarray(loss_mask),np.asarray(projected_frames)
    n=len(t)
    if (t.ndim!=1 or not np.isfinite(t).all() or np.any(np.diff(t)<=0)
            or refs.ndim!=1 or not np.issubdtype(refs.dtype,np.integer) or np.any(np.diff(refs)<=0)
            or (len(refs) and (refs.min()<0 or refs.max()>=n))
            or c.shape!=(n,) or c.dtype!=bool or m.shape!=(n,) or m.dtype!=bool
            or p.shape!=(n,) or not np.issubdtype(p.dtype,np.integer)
            or (len(p) and (p.min()<-1 or p.max()>=n))
            or not np.isfinite(guard_s) or guard_s<=0 or not np.isfinite(span_s) or span_s<=0):
        raise ValueError('Expected native clocks, reference frames, masks and projected frame indices')
    occupied=np.zeros(n,bool)
    for bag in positive_bags:
        frames=np.asarray(bag['frames'])
        if (frames.ndim!=1 or not np.issubdtype(frames.dtype,np.integer) or not len(frames)
                or np.any(np.diff(frames)<=0) or frames.min()<0 or frames.max()>=n
                or not (c[frames]&m[frames]).all() or occupied[frames].any()):
            raise ValueError('Positive bags must have disjoint supervised candidate frames')
        occupied[frames]=True
    rows=np.flatnonzero(c&m);bags=[]
    if not len(rows):return bags
    cuts=np.flatnonzero((np.diff(rows)>1)|(np.diff(t[rows])>.050000001))+1
    for run in np.split(rows,cuts):
        possible=run[(p[run]>=run[0])&(p[run]<=run[-1])&~occupied[run]]
        if not len(possible):continue
        if len(refs):
            out=t[p[possible]];hi=np.searchsorted(t[refs],out).clip(0,len(refs)-1);lo=np.maximum(hi-1,0)
            distance=np.minimum(abs(out-t[refs[lo]]),abs(out-t[refs[hi]]))
            possible=possible[distance>guard_s+1e-9]
        if not len(possible):continue
        for segment in np.split(possible,np.flatnonzero(np.diff(possible)>1)+1):
            bins=np.floor((t[segment]-t[segment[0]])/span_s+1e-9).astype(int)
            for bag in np.split(segment,np.flatnonzero(np.diff(bins)>0)+1):bags.append(bag.tolist())
    return bags
