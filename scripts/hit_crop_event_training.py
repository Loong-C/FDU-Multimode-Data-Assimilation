"""Training-only contact groups for independently cropped automatic observations."""
import numpy as np


def crop_event_groups(times, candidates, projected_frames, references, *,
                      positive_radius_s=.05, negative_guard_s=.1, negative_span_s=.22):
    """Use only references inside this crop and the crop's own output projection.

    Each candidate belongs to its nearest reference (earlier reference on a
    distance tie). Positive groups use projected visual contacts within 50 ms;
    negatives require more than 100 ms to every in-crop reference. Outside-crop
    contacts are deliberately absent: their follow-through is not a contact in
    this scoring domain. These are point-reference training targets, not new
    pixel adjudications. A reference without candidate support is reported.
    """
    t=np.asarray(times,float);c=np.asarray(candidates);p=np.asarray(projected_frames)
    refs=np.asarray(references)
    if (t.ndim!=1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t)<=0)
            or c.shape!=t.shape or c.dtype!=bool or p.shape!=t.shape
            or not np.issubdtype(p.dtype,np.integer) or p.min() < -1 or p.max()>=len(t)
            or refs.ndim!=1 or (len(refs) and (not np.issubdtype(refs.dtype,np.integer)
                or refs.min()<0 or refs.max()>=len(t) or np.any(np.diff(refs)<=0)))
            or not all(np.isfinite(v) for v in (positive_radius_s,negative_guard_s,negative_span_s))
            or positive_radius_s<=0 or negative_guard_s<positive_radius_s or negative_span_s<=0):
        raise ValueError('Expected increasing crop clock, in-crop ordered references and valid projections')
    refs=refs.astype(np.int64);ids=np.flatnonzero(c&(p>=0));positive=[];missing=[]
    distance=np.full(len(ids),np.inf);owner=np.full(len(ids),-1,np.int64)
    # A strict improvement leaves exactly equidistant candidates with the first
    # (earlier) reference, making positive event groups disjoint.
    for i,f in enumerate(refs):
        d=abs(t[p[ids]]-t[f]);take=d<distance-1e-9
        distance[take]=d[take];owner[take]=i
    for i,f in enumerate(refs):
        members=ids[(owner==i)&(distance<=positive_radius_s+1e-9)]
        if len(members):positive.append(dict(reference_frame=int(f),frames=members.tolist()))
        else:missing.append(int(f))
    neg=ids[distance>negative_guard_s+1e-9];negative=[];chunk=[]
    for f in neg:
        if chunk and (f!=chunk[-1]+1 or t[f]-t[chunk[-1]]>.050000001 or t[f]-t[chunk[0]]>negative_span_s+1e-9):
            negative.append(chunk);chunk=[]
        chunk.append(int(f))
    if chunk:negative.append(chunk)
    return dict(positive=positive,negative=negative,unrepresented_references=missing)


def sample_crop_windows(times, main_view, lengths, samples_per_length, rng, *, excluded=()):
    """Sample source windows using only automatic view/clock support, never labels."""
    t=np.asarray(times,float);view=np.asarray(main_view)
    if (t.ndim!=1 or not np.isfinite(t).all() or np.any(np.diff(t)<=0)
            or view.shape!=t.shape or view.dtype!=bool or not lengths
            or any(not isinstance(n,(int,np.integer)) or isinstance(n,(bool,np.bool_)) or n<3 for n in lengths)
            or len(set(lengths))!=len(lengths) or not isinstance(samples_per_length,(int,np.integer))
            or isinstance(samples_per_length,(bool,np.bool_)) or samples_per_length<=0):
        raise ValueError('Expected native clock, automatic camera mask and positive distinct crop lengths')
    excluded=set(map(tuple,excluded));windows=[]
    for n in lengths:
        starts=np.array([a for a in range(len(t)-n+1) if view[a:a+n].all()
            and (np.diff(t[a:a+n])<=.050000001).all() and (a,a+n) not in excluded],np.int64)
        take=np.sort(rng.choice(starts,min(samples_per_length,len(starts)),replace=False))
        windows.extend((int(a),int(a+n)) for a in take)
    return windows
