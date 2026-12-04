"""Training-only local amendments using previously confirmed contact references."""
import copy
import numpy as np


def revise_contact_groups(times_s, candidates, loss_mask, projected_frames,
                          positive_groups, negative_groups, ranking_pairs, revisions,
                          *, positive_radius_s=.05, negative_guard_s=.1):
    """Replace specified old targets and add confirmed point/interval groups.

    Revisions contain an id, a closed output-time interval, and explicit old
    departure anchors to retire. New positives use existing isolated decoder
    projections; they may extend supervision only at those positive candidates.
    Existing negatives are removed near revised contacts and never expanded.
    Interval endpoints may lie outside a cropped record; no midpoint is made.
    Old local ranking pairs touching a retired positive or a protected negative
    are dropped rather than assigning an exact time to a new interval.
    """
    t=np.asarray(times_s,float);c=np.asarray(candidates);mask=np.asarray(loss_mask);p=np.asarray(projected_frames)
    n=len(t)
    if (t.ndim!=1 or not np.isfinite(t).all() or np.any(np.diff(t)<=0)
            or c.shape!=(n,) or c.dtype!=bool or mask.shape!=(n,) or mask.dtype!=bool
            or p.shape!=(n,) or not np.issubdtype(p.dtype,np.integer)
            or (n and (p.min() < -1 or p.max() >= n))
            or not np.isfinite(positive_radius_s) or positive_radius_s<=0
            or not np.isfinite(negative_guard_s) or negative_guard_s<positive_radius_s):
        raise ValueError('Expected native clocks, boolean masks and valid output projections')
    def check_frames(frames,known=True):
        frames=np.asarray(frames)
        if (frames.ndim!=1 or not len(frames) or not np.issubdtype(frames.dtype,np.integer)
                or np.any(np.diff(frames)<=0) or frames.min()<0 or frames.max()>=n
                or not c[frames].all() or (known and not mask[frames].all())):
            raise ValueError('Expected ordered nonempty known candidate groups')
        return frames
    occupied=np.zeros(n,bool)
    for group in positive_groups:
        ids=check_frames(group['frames'])
        if occupied[ids].any():raise ValueError('Original positive groups must be disjoint')
        occupied[ids]=True
    for group in negative_groups:check_frames(group)
    for pair in ranking_pairs:
        check_frames(pair['positive_frames']);check_frames(pair['negative_frames'])
    bounds=[];retired=set();ids_seen=set()
    for revision in revisions:
        interval=np.asarray(revision['output_interval_s'],float)
        old=np.asarray(revision['retire_reference_frames'])
        if (not isinstance(revision['id'],str) or not revision['id'] or revision['id'] in ids_seen
                or interval.shape!=(2,) or not np.isfinite(interval).all() or interval[1]<interval[0]
                or old.ndim!=1 or (len(old) and (not np.issubdtype(old.dtype,np.integer) or old.min()<0 or old.max()>=n))):
            raise ValueError('Expected unique revisions with finite ordered interval endpoints')
        bounds.append(interval);ids_seen.add(revision['id']);retired.update(old.tolist())
    old_kept=[copy.deepcopy(b) for b in positive_groups if b['reference_frame'] not in retired]
    unchanged_frames={f for b in old_kept for f in b['frames']}
    available=np.flatnonzero(c&(p>=0));positive=[];protected=np.zeros(n,bool);new_members=set();missing=[]
    # Existing automatic candidate/clock domains stay distinct within each new group.
    run_id=np.full(n,-1,int);source_rows=np.flatnonzero(c)
    for i,run in enumerate(np.split(source_rows,np.flatnonzero((np.diff(source_rows)>1)|(np.diff(t[source_rows])>.050000001))+1)):
        run_id[run]=i
    for revision,interval in zip(revisions,bounds):
        distance=np.maximum(0,np.maximum(interval[0]-t[p[available]],t[p[available]]-interval[1]))
        protected[available[distance<=negative_guard_s+1e-9]]=True
        frames=available[distance<=positive_radius_s+1e-9]
        if set(frames).intersection(unchanged_frames) or set(frames).intersection(new_members):
            raise ValueError('Revised positives overlap another contact; explicit ownership is required')
        if len(frames) and len(np.unique(run_id[frames]))!=1:
            raise ValueError('A new group spans separate candidate/clock domains')
        if not len(frames):missing.append(revision['id']);continue
        new_members.update(frames.tolist())
        positive.append(dict(revision_id=revision['id'],output_interval_s=interval.tolist(),frames=frames.tolist()))
    kept_negative=[];removed_negative=[]
    for group in negative_groups:
        ids=np.asarray(group,int);keep=~protected[ids];removed_negative.extend(ids[~keep].tolist())
        ids=ids[keep]
        for segment in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1):
            if len(segment):kept_negative.append(segment.tolist())
    kept_ranking=[];dropped_ranking=[]
    for pair in ranking_pairs:
        if pair['reference_frame'] in retired or protected[np.asarray(pair['negative_frames'],int)].any():
            dropped_ranking.append(pair['reference_frame'])
        else:kept_ranking.append(copy.deepcopy(pair))
    added=sorted(f for f in new_members if not mask[f])
    effective=mask.copy();effective[added]=True
    return dict(positive_groups=old_kept+positive,negative_groups=kept_negative,ranking_pairs=kept_ranking,
        added_supervised_candidate_frames=added,retired_reference_frames=sorted(retired),
        removed_negative_frames=sorted(set(removed_negative)),dropped_ranking_reference_frames=dropped_ranking,
        unrepresented_revisions=missing,effective_loss_mask=effective)
