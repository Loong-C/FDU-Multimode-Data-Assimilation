"""Visual-only racket-event candidates from raw centre turns and player proximity.

This module consumes no annotation files. The same pixels used to form turns
are also used in trajectory fitting. The proposed time windows therefore
supply segmentation candidates, without another independent turn likelihood.
"""
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .observations import ContactWindow
from .video_players import _floor


@dataclass(frozen=True)
class VisualHit:
    window: ContactWindow
    confidence: float
    side: int | None
    feet_xy_m: np.ndarray
    frame: int


def _velocity(t,xy,p,anchor):
    dt=t-anchor
    wt=np.maximum(.12,p)*np.exp(-np.abs(dt)/.14)
    def slope(w):
        centre=np.average(dt,weights=w)
        z=dt-centre
        return np.sum((w*z)[:,None]*xy,axis=0)/max(np.sum(w*z*z),1e-10)
    # A second pass downweights one-frame false locations before calculating turns.
    v=slope(wt)
    c=np.average(xy-dt[:,None]*v,weights=wt,axis=0)
    errors=np.linalg.norm(xy-c-dt[:,None]*v,axis=1)
    w=wt*np.minimum(1.,max(3.,1.6*np.median(errors))/np.maximum(errors,1e-8))
    v=slope(w)
    return v,np.average(xy-dt[:,None]*v,weights=w,axis=0)


def _proximity(point,frame,feet,quality,camera,size,valid_range):
    w,h=size
    best=(.0,None,np.full(2,np.nan))
    for side in range(2):
        a,b=valid_range
        local=np.flatnonzero(np.isfinite(feet[a:b,side]).all(axis=1))
        if not len(local):
            continue
        ix=int(a+local[np.argmin(abs((a+local)-frame))])
        f=feet[ix,side]
        floor=_floor(camera,f) if camera is not None else None
        if floor is not None:
            reach=camera.project([[*floor,.18],[*floor,3.60]])
            extent=np.linalg.norm(reach[1]-reach[0])
            lateral=max(.026*w,.31*extent)
        else:
            extent=h*(.24 if side else .15)
            reach=np.array([f+[0,-.06*extent],f+[0,-1.8*extent]])
            lateral=max(.03*w,.55*extent)
        segment=reach[1]-reach[0]
        nearest=reach[0]+segment*np.clip(np.dot(point-reach[0],segment)/(np.dot(segment,segment)+1e-9),0,1)
        relative=(point-nearest)/lateral
        strength=np.exp(-.5*min(36.,np.dot(relative,relative)))*(.72+.28*quality[ix,side])
        if strength>best[0]:
            best=(strength,side,floor if floor is not None else np.full(2,np.nan))
    return best


def detect_hits(times_s,uv,feet_px,player_confidence,camera=None,*,ball_confidence=None,main_view=None,image_size=None,
                return_pool=False):
    """Frozen Stage 7 selections; return_pool additionally returns the Stage 7.5 proposal pool."""
    t=np.asarray(times_s,float);xy=np.asarray(uv,float);feet=np.asarray(feet_px,float)
    q=np.asarray(player_confidence,float);n=len(t)
    if t.ndim!=1 or xy.shape!=(n,2) or feet.shape!=(n,2,2) or q.shape!=(n,2) or np.any(np.diff(t)<=0):
        raise ValueError("Aligned increasing timestamps, pixel pairs and two player tracks are required")
    if n<4:
        return ([], []) if return_pool else []
    view=np.ones(n,bool) if main_view is None else np.asarray(main_view,bool)
    conf=np.ones(n) if ball_confidence is None else np.asarray(ball_confidence,float)
    if view.shape!=(n,) or conf.shape!=(n,):
        raise ValueError("Confidence and the view mask must be per frame")
    size=camera.image_size if camera is not None else image_size or (1280,720)
    w,h=size
    frame_dt=float(np.median(np.diff(t))); scale=1280./w
    visible=np.isfinite(xy).all(1)&np.isfinite(conf)&(conf>0)&view
    score=np.zeros(n); support={}; cues={}; defect=np.zeros(n)
    for i in np.flatnonzero(view):
        a=np.searchsorted(t,t[i]-.16); b=np.searchsorted(t,t[i]+.16,side="right")
        # No estimation across a broadcast cut, including runs with no detections.
        if not np.all(view[a:b]):
            continue
        left=np.flatnonzero(visible[a:i+1])+a
        right=np.flatnonzero(visible[i:b])+i
        if len(left)<2 or len(right)<2 or t[right[0]]-t[left[-1]]>.12:
            continue
        v0,p0=_velocity(t[left],xy[left],conf[left],t[i])
        v1,p1=_velocity(t[right],xy[right],conf[right],t[i])
        point=(p0+p1)/2
        # Ignore a jump between unrelated detections if the two extrapolated centres disagree by more than a racket reach.
        agreement=np.exp(-np.linalg.norm(p0-p1)*scale/42.)
        mag0,mag1=np.linalg.norm(v0),np.linalg.norm(v1)
        angle=np.dot(v0,v1)/max(mag0*mag1,1e-9)
        jump=np.linalg.norm(v1-v0)*scale/30.
        strength=(1.-np.exp(-jump/10.))*(.42+.58*(1-angle)/2)
        if mag0*scale<80 and mag1*scale>105:
            strength=max(strength,.62*(1-np.exp(-mag1*scale/190.)))
        prox,side,floor=_proximity(point,i,feet,q,camera,size,(a,b))
        spatial=(.18+.82*prox) if side is not None else .48
        score[i]=strength*spatial*agreement
        support[i]=(side,floor,left[-1],right[0],"visual ball turn and tracked player")
        if return_pool:
            cues[i]=dict(turn_cos=float(angle),speed_change_px_s=float(np.linalg.norm(v1-v0)),
                         reach_score=float(prox),leg_disagreement_px=float(np.linalg.norm(p0-p1)))
            # A large speed change along the same direction can occur on a steep/depth-dominated stroke.
            defect[i]=(1-np.exp(-jump/12.))*agreement*(.50+.50*prox)
    distance=max(2,round(.22/frame_dt))
    peaks=list(find_peaks(score,height=.21,distance=distance,prominence=.045)[0])
    # A ball can first become visible at service, or already inbound in a trimmed clip.
    # Offer an onset only when outgoing motion begins near a detected player.
    vis=np.flatnonzero(visible)
    if len(vis)>=3:
        first=int(vis[0])
        a=first;b=min(n,np.searchsorted(t,t[first]+.19,side="right"))
        leg=vis[vis<b]
        if len(leg)>=3 and np.all(view[a:b]):
            v,p0=_velocity(t[leg],xy[leg],conf[leg],t[first])
            prox,side,floor=_proximity(p0,first,feet,q,camera,size,(a,b))
            if np.linalg.norm(v)*scale>90 and prox>.57 and (not peaks or t[peaks[0]]-t[first]>.23):
                score[first]=.46*prox;support[first]=(side,floor,first,first,"visual motion onset near player, first hit uncertain")
                if return_pool:
                    cues[first]=dict(reach_score=float(prox),outgoing_speed_px_s=float(np.linalg.norm(v)))
                peaks.insert(0,first)
    selected=[]
    for i in peaks:
        side,floor,left,right,source=support[i]
        # Consecutive detections near the same player within one action are frequently deceleration after a large strike.
        if selected and side is not None and side==support[selected[-1]][0] and t[i]-t[selected[-1]]<.65:
            if score[i]>score[selected[-1]]:
                selected[-1]=i
        else:
            selected.append(i)
    hits=[]
    for i in selected:
        side,floor,left,right,source=support[i]
        radius=max(frame_dt, t[right]-t[left],(1.8-score[i])*frame_dt)
        if source.startswith("visual motion onset"):
            radius=max(radius,3*frame_dt)
        hits.append(VisualHit(ContactWindow(t[i],t[i]-radius,t[i]+radius,source),float(score[i]),side,np.asarray(floor),int(i)))
    if not return_pool:
        return hits

    proposals=[_proposal(hit,["onset"] if "onset" in hit.window.source else ["vision"],
                         cues.get(hit.frame,{}),baseline=True) for hit in hits]
    extras=[]
    for metric,height,prominence,modality in ((score,.065,.035,"vision"),(defect,.24,.09,"dynamics")):
        for i in find_peaks(metric,height=height,prominence=prominence,distance=max(1,round(.12/frame_dt)))[0]:
            side,floor,l,r,_=support[i]
            radius=max(2*frame_dt,t[r]-t[l])
            strength=float(metric[i])
            source="weak image turn" if modality=="vision" else "change in incoming/outgoing image velocity"
            hit=VisualHit(ContactWindow(t[i],t[i]-radius,t[i]+radius,source),strength,side,floor,int(i))
            extras.append(_proposal(hit,[modality],cues[i]))
    if len(vis)>=3:
        first=int(vis[0])
        leg=vis[(t[vis]<=t[first]+.25)]
        if len(leg)>=3 and view[first:leg[-1]+1].all():
            v,p=_velocity(t[leg],xy[leg],conf[leg],t[first])
            speed=float(np.linalg.norm(v))
            prox,side,floor=_proximity(p,first,feet,q,camera,size,(first,int(leg[-1])+1))
            if speed*scale>75:
                radius=max(.10,3*frame_dt)
                hit=VisualHit(ContactWindow(t[first],t[first]-radius,t[first]+radius,
                                            "first moving visible shuttle; launch time uncertain"),
                              .12+.28*prox,side,floor,first)
                extras.append(_proposal(hit,["onset"],dict(reach_score=float(prox),outgoing_speed_px_s=speed)))
    extras.extend(_gap_proposals(t,xy,conf,visible,view,feet,q,camera,size))
    # Keep every baseline candidate. Suppress nearly co-timed new nominations only within a few frames.
    for candidate in sorted(extras,key=lambda e:-e["confidence"]):
        if all(abs(candidate["time_s"]-p["time_s"])>max(frame_dt*1.05,.075) for p in proposals):
            proposals.append(candidate)
    return hits,sorted(proposals,key=lambda p:p["time_s"])


def _proposal(hit,sources,evidence,*,baseline=False):
    win=hit.window
    supported=evidence.get("reach_score",0.)>=.12
    feet=hit.feet_xy_m if supported else [None,None]
    return dict(id=f"v{hit.frame}",time_s=float(win.time_s),earliest_s=float(win.earliest_s),
                latest_s=float(win.latest_s),source=win.source,sources=sources,frame=int(hit.frame),
                confidence=float(hit.confidence),visual_confidence=float(hit.confidence),audio_confidence=0.,
                side=int(hit.side) if hit.side is not None and supported else None,
                feet_xy_m=[float(v) if v is not None and np.isfinite(v) else None for v in feet],
                audio_time_s=None,audio_sigma_s=None,baseline=baseline,evidence=evidence)


def _gap_proposals(t,xy,conf,visible,view,feet,q,camera,size):
    """Extrapolate separately from either side; competing hypothetical contacts may share an occlusion."""
    seen=np.flatnonzero(visible)
    scale=1280./size[0]
    out=[]
    for l,r in zip(seen[:-1],seen[1:]):
        duration=t[r]-t[l]
        if not .125<=duration<=1.6 or not view[l:r+1].all():
            continue
        before=seen[(t[seen]>=t[l]-.20)&(seen<=l)]
        after=seen[(t[seen]<=t[r]+.20)&(seen>=r)]
        if len(before)<2 or len(after)<2 or not view[before[0]:after[-1]+1].all():
            continue
        vi,pi=_velocity(t[before],xy[before],conf[before],t[l])
        vo,po=_velocity(t[after],xy[after],conf[after],t[r])
        bend=np.linalg.norm(vo-vi)*scale
        miss=np.linalg.norm(po-pi-duration*vi)*scale
        if bend<95 and miss<24:
            continue
        # Extrapolations that meet near either player are better localized; side/feet stay
        # unknown if neither player is reachable. No synthetic centre enters trajectory fitting.
        possible=[]
        for i in range(l+1,r):
            inbound=pi+vi*(t[i]-t[l])
            outbound=po+vo*(t[i]-t[r])
            err=float(np.linalg.norm(inbound-outbound))
            a=np.searchsorted(t,t[i]-.10); b=np.searchsorted(t,t[i]+.10,side="right")
            prox,side,floor=_proximity(.5*(inbound+outbound),i,feet,q,camera,size,(a,b))
            strength=(.18+.38*prox)*np.exp(-min(err*scale/110.,4))
            possible.append((float(strength),int(i),side,floor,err,float(prox)))
        chosen=[]
        for strength,i,side,floor,err,prox in sorted(possible,key=lambda x:-x[0]):
            if any(abs(t[i]-t[j])<.32 for j in chosen):
                continue
            radius=min(.22,max(.07,.45*duration))
            hit=VisualHit(ContactWindow(t[i],max(t[l],t[i]-radius),min(t[r],t[i]+radius),
                                        "occlusion with inconsistent flanking motion"),
                          strength,side,floor,i)
            out.append(_proposal(hit,["gap"],dict(gap_frames=[int(l),int(r)],gap_s=float(duration),
                                                  speed_change_px_s=float(bend/scale),
                                                  leg_disagreement_px=err,reach_score=prox)))
            chosen.append(i)
            if len(chosen)>=(2 if duration>=.65 else 1):
                break
    return out
