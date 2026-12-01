"""Soft acoustic timing evidence and optional short-window reconstructions of raw video bundles."""
from copy import deepcopy
import numpy as np

from .event_scores import match_times
from .video_rally import solve_video_bundle


def estimate_clip_delay(visual,peaks):
    """Estimate raw audio minus image time with one-to-one strong anchors on this clip only."""
    anchors=np.array([e["time_s"] for e in visual if e["baseline"] and e["visual_confidence"]>=.25])
    strong=np.array(sorted(p["raw_time_s"] for p in peaks if p["confidence"]>=.5))
    unknown=dict(status="unresolved",delay_s=0.,sigma_s=.30/np.sqrt(3),weight=.18,
                 search_bounds_s=[-.30,.30],visual_anchors=len(anchors),strong_transients=len(strong))
    if min(len(anchors),len(strong))<3:
        return dict(unknown,pairs=0,reason="fewer than three independent strong time anchors")
    # Bound the bandwidth to a typical source frame. Each visual and acoustic event
    # can contribute at most once at a tested offset, even in clustered noise.
    differences=strong[None,:]-anchors[:,None]
    def consensus(delay):
        error=np.abs(differences-delay)
        indexes=np.argwhere(error<=.070)
        if not len(indexes):
            return 0.,[]
        order=np.argsort(error[indexes[:,0],indexes[:,1]],kind="stable")
        used_v=set();used_a=set();pairs=[];total=0.
        for v,a in indexes[order]:
            if v not in used_v and a not in used_a:
                pairs.append((int(v),int(a)))
                used_v.add(v);used_a.add(a)
                total+=np.exp(-.5*(error[v,a]/.035)**2)
        return float(total),pairs
    grid=np.linspace(-.30,.30,121)
    scores=np.array([consensus(offset)[0] for offset in grid])
    best=int(np.argmax(scores))
    _,pairs=consensus(grid[best])
    independent=scores[np.abs(grid-grid[best])>=.085]
    runner=float(independent.max())
    info=dict(pairs=len(pairs),best_grid_s=float(grid[best]),best_score=float(scores[best]),runner_up_score=runner)
    if len(pairs)<3 or np.ptp([anchors[i] for i,_ in pairs])<.75 or scores[best]<2.5 or runner>.80*scores[best]:
        return dict(unknown,**info,reason="sparse, short-span or ambiguous delay consensus")
    offsets=np.array([differences[i,j] for i,j in pairs])
    delay=float(np.median(offsets))
    jitter=float(1.4826*np.median(np.abs(offsets-delay)))
    # This is uncertainty on a NEW peak, including anchor localization, rather than
    # a standard error on the mean. A competing mode discounts existence evidence too.
    weight=float(np.clip(1.-.5*runner/scores[best],.35,.95))
    return dict(unknown,**info,status="estimated",delay_s=delay,sigma_s=max(.035,jitter),
                weight=weight,anchor_offsets_s=offsets.tolist())


def propose_acoustic_events(candidates,raw_peaks,times_s,*,view_mask=None):
    """Co-nominate nearby contacts and independently nominate unmatched transients.

    Only raw PTS is used. The Stage 7C development broadcast's delay-corrected
    time_s is intentionally unused. Each returned row is a proposal for structure search.
    """
    t=np.asarray(times_s,float)
    view=np.ones(len(t),bool) if view_mask is None else np.asarray(view_mask,bool)
    if t.ndim!=1 or not len(t) or view.shape!=t.shape or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError("Expected a strictly increasing frame clock and corresponding view mask")
    visual=deepcopy(candidates)
    peaks=sorted((p for p in raw_peaks if p["confidence"]>0),key=lambda p:p["raw_time_s"])
    delay=estimate_clip_delay(visual,peaks)
    active=np.flatnonzero(view)
    if not len(active):
        return [],delay
    offers=[]
    for k,p in enumerate(peaks):
        when=float(p["raw_time_s"]-delay["delay_s"])
        if not t[active[0]]<=when<=t[active[-1]]:
            continue
        i=int(np.argmin(np.abs(t-when)))
        if not view[i]:
            continue
        sigma=float(np.hypot(p.get("sigma_s",.035),delay["sigma_s"]))
        offers.append(dict(k=k,time_s=when,frame=i,sigma=sigma,
                           q=float(delay["weight"]*p["confidence"]),raw_time_s=float(p["raw_time_s"])))
    # Compete for at most one shared nomination within a tight time neighborhood.
    # Broad residual timing uncertainty produces weak standalone proposals elsewhere.
    pairs=match_times([e["time_s"] for e in visual],[o["time_s"] for o in offers],.070)
    used=set()
    for v,a in pairs:
        c=visual[v]; o=offers[a]
        c["sources"].append("audio")
        c.update(audio_confidence=o["q"],audio_time_s=o["time_s"],audio_sigma_s=o["sigma"])
        c["evidence"]["raw_audio_time_s"]=o["raw_time_s"]
        used.add(a)
    for a,o in enumerate(offers):
        if a in used:
            continue
        when=o["time_s"]
        radius=min(.32,2*o["sigma"])
        visual.append(dict(id=f"a{o['k']}",time_s=when,earliest_s=max(t[active[0]],when-radius),
                           latest_s=min(t[active[-1]],when+radius),source="standalone acoustic transient",
                           sources=["audio"],confidence=o["q"],audio_confidence=o["q"],visual_confidence=0.,
                           audio_time_s=when,audio_sigma_s=o["sigma"],side=None,feet_xy_m=[None,None],
                           frame=o["frame"],baseline=False,evidence=dict(raw_audio_time_s=o["raw_time_s"])))
    return sorted(visual,key=lambda c:c["time_s"]),delay


def associate(contacts,candidates):
    visual=np.array([c["time_s"] for c in contacts])
    peaks=[p for p in candidates if p["confidence"]>0]
    matches=match_times(visual,[p["time_s"] for p in peaks],.15)
    audio=[]
    for j,i in matches:
        c,p=contacts[j],peaks[i]
        if c["earliest_s"]-2*p["sigma_s"]<=p["time_s"]<=c["latest_s"]+2*p["sigma_s"]:
            audio.append(dict(contact_index=j,time_s=p["time_s"],sigma_s=p["sigma_s"],
                              confidence=p["confidence"],source="full-track transient; development latency correction"))
    return audio


def timing_only(contacts,audio):
    """MAP for the same truncated visual prior and Gaussian/uniform acoustic factor as the joint optimizer."""
    peaks={a["contact_index"]:a for a in audio}
    nominal=np.array([c["time_s"] for c in contacts])
    result=nominal.copy()
    for i,p in peaks.items():
        c=contacts[i]
        lo=max(c["earliest_s"],(nominal[i-1]+nominal[i])/2 if i else -np.inf)
        hi=min(c["latest_s"],(nominal[i]+nominal[i+1])/2 if i+1<len(nominal) else np.inf)
        grid=np.unique(np.r_[np.linspace(lo,hi,max(2,int(np.ceil((hi-lo)/.0005))+1)),nominal[i]])
        sigma=p["sigma_s"]; q=p["confidence"]
        width=max(c["latest_s"]-c["earliest_s"],sigma)
        density=(1-q)/width+q/(np.sqrt(2*np.pi)*sigma)*np.exp(-.5*((grid-p["time_s"])/sigma)**2)
        cost=.5*((grid-nominal[i])/max(1e-6,(hi-lo)/np.sqrt(12)))**2-np.log(np.maximum(density,1e-300))
        result[i]=grid[np.argmin(cost)]
    return result.tolist()


def fuse_bundle(bundle,candidates):
    terms=associate(bundle["contacts"],candidates)
    fused=dict(bundle,audio=terms)
    timing=timing_only(bundle["contacts"],terms)
    return fused,timing,solve_video_bundle(fused)


def local_windows(bundle):
    """Three consecutive hits per fit. Score only two strokes per window to avoid double prediction."""
    t=np.array(bundle["times_s"])
    events=bundle["contacts"]
    n=len(t)
    xyz=[[None]*3 for _ in range(n)]
    status=["before_first_contact"]*n
    summary=[]
    for j in range(0,len(events),2):
        stop=min(j+3,len(events))
        last=stop==len(events)
        lo=events[j]["earliest_s"]
        hi=t[-1]+1 if last else events[stop]["earliest_s"]
        sub=np.flatnonzero((t>=lo)&(t<hi))
        if not len(sub):
            continue
        data=deepcopy(bundle)
        for k in ("times_s","uv","fit_mask","view_mask","confidence","covariance_px2"):
            if k in data and data[k] is not None:
                data[k]=[data[k][i] for i in sub]
        data["contacts"]=events[j:stop]
        data["feet_xy_m"]=bundle["feet_xy_m"][j:stop]
        data["terminal"]=bundle["terminal"] if last else None
        data["audio"]=[dict(a,contact_index=a["contact_index"]-j) for a in bundle.get("audio",[])
                       if j<=a["contact_index"]<stop]
        fit=solve_video_bundle(data)
        boundary=t[-1]+1 if last else events[j+2]["time_s"]
        owned=(t[sub]>=(events[j]["time_s"] if j else lo))&(t[sub]<boundary)
        for local in np.flatnonzero(owned):
            i=sub[local]
            xyz[i]=fit["position_m"][local]
            status[i]=fit["frame_status"][local]
        summary.append(dict(first_contact=j,stop_contact=stop,owned_frames=int(owned.sum()),
                            segment_status=fit["segment_status"],optimizer=fit["optimizer_message"]))
        if last:
            break
    return dict(source=bundle["source"],camera=bundle["camera"],times_s=t.tolist(),position_m=xyz,
                frame_status=status,windows=summary,complete_success=False)
