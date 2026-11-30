"""Soft acoustic timing evidence and optional short-window reconstructions of raw video bundles."""
from copy import deepcopy
import numpy as np

from .event_scores import match_times
from .video_rally import solve_video_bundle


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
