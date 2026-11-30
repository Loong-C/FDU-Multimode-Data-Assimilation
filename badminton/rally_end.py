"""Propose a terminal event from a visible stop or a sustained loss of tracking.

The classifier receives only pixels allowed for inference on the original video
clock. A missing tail is a visibility event. Supporting a ground/net candidate
requires a preceding free-flight estimate and observations of a change of motion.
"""
from dataclasses import dataclass

import numpy as np

from .court import DOUBLES_HALF_WIDTH, NET_DEPTH, net_height
from .flight import DEFAULT_DRAG
from .posterior import PosteriorModel, fit_map, flight_states


@dataclass(frozen=True)
class EndCandidate:
    kind: str
    time_s: float | None
    source: str
    sigma_s: float
    evidence: str

    def to_event(self):
        from .rally import TerminalEvent
        return TerminalEvent(self.kind,self.time_s,self.source,self.sigma_s)


def infer_end(camera, times, uv, last_contact_s, *, training=None, sigma_px=2.5):
    times, uv = np.asarray(times,float), np.asarray(uv,float)
    if (times.ndim != 1 or not len(times) or uv.shape != (len(times),2) or
            not np.isfinite(times).all() or np.any(np.diff(times)<=0) or sigma_px<=0):
        raise ValueError("Expected an ordered image time series and positive localization scale")
    selected = np.ones(len(times),bool) if training is None else np.asarray(training)
    if selected.shape != times.shape or selected.dtype != bool:
        raise ValueError("Training mask must contain one boolean per frame")
    take = selected & (times>=last_contact_s) & np.isfinite(uv).all(axis=1)
    t, p = times[take],uv[take]
    source = "inferred_from_training_pixels"
    sigma_t = max(.08, 2*np.median(np.diff(times))) if len(times)>1 else .08
    def candidate(kind,when,evidence):
        return EndCandidate(kind,None if when is None else float(when),source,float(sigma_t),evidence)
    if len(t)<3:
        return candidate("unknown",None,"insufficient observations after last candidate contact")
    # Require motion leading into a compact, sustained cluster. Find the first
    # matching suffix, so the reported time is the onset of the observed stop.
    for i in range(4,len(t)-3):
        tail = p[i:]
        if t[-1]-t[i]<.16 or t[i]-t[i-1]>.14 or np.max(np.diff(t[i:]))>.16:
            continue
        centre = np.median(tail,axis=0)
        if np.max(np.linalg.norm(tail-centre,axis=1))>3*sigma_px:
            continue
        if np.linalg.norm(p[i-3]-centre)<5*sigma_px:
            continue
        try:
            model = PosteriorModel(camera,t[:i]-last_contact_s,p[:i],sigma_px=sigma_px,
                                   robust_scale=2.,fixed_k=DEFAULT_DRAG)
            state = flight_states(fit_map(model).x,[t[i]-last_contact_s],DEFAULT_DRAG)[0]
            projection = camera.project(state[:3])
            if np.linalg.norm(projection-centre)<=6*sigma_px:
                if state[5]<0 and abs(state[2])<=.30:
                    return candidate("ground",t[i],"visible stop near descending extrapolation to the floor")
                top = net_height(state[1])
                if np.isfinite(top) and abs(state[0])<=.30 and top-NET_DEPTH-.15<=state[2]<=top+.15:
                    return candidate("net",t[i],"visible stop near the modelled net surface")
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):
            pass
        return candidate("collision",t[i],"motion followed by a sustained stop; collision surface unresolved")
    if times[-1]-t[-1]>=.32:
        w,h = camera.image_size
        last, displacement = p[-1],p[-1]-p[-3]
        distance = np.array([last[0],w-1-last[0],last[1],h-1-last[1]])
        toward = np.array([-displacement[0],displacement[0],-displacement[1],displacement[1]])
        if np.any((distance<.04*min(w,h)) & (toward>2*sigma_px)):
            return candidate("out_of_view",t[-1],"outward motion at frame edge followed by missing observations")
        return candidate("interruption",t[-1],"trailing gap without evidence of a physical impact")
    return candidate("unknown",None,"no sustained stop or trailing interruption observed")
