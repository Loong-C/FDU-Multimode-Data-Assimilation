"""Fit one rally from a timestamped observation bundle, independent of its detector.

Required JSON fields are camera (a Camera.to_dict() value), times_s, uv (pairs
of pixels or null coordinates), contacts (ContactWindow objects), and source.
Optional fields are covariance_px2, feet_xy_m, fit_mask, terminal and audio.
All event times and image timestamps must use the same video clock.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .camera import Camera
from .observations import ContactWindow
from .rally import AudioTime, RallyObservations, TerminalEvent, fit_rally
from .reconstruct import write_json


def from_bundle(bundle):
    times = np.asarray(bundle["times_s"],float)
    camera = Camera.from_dict(bundle["camera"])
    contacts = [ContactWindow(**c) for c in bundle["contacts"]]
    terminal = bundle.get("terminal")
    if terminal is not None:
        terminal = TerminalEvent(**{k:terminal[k] for k in ("kind","source","time_s","sigma_s") if k in terminal})
    obs = RallyObservations(times,np.asarray(bundle["uv"],float),contacts,source=bundle["source"],
                            feet_xy_m=bundle.get("feet_xy_m"),covariance_px2=bundle.get("covariance_px2"),
                            terminal=terminal,audio=tuple(AudioTime(**a) for a in bundle.get("audio",())))
    mask = np.asarray(bundle.get("fit_mask",np.ones(len(times),bool)))
    if mask.dtype != bool or mask.shape != times.shape:
        raise ValueError("fit_mask must contain one boolean for every source timestamp")
    return camera,obs,mask


def finite_values(array):
    """Serialize undefined conditional estimates as JSON null, including subarrays."""
    data=np.asarray(array)
    if data.ndim==0:
        return float(data) if np.isfinite(data) else None
    return [finite_values(v) for v in data]


def reconstruct(bundle, *, drag="fixed", estimate_times=True, use_terminal=True, max_nfev=180):
    camera, obs, mask = from_bundle(bundle)
    result = fit_rally(camera,obs,mask,drag=drag,estimate_times=estimate_times,
                       use_terminal=use_terminal,max_nfev=max_nfev)
    xyz,status = result.predict(obs.times_s)
    return dict(source=bundle["source"],times_s=obs.times_s.tolist(),camera=bundle["camera"],
                contacts_input=[asdict(c) for c in obs.contacts],terminal_input=bundle.get("terminal"),
                audio_input=[asdict(candidate) for candidate in obs.audio],
                contact_times_s=finite_values(result.contact_times_s),launches=finite_values(result.launches),
                k_m_inv=finite_values(result.k),position_m=finite_values(xyz),
                frame_status=np.asarray(status).tolist(),segment_status=list(result.segment_status),
                segment_audit=result.segment_audit,
                fit_mask=np.asarray(result.fit_mask,bool).tolist(),success=bool(result.success),
                terminal_kind=result.terminal_kind,terminal_time_s=result.terminal_time_s,
                optimizer_message=result.optimizer_message,
                contact_position_sd_m=finite_values(result.contact_position_sd_m),
                contact_time_sd_s=finite_values(result.contact_time_sd_s),
                cost=finite_values(result.cost),nfev=int(result.nfev))


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--drag",choices=("fixed","shared","per_stroke"),default="fixed")
    parser.add_argument("--fixed-times",action="store_true")
    args=parser.parse_args()
    if args.input.resolve()==args.output.resolve():
        parser.error("Choose a distinct output file to preserve observations")
    data=json.loads(args.input.read_text(encoding="utf-8-sig"))
    result=reconstruct(data,drag=args.drag,estimate_times=not args.fixed_times)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    write_json(args.output,result)
    print(f"{len(result['launches'])} flight segments -> {args.output}")


if __name__=="__main__":
    main()
