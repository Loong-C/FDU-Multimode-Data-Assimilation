"""Reconstruct one flight from timed monocular observations with the Stage 6.5 model.

Example from the repository root

  python -m badminton.reconstruct_stroke --input configs/stage65/example-stroke.json --output artifacts/stage65/example.json

Input JSON fields
  camera             Camera.to_dict() object, or a camera JSON path relative to the input file.
  times_s, uv        N ascending times and N matching [u,v] pixels. Use [null,null] for a gap.
  source             Origin of the image detections, e.g. detector name and version.
  start, stop        Contact objects with time_s, earliest_s, latest_s and source.
                     Omit stop or use null for an open-ended segment.
  fit_mask           Optional N booleans. False reserves a frame from fitting.
  covariance_px2     Optional shared 2x2 or per-frame Nx2x2 core pixel scatter matrix.
  player_xy_m, receiver_xy_m  Optional foot proxies on the court floor in metres.
  confirmed_crossing Optional boolean. Enable only with independent event evidence.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .camera import Camera
from .observations import PIXEL_SD, ContactWindow, StrokeObservations
from .posterior import fit_map, flight_states
from .reconstruct import write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def reconstruct(path):
    data = read_json(path)
    required = {"camera", "times_s", "uv", "start", "source"}
    optional = {"stop", "fit_mask", "covariance_px2", "player_xy_m", "receiver_xy_m", "confirmed_crossing"}
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object containing one stroke")
    missing, unknown = required - data.keys(), data.keys() - (required | optional)
    if missing or unknown:
        raise ValueError(f"Missing fields {sorted(missing)}; unknown fields {sorted(unknown)}")
    calibration = data["camera"]
    if isinstance(calibration, str):
        calibration = read_json(path.parent / calibration)
    camera = Camera.from_dict(calibration)
    stop_data = data.get("stop")
    obs = StrokeObservations(data["times_s"], data["uv"], ContactWindow(**data["start"]),
                             None if stop_data is None else ContactWindow(**stop_data),
                             source=data["source"], covariance_px2=data.get("covariance_px2"))
    crossed = data.get("confirmed_crossing", False)
    if not isinstance(crossed, bool):
        raise ValueError("confirmed_crossing must be a JSON boolean")
    selected = data.get("fit_mask", np.ones(len(obs.times_s), dtype=bool))
    model = obs.fit_model(camera, selected, player=data.get("player_xy_m"), receiver=data.get("receiver_xy_m"),
                          confirmed_crossing=crossed)
    fit = fit_map(model, max_nfev=1500)
    theta, k = model.unpack(fit.x)
    elapsed = obs.times_s - obs.start.time_s
    free = obs.free_flight_mask()
    inside = (elapsed >= 0.) & (elapsed <= model.airborne_until)
    xyz = flight_states(theta, elapsed[inside], k)[:, :3]
    positions = iter(xyz.tolist())
    frames = [
        dict(time_s=float(t), fit=bool(model.fit_mask[i]), clear_of_contacts=bool(free[i]),
             position_m=next(positions) if inside[i] else None)
        for i, t in enumerate(obs.times_s)
    ]
    return dict(source=obs.source, start=asdict(obs.start), stop=asdict(obs.stop) if obs.stop else None,
                fixed_k_m_inv=k, soft_l1_scale=model.robust_scale, confirmed_crossing=crossed,
                pixel_scale="supplied core scatter" if obs.covariance_px2 is not None else f"{PIXEL_SD} px",
                launch_position_m=theta[:3].tolist(), launch_velocity_m_s=theta[3:].tolist(),
                negative_log_posterior_up_to_constant=-model.log_prob(fit.x), frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a distinct output file to preserve the input observations")
    try:
        result = reconstruct(args.input)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
    except (ValueError, OSError, TypeError, KeyError, RuntimeError) as error:
        parser.error(str(error))
    print(f"{sum(f['fit'] for f in result['frames'])} fitted detections -> {args.output}")


if __name__ == "__main__":
    main()
