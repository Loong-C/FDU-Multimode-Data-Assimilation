"""Infer a variable number of racket contacts and 3D flights directly from one MP4."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .joint_events import infer_events
from .reconstruct import write_json
from .stage75_observe import observe_video


def reconstruct_video(video, output, *, holdout=False, use_audio=True, device=None):
    output = Path(output)
    bundle = observe_video(video, output/"features", holdout=holdout, use_audio=use_audio, device=device)
    fit = infer_events(bundle, bundle["candidates"])
    # Candidate indices are meaningful only with the observation table from the same run.
    with TemporaryDirectory(dir=output) as work:
        pending = Path(work)/"rally.json"
        write_json(pending, dict(observations=bundle, fit=fit))
        pending.replace(output/"rally.json")
    return bundle, fit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holdout", action="store_true", help="Withhold source frames 2 mod 4 from inference")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--device")
    args = parser.parse_args()
    bundle, fit = reconstruct_video(args.video,args.output,holdout=args.holdout,
                                    use_audio=not args.no_audio,device=args.device)
    print(f"{len(bundle['candidates'])} candidates, {len(fit['selected_indices'])} inferred contacts, "
          f"rally support {fit['reliability']}")
