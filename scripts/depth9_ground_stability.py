"""Rerun the terminal detector with each perturbed TrackNet guidance stream."""
import numpy as np
from threadpoolctl import threadpool_limits

from badminton.depth2_cases import ROOT
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest
from scripts.depth9_ground import one_clip


CONFIG = ROOT/"configs/depth9/ground-stability.json"
OUT = ROOT/"results/depth9/ground/stability"


def main():
    cfg = read(CONFIG)
    extraction = read(ROOT/cfg["extraction_configuration"])
    extraction = {**read(ROOT/extraction["parent"]), **extraction}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    nominal = None
    with threadpool_limits(limits=1):
        for offset in cfg["offsets_px"]:
            record = one_clip(cfg["tag"], extraction, guide_offset_px=offset, run_controls=False, save_images=False)
            path = OUT/f"shift-{offset[0]}-{offset[1]}.json"
            write_json(path, record)
            anchor = record["variants"][0]["anchor"]
            if offset == [0, 0]:
                nominal = anchor
            row = dict(offset_px=offset, anchor=anchor, file=str(path.relative_to(ROOT)).replace("\\", "/"))
            if nominal is not None and anchor is not None:
                row.update(anchor_pixel_change=float(np.linalg.norm(np.array(anchor["uv"])-nominal["uv"])),
                    anchor_xy_change_m=float(np.linalg.norm(np.array(anchor["xy_m"])-nominal["xy_m"])),
                    anchor_time_change_s=float(anchor["time_s"]-nominal["time_s"]),
                    same_source_frames=bool(anchor["source_frames"] == nominal["source_frames"]))
            rows.append(row)
            print(offset, bool(anchor), row.get("anchor_pixel_change"), flush=True)
    files = ["configs/depth9/ground-stability.json", "configs/depth9/ground-kink.json", "configs/depth9/ground.json",
             "scripts/depth9_ground.py", "scripts/depth9_ground_stability.py", "badminton/depth9_ground.py"]
    write_json(OUT/"summary.json", dict(config=cfg, rows=rows,
        source_hashes={s:source_digest(ROOT/s) for s in files}))


if __name__ == "__main__":
    main()
