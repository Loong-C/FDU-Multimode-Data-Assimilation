"""Seal the simulation candidate after development and before interval/test evaluation."""

from datetime import datetime, timezone
import subprocess

from badminton.depth2_cases import ROOT
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import SELECTION, read, source_digest


SOURCES=(
    "badminton/depth2_rally.py", "badminton/depth2_cases.py", "badminton/rally.py",
    "badminton/posterior.py", "badminton/flight.py", "badminton/observations.py",
    "badminton/camera.py", "badminton/court.py", "badminton/crossing.py", "badminton/inverse.py",
    "configs/depth2/acceptance.json", "configs/depth2/simulation.json", "configs/depth2/rally.json",
    "configs/stage2-shots.json", "results/stage3/camera.json",
    "scripts/depth2_evaluate.py", "scripts/depth2_stability.py", "scripts/depth2_decide.py",
    "scripts/depth2_seal.py",
)


def main():
    if SELECTION.exists():
        raise ValueError("A candidate is already sealed. Preserve this evaluation before a new cohort.")
    manifest=read(ROOT/"results/depth2/rally/development-manifest.json")
    for path,digest in manifest["normalized_sha256"].items():
        if source_digest(ROOT/path)!=digest:
            raise ValueError(f"Development evidence no longer matches source: {path}")
    for path,digest in manifest["results_sha256"].items():
        if source_digest(ROOT/path)!=digest:
            raise ValueError(f"Development results changed: {path}")
    selected=dict(method=manifest["selected"],version="depth2-simulation-seal-v1",
        utc=datetime.now(timezone.utc).isoformat(),
        baseline_commit=read(ROOT/"configs/depth2/acceptance.json")["frozen_baseline_commit"],
        parent_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        sources={path:source_digest(ROOT/path) for path in SOURCES},development_manifest=manifest,
        selection_basis="24 complete development rallies, all seven paired stress conditions, and all 24 ordinary finite-pixel perturbation cells. No calibration/test truth inspected.",
        restrictions=["No oracle contact or extra spatial measurement is used.",
                      "The Stage 2 velocity-height mixture is a prior, not an observed body pose.",
                      "Passing ordinary finite-perturbation gates is not a uniform bound for all bounded pixel errors.",
                      "The amplified-direction counterexample remains a known failure mode.",
                      "Test failures will be retained; changes require a fresh validation cohort."])
    write_json(SELECTION,selected)
    print("Sealed",selected["method"],"with",len(SOURCES),"source digests")


if __name__=="__main__":
    main()
