"""Check research artifact provenance, syntax and links without repeating fits."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re

from badminton.depth2_cases import ROOT
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import source_digest


def main():
    archived = {
        ("results/depth9/bvp/pilot-before-numerical-tolerance-fix.json", "badminton/bvp_rally.py"):
            "results/depth9/bvp/pilot-initial-source/bvp_rally.py",
        ("results/depth9/bvp/pilot-before-numerical-tolerance-fix.json", "badminton/bvp_flight.py"):
            "results/depth9/bvp/pilot-initial-source/bvp_flight.py",
        ("results/depth9/bvp/broadcast/all-segments-assumption-rejected.json", "scripts/depth9_bvp_broadcast.py"):
            "results/depth9/bvp/broadcast/all-segments-assumption-rejected-source.py",
    }
    references, historical, binaries = 0, [], 0
    for path in (ROOT/"results/depth9").rglob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            continue
        relative = str(path.relative_to(ROOT)).replace("\\", "/")
        for name, digest in data.get("source_hashes", {}).items():
            actual = archived.get((relative, name), name)
            assert source_digest(ROOT/actual) == digest, (relative, name, actual, "source mismatch")
            references += 1
            if actual != name:
                historical.append(dict(result=relative, original_path=name, archived_source=actual))
        for name, digest in data.get("binary_raw_sha256", {}).items():
            assert sha256((ROOT/name).read_bytes()).hexdigest() == digest, (relative, name, "binary mismatch")
            binaries += 1
    source_paths = [p for folder in (ROOT/"badminton", ROOT/"scripts") for p in folder.glob("*.py")
                    if "depth9" in p.name or "bvp" in p.name]
    for path in source_paths:
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    configuration_paths = list((ROOT/"configs/depth9").glob("*.json"))
    for path in configuration_paths:
        json.loads(path.read_text(encoding="utf-8-sig"))
    links = 0
    for path in (ROOT/"docs").glob("depth9*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8-sig")):
            if "://" in link or link.startswith("#"):
                continue
            assert (path.parent/link.split("#")[0]).exists(), (path, link)
            links += 1
    summary = dict(artifact_consistency_checked=True, source_references=references,
        binary_raw_hashes=binaries, historical_versions_verified=historical,
        python_syntax_files=len(source_paths), json_configs=len(configuration_paths), local_document_links=links,
        scope="Artifact integrity only. This does not certify estimator accuracy, uncertainty coverage, or acceptance gates.")
    write_json(ROOT/"results/depth9/artifact-validation.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
