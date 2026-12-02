"""Check append-only replay exports, source identity, native coordinates and UI contract."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from badminton.depth9_replay import ROOT, DATA, TAGS, archive_digest, read, records, variants
from badminton.replay_data import broadcast_samples
from badminton.reconstruct import write_json


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def media_digest(path):
    result = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024), b""):
            result.update(chunk)
    return result.hexdigest()


def snapshot(catalogue, *, old_only=False):
    output = []
    for sample, path in catalogue:
        vs = [v for v in sample["variants"] if not old_only or not v["id"].startswith("depth9-")]
        output.append(dict(id=sample["id"], video_path=str(path),
            metadata_sha256=digest({k:v for k,v in sample.items() if k != "variants"}),
            variants=[dict(id=v["id"], sha256=digest(v),
                           native_points=sum(len(s["points"]) for s in v["segments"])) for v in vs]))
    return output


def assert_rejected(sample, transform):
    changed = deepcopy(sample)
    transform(changed)
    try:
        list(variants(changed))
    except ValueError as exc:
        return str(exc)
    raise AssertionError("Depth9 adapter accepted inconsistent source identity/clock")


def verify_variant(sample, variant, record):
    fit = record["fit"]
    times = np.asarray(fit["times_s"])
    source_time_difference = float(np.max(np.abs(times - np.asarray(sample["times"]))))
    assert source_time_difference <= 1e-6
    archive = np.asarray(fit["position_m"], float)
    available = np.isfinite(archive).all(axis=1)
    actual = np.full_like(archive, np.nan)
    counts = np.zeros(len(times), int)
    for segment in variant["segments"]:
        for point in segment["points"]:
            index = int(np.searchsorted(times, point[0]))
            assert index < len(times) and point[0] == times[index], "Exported timestamp changed"
            actual[index] = point[1:]
            counts[index] += 1
    assert np.array_equal(counts, available.astype(int)), "Coverage changed or duplicate export"
    assert np.array_equal(actual[available], archive[available]), "Native coordinates changed"
    exported_status = []
    for time in times:
        eligible = [r for r in variant["intervals"] if r["start"] <= time + 1e-9]
        assert eligible, "Source time omitted from status intervals"
        interval = eligible[-1]
        assert interval["end"] >= time - 1e-9
        exported_status.append(interval["status"])
    assert exported_status == record["native_frame_status"], "Native frame statuses changed"
    if record["left_censored"]:
        assert 0 not in variant["developmentAudit"]["confirmedReturnIndices"]
        assert not any(e.get("stroke") == 1 and e["kind"] == "hit" for e in variant["events"])
        assert not any(m["stroke"] == 1 and m["kind"] in {"hit", "net"} for m in variant["markers"])
        for interval in variant["intervals"]:
            if interval["status"] == "before_first_contact":
                assert interval["quality"] == "missing" and "触拍" not in interval["reason"]
            if interval["stroke"] == 1:
                assert not any(s in interval["reason"] for s in ("触球高度", "网面", "网柱", "两次触拍"))
        assert all(s["label"] == "开头截断航段" for s in variant["segments"] if s["stroke"] == 1)
    assert "players" not in variant, "Do not promote shadow/body candidates to true feet"
    assert not variant["developmentAudit"]["threeDAccuracyValidated"]
    assert not variant["developmentAudit"]["uncertaintyCoverageCalibrated"]
    return dict(sample=sample["id"], variant=variant["id"], source=variant["source"],
        source_sha256=archive_digest(record["path"]), planned_source_frames=len(times),
        source_clock_maximum_roundoff_s=source_time_difference,
        available_source_frames=int(available.sum()), missing_source_frames=int((~available).sum()),
        exported_coordinates_identical=True, native_maximum_error_m=record["native_maximum_error_m"],
        statuses_identical=True, left_censored_boundary_audit=True,
        confirmed_return_indices=record["confirmed_return_indices"])


def frontend_contract(samples):
    """Run the existing, unmodified browser validator without opening a server."""
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Node is required to verify the existing browser replay contract")
    script = """
import fs from 'node:fs';
const source = fs.readFileSync('badminton/replay_web/playback.js', 'utf8');
const api = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));
const samples = JSON.parse(fs.readFileSync(0, 'utf8'));
for (const sample of samples) api.validateReplay(sample);
process.stdout.write(JSON.stringify({samples:samples.length, variants:samples.reduce((n,s)=>n+s.variants.length,0), passed:true}));
"""
    completed = subprocess.run([node, "--input-type=module", "-e", script], cwd=ROOT,
        input=json.dumps(samples, ensure_ascii=False), capture_output=True, text=True,
        encoding="utf-8", check=True)
    return json.loads(completed.stdout)


def main():
    before = read(DATA / "replay-before.json")
    catalogues = {str(value):list(broadcast_samples(include_depth2=value)) for value in (False, True)}
    for key, catalogue in catalogues.items():
        assert snapshot(catalogue, old_only=True) == before["catalogues"][key], "Existing replay content changed"
    samples = [s for s, _ in catalogues["True"] if s["id"] in TAGS]
    checks, media = [], []
    for sample in samples:
        rows = {r["key"]:r for r in records(sample)}
        new = [v for v in sample["variants"] if v["id"].startswith("depth9-")]
        assert len(new) == len(rows)
        checks.extend(verify_variant(sample, variant, rows[variant["id"]]) for variant in new)
        path = next(p for s, p in catalogues["True"] if s["id"] == sample["id"])
        sha = media_digest(path)
        assert sha == sample["videoSha256"], "Actual video bytes differ from the archived SHA-256"
        media.append(dict(sample=sample["id"], path=str(path.relative_to(ROOT)).replace("\\", "/"),
            actual_video_sha256=sha, source_identity_matches=True,
            source_clock_matches=True, source_frames=len(sample["times"])))
    assert len(checks) == 11, "Expected three ground ablations, six corrected BVP fits and two detector-dropout fits"
    rejection = dict(
        wrong_video=assert_rejected(samples[0], lambda s:s.update(videoSha256="0"*64)),
        shifted_clock=assert_rejected(samples[0], lambda s:s.update(times=[t+.04 for t in s["times"]])))
    report = dict(passed=True, baseline=before["baseline_replay_data_sha256"],
        existing_samples_metadata_and_variants_unchanged=True,
        counts={k:dict(samples=len(v), variants=sum(len(s["variants"]) for s,_ in v),
                       original_variants=sum(len(r["variants"]) for r in before["catalogues"][k])) for k,v in catalogues.items()},
        new_variant_count=len(checks), variants=checks, media=media, rejected_mismatches=rejection,
        frontend_contract=frontend_contract([s for s,_ in catalogues["True"]]),
        source_hashes={name:archive_digest(ROOT/name) for name in (
            "badminton/depth9_replay.py", "badminton/replay_data.py", "scripts/depth9_replay_verify.py")},
        limitations=["Replay fidelity is not independent 3D accuracy validation.",
            "No uncertainty envelope is presented as a calibrated confidence interval.",
            "No shadow candidates are exported as observed player feet.",
            "The existing server was neither restarted nor stopped."])
    write_json(DATA / "replay-validation.json", report)
    print(json.dumps(dict(passed=report["passed"], counts=report["counts"],
        new_variant_count=len(checks), frontend_contract=report["frontend_contract"]), indent=2))


if __name__ == "__main__":
    main()
