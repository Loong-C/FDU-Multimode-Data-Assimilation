"""Date-isolated prospective split. Seal first; test right labels are opened only in score."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.depth2_nycu_develop import OUT, ROOT, read_json, write_json, pool, BASE
from scripts.depth2_nycu_external import INDEX, PEOPLE, RAW, left_input, train_for_date, get_reference, fit
from scripts.depth2_nycu_external_endpoint import fit_endpoint
from scripts.depth2_nycu_deployment import compare_paths, perturb
from scripts.depth2_nycu_field import predict, score_field
from scripts.depth2_nycu_holdout import radial, paired
from scripts.depth2_nycu_report import gates
from scripts.depth_nycu_fit import digest
from badminton.stereo import _at_time, _reference_error


CONFIG = ROOT / "configs/depth2/nycu-external-selected.json"
DEST = OUT / "external-confirmation"
SOURCE_NAMES = (
    "scripts/depth2_nycu_external.py",
    "scripts/depth2_nycu_external_endpoint.py",
    "scripts/depth2_nycu_external_index.py",
    "scripts/depth2_nycu_external_people.py",
    "scripts/depth2_nycu_external_confirm.py",
    "scripts/depth2_nycu_external_event.py",
    "scripts/depth2_nycu_deployment.py",
    "scripts/depth2_nycu_field.py",
    "scripts/depth2_nycu_holdout.py",
    "scripts/depth2_nycu_develop.py",
    "scripts/depth_nycu_fit.py",
    "scripts/stage65_nycu.py",
    "scripts/nycu_stereo6.py",
    "scripts/depth2_nycu_report.py",
    "badminton/depth_broadcast.py",
    "badminton/video_players.py",
    "badminton/depth2_nycu_model.py",
    "badminton/posterior.py",
    "badminton/inverse.py",
    "badminton/flight.py",
    "badminton/stereo.py",
    "badminton/camera.py",
)


def sources():
    return {n: sha256((ROOT / n).read_text(encoding="utf-8").encode()).hexdigest() for n in SOURCE_NAMES}


def seal():
    c = read_json(CONFIG)
    ix = read_json(INDEX)
    people = read_json(PEOPLE)
    train = read_json(OUT / "external-training.json")
    priors = {str(g): train_for_date(train, people["trials"], g) for g in range(3)}
    for key, r in ix["trials"].items():
        if r["role"] != "test":
            continue
        trained = priors[str(r["group"])]["training_ids"]
        assert all(
            ix["trials"][t]["group"] != r["group"] and ix["trials"][t]["role"] == "dev" for t in trained
        )
    # Include both raw manifests, upstream acquisition statement, detector outputs and learned parameters.
    tracked = {
        "development_inputs": digest(read_json(OUT / "external-development-manifest.json")),
        "reserved_inputs": digest(read_json(OUT / "external-manifest.json")),
        "training": digest(train),
        "people": digest(people),
        "index": digest(ix),
        "acquisition_readme": sha256((ROOT / "data/raw/nycu-stereo6/README.md").read_bytes()).hexdigest(),
    }
    acceptance = read_json(ROOT / "configs/depth2/acceptance.json")
    lock = dict(
        protocol=c,
        source_hashes=sources(),
        source_records=tracked,
        priors=priors,
        index=ix["trials"],
        excluded=ix["excluded"],
        acceptance=acceptance["nycu"],
        stability_acceptance=acceptance["finite_pixel_stability"],
    )
    out = dict(lock, seal_sha=digest(lock))
    DEST.mkdir(parents=True, exist_ok=True)
    p = DEST / "selection.json"
    if p.is_file() and read_json(p) != out:
        raise ValueError("Existing external seal differs")
    write_json(p, out)
    print(out["seal_sha"])


def locked():
    lock = read_json(DEST / "selection.json")
    h = lock.pop("seal_sha")
    if (
        digest(lock) != h
        or lock["protocol"] != read_json(CONFIG)
        or lock["source_hashes"] != sources()
        or digest(read_json(PEOPLE)) != lock["source_records"]["people"]
    ):
        raise ValueError("Sealed sources, player features or configuration changed")
    return dict(lock, seal_sha=h)


def solve(f, players, prior, method):
    if method == "frozen":
        return fit(f, players, prior, "legacy_bounds")
    return fit_endpoint(f, players, prior, method)


def worker(job):
    k, info, prior, players, c, seal_sha = job
    f = left_input(RAW, k)
    stress = c["stress"]
    is_test = info["role"] == "test"
    result = {}
    for scenario in stress["scenarios"] if is_test else ["native"]:
        mask = f["seen"].copy()
        if scenario == "occlusion":
            mask &= (f["t"] < 0.7 * f["t"][-1]) | (f["t"] > 0.9 * f["t"][-1])
        a = dict(f, seen=mask, rect=f["cam"].rectify(f["uv"][mask]))
        names = c["methods"] if scenario == "native" else stress["methods"]
        base = {m: solve(a, players, prior, m) for m in names}
        delta = {}
        if is_test:
            for j, pat in enumerate(stress["patterns"]):
                delta[pat] = {}
                for amp in stress["amplitudes_px"]:
                    uv = perturb(a, pat, amp, stress["seed"] + int(k) * 20 + j)
                    b = dict(a, uv=uv, rect=f["cam"].rectify(uv[mask]))
                    score = {}
                    for m in stress["methods"]:
                        est = solve(b, players, prior, m)
                        est.pop("covariance", None)
                        score[m] = dict(fit=est, change=compare_paths(base[m], est, f))
                    delta[pat][str(amp)] = score
        result[scenario] = dict(nominal=base, changes=delta, seen=np.flatnonzero(mask).tolist())
    row = dict(trial=k, group=info["group"], seal_sha=seal_sha, scenarios=result)
    write_json(DEST / "left" / (k + ".json"), row)
    print("external left", k, flush=True)
    return k, digest(row)


def all_fits(lock, nworkers):
    c = lock["protocol"]
    people = read_json(PEOPLE)["trials"]
    jobs = [
        (k, v, lock["priors"][str(v["group"])], people[k], c, lock["seal_sha"])
        for k, v in lock["index"].items()
        if v["role"] in ("interval", "test") and k not in lock["excluded"]
    ]
    (DEST / "left").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=nworkers) as workers:
        hashes = dict(workers.map(worker, jobs))
    write_json(DEST / "left-seal.json", dict(selection=lock["seal_sha"], hashes=hashes))


def left_record(k, lock, manifest):
    row = read_json(DEST / "left" / (k + ".json"))
    if manifest["selection"] != lock["seal_sha"] or manifest["hashes"][k] != digest(row):
        raise ValueError("External prediction seal mismatch")
    return row["scenarios"]


def calibration(lock):
    c = lock["protocol"]
    manifest = read_json(DEST / "left-seal.json")
    rows = {}
    for k, v in lock["index"].items():
        if v["role"] != "interval" or k in lock["excluded"]:
            continue
        nominal = left_record(k, lock, manifest)["native"]["nominal"]
        f = get_reference(RAW, k)
        good = np.isfinite(f["ref"]).all(axis=1)
        d = np.linalg.norm(f["ref"][good] - f["cam"].center, axis=1)
        row = {}
        for m, z in nominal.items():
            if z["status"] != "ok" or not len(d):
                row[m] = None
                continue
            rng, sd = radial(z, f["t"][good], f["cam"].center)
            row[m] = float(np.max(np.abs(d - rng) / sd))
        rows[k] = dict(group=v["group"], scores=row)
    multipliers = {}
    for g in range(3):
        vals = [r["scores"] for r in rows.values() if r["group"] == g]
        j = int(np.ceil((len(vals) + 1) * c["coverage_target"])) - 1
        d = {}
        for m in c["methods"]:
            q = sorted(r[m] if r[m] is not None else np.inf for r in vals)
            d[m] = float(q[j]) if j < len(q) and np.isfinite(q[j]) else None
        multipliers[str(g)] = d
    cal = dict(
        selection=lock["seal_sha"], left_sha=digest(manifest), multipliers=multipliers, calibration=rows
    )
    write_json(DEST / "interval-seal.json", dict(cal, interval_sha=digest(cal)))


def diagnostics(f, z):
    valid = np.isfinite(f["ref"]).all(axis=1)
    er = score_field(f, z)
    if z["status"] != "ok":
        return er
    state = predict(z, f["t"])
    diff = state[:, :3] - f["ref"]
    speed = []
    for i in range(4, len(f["t"]) - 4):
        s = slice(i - 4, i + 5)
        if valid[s].all():
            dt = f["t"][s] - f["t"][i]
            vel = np.linalg.lstsq(np.column_stack([dt**0, dt, dt**2]), f["ref"][s], rcond=None)[0][1]
            speed.append(np.linalg.norm(state[i, 3:]) - np.linalg.norm(vel))
    seen = f["right_seen"] & (state[:, :3] @ f["right"].R[2] + f["right"].t[2] > 0.0)
    uv = f["right"].project(state[seen, :3]) if seen.any() else np.empty((0, 2))
    er.update(
        height_sse=float(np.nansum(diff[:, 2] ** 2)),
        transverse_sse=max(0.0, er["sse"] - er["ray_sse"]),
        right_outside=int((~np.all((uv >= 0) & (uv < f["right"].image_size), axis=1)).sum()),
        speed_n=len(speed),
        speed_sse=float(np.square(speed).sum()),
        start_error_m=float(np.linalg.norm(diff[0])) if valid[0] else None,
        end_error_m=float(np.linalg.norm(diff[-1])) if valid[-1] else None,
    )
    return er


def budget(f):
    rect = f["rect"]
    t = f["t"][f["seen"]]
    valid = np.flatnonzero(np.isfinite(f["ref"]).all(axis=1))
    variances = []
    for i in valid:
        u, slope, factor = _at_time(f["t"][i], t, rect, 1.5 / 120)
        err = _reference_error(
            f["cam"].ideal, f["right"], u, f["right_uv"][i], slope, factor, 2.5, 2.5, 1 / 120 / np.sqrt(12)
        )
        if "reference_rms_m" in err:
            variances.append(err["reference_rms_m"] ** 2)
    return dict(n=len(variances), sum_variance=float(sum(variances)))


def score(lock):
    c = lock["protocol"]
    manifest = read_json(DEST / "left-seal.json")
    cal = read_json(DEST / "interval-seal.json")
    qsha = cal.pop("interval_sha")
    if qsha != digest(cal) or cal["selection"] != lock["seal_sha"] or cal["left_sha"] != digest(manifest):
        raise ValueError("External interval or test fit seal mismatch")
    rows = {}
    stress = {}
    for k, v in lock["index"].items():
        if v["role"] != "test" or k in lock["excluded"]:
            continue
        scenarios = left_record(k, lock, manifest)
        f = get_reference(RAW, k)
        good = np.isfinite(f["ref"]).all(axis=1)
        d = np.linalg.norm(f["ref"][good] - f["cam"].center, axis=1)
        methods = {}
        for m, z in scenarios["native"]["nominal"].items():
            er = diagnostics(f, z)
            band = dict(target=len(d), n=0, hit=0, whole=False, width_sum_m=None)
            if z["status"] == "ok" and len(d):
                pred, sd = radial(z, f["t"][good], f["cam"].center)
                q = cal["multipliers"][str(v["group"])][m]
                half = sd * (q if q is not None else np.inf)
                hits = np.abs(pred - d) <= half
                band.update(
                    n=len(d),
                    hit=int(hits.sum()),
                    whole=bool(hits.all()),
                    width_sum_m=2 * float(half.sum()) if q is not None else None,
                )
            methods[m] = dict(score=er, interval=band)
        rows[k] = dict(
            group=v["group"],
            frames=len(f["t"]),
            methods=methods,
            right_missing=int((~f["right_seen"]).sum()),
            reference_missing=int((~good).sum()),
            reference_exclusions=f["exclusions"],
            reference_noise=budget(f),
            pair_common={},
        )
        nominal = scenarios["native"]["nominal"]
        positions = {m: predict(z, f["t"])[:, :3] for m, z in nominal.items() if z["status"] == "ok"}
        for m in c["methods"]:
            pp = {}
            if "frozen" in positions and m in positions:
                both = f["right_seen"].copy()
                for name in ("frozen", m):
                    both &= positions[name] @ f["right"].R[2] + f["right"].t[2] > 0.0
                for name in ("frozen", m):
                    p = positions[name]
                    pp[name] = dict(
                        n=int(good.sum()),
                        sse=float(np.sum((p[good] - f["ref"][good]) ** 2)),
                        nr=int(both.sum()),
                        right_sse=(
                            float(np.sum((f["right"].project(p[both]) - f["right_uv"][both]) ** 2))
                            if both.any()
                            else 0.0
                        ),
                    )
            else:
                pp = {name: dict(n=0, sse=0.0, nr=0, right_sse=0.0) for name in ("frozen", m)}
            rows[k]["pair_common"][m] = pp
        for scenario, s in scenarios.items():
            for pattern, amps in s["changes"].items():
                for amp, ms in amps.items():
                    dest = stress.setdefault("/".join((scenario, pattern, amp)), {})
                    for m, datum in ms.items():
                        dest.setdefault(m, []).append(
                            dict(trial=k, change=datum["change"], error=score_field(f, datum["fit"]))
                        )
    stats = {}
    for m in c["methods"]:
        group = list(rows.values())
        bb = [r["methods"][m]["interval"] for r in group]
        widths = [b["width_sum_m"] for b in bb if b["n"]]
        n = sum(b["n"] for b in bb)
        aligned = [dict(methods={k: dict(score=v) for k, v in r["pair_common"][m].items()}) for r in group]
        stats[m] = dict(
            pooled=pool([r["methods"][m]["score"] for r in group]),
            by_date={
                str(g): pool([r["methods"][m]["score"] for r in group if r["group"] == g]) for g in range(3)
            },
            paired=paired(aligned, m, "frozen", 10000, c["bootstrap_seed"]),
            interval=dict(
                target=sum(b["target"] for b in bb),
                forecast=n,
                hit=sum(b["hit"] for b in bb),
                whole=sum(b["whole"] for b in bb),
                mean_width_m=sum(widths) / n if n and None not in widths else None,
            ),
        )
    finite = {}
    for name, group in stress.items():
        finite[name] = {}
        for m, rr in group.items():
            bb = [r["change"] for r in rr if r["change"]["n"]]
            n = sum(b["n"] for b in bb)
            finite[name][m] = dict(
                n=n,
                target=sum(r["change"]["target"] for r in rr),
                mean_square_change=sum(b["sse"] for b in bb) / n if n else None,
                p90_flight_rms_m=(
                    float(np.quantile([np.sqrt(b["sse"] / b["n"]) for b in bb], 0.9)) if bb else None
                ),
                max_point_m=max((b["max_m"] for b in bb), default=None),
                rms_ray_m=float(np.sqrt(sum(b["radial_sse"] for b in bb) / n)) if n else None,
                rms_transverse_m=float(np.sqrt(sum(b["transverse_sse"] for b in bb) / n)) if n else None,
                perturbed_accuracy=pool([r["error"] for r in rr]),
            )
    report = dict(
        selection_sha=lock["seal_sha"],
        left_sha=digest(manifest),
        interval_sha=qsha,
        trials=rows,
        methods=stats,
        finite_stability=finite,
        stress_trials=stress,
    )
    write_json(DEST / "scores.json", report)
    audit = gates(lock, report)
    write_json(DEST / "audit.json", audit)
    print(audit["accuracy"], "stability", audit["stability_pass"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("seal", "fit", "calibrate", "score"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.phase == "seal":
        seal()
    elif args.phase == "fit":
        all_fits(locked(), args.workers)
    elif args.phase == "calibrate":
        calibration(locked())
    else:
        score(locked())
