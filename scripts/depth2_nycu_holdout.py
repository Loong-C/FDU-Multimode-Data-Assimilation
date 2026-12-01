"""Seal the selected model, refit left-only perturbations, calibrate intervals, and score once."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.depth_nycu_fit import digest, reference, stream
from scripts.depth2_nycu_appearance import from_images, read_images
from scripts.depth2_nycu_deployment import compare_paths, fit_method, perturb
from scripts.depth2_nycu_develop import (
    BASE,
    DEV,
    OUT,
    RAW,
    ROOT,
    pool,
    read_json,
    write_json,
)
from scripts.depth2_nycu_field import predict, score_field


SELECT = ROOT / "configs/depth2/nycu-selected.json"
ACCEPT = ROOT / "configs/depth2/acceptance.json"
SOURCES = [
    "scripts/depth2_nycu_appearance.py",
    "scripts/depth2_nycu_develop.py",
    "scripts/depth2_nycu_field.py",
    "scripts/depth2_nycu_landmark.py",
    "scripts/depth2_nycu_skirt.py",
    "scripts/depth2_nycu_deployment.py",
    "scripts/depth2_nycu_holdout.py",
    "scripts/depth_nycu_fit.py",
    "scripts/stage65_nycu.py",
    "scripts/nycu_stereo6.py",
    "badminton/depth2_nycu_model.py",
    "badminton/posterior.py",
    "badminton/flight.py",
    "badminton/inverse.py",
    "badminton/camera.py",
    "badminton/stereo.py",
]


def source_hashes():
    return {
        n: sha256((ROOT / n).read_text(encoding="utf-8").encode()).hexdigest()
        for n in SOURCES
    }


def seal(raw):
    protocol = read_json(SELECT)
    selected = read_json(ACCEPT)["nycu"]
    for a, b in (
        ("development", "train_develop"),
        ("interval_calibration", "interval_calibration"),
        ("test", "test"),
    ):
        if protocol[a] != selected[b]:
            raise ValueError("Population disagrees with the acceptance protocol")
    train = read_json(OUT / "priors.json")
    trained = dict(
        baseline_k=read_json(ROOT / "results/stage65/nycu/calibration.json")["k_m_inv"],
        field=read_json(OUT / "field-development.json")["priors"]["accel_xy"],
        landmark=read_json(OUT / "landmark-development.json")["coefficients"],
        end_mean=train["end_mean"],
        end_sd=train["end_sd"],
    )
    files = [
        "CameraReader" + s + suffix
        for s in "LR"
        for suffix in (".avi", ".cfg", "_ball.csv")
    ]
    training_hashes = {
        key: {fn: sha256((raw / key / fn).read_bytes()).hexdigest() for fn in files}
        for key in protocol["development"]
    }
    selection = dict(
        protocol=protocol,
        config=read_json(DEV),
        acceptance=selected,
        stability_acceptance=read_json(ACCEPT)["finite_pixel_stability"],
        trained=trained,
        training_hashes=training_hashes,
        source_hashes=source_hashes(),
    )
    path = OUT / "selection-seal.json"
    new = dict(selection, seal_sha=digest(selection))
    if path.exists() and read_json(path) != new:
        raise ValueError(
            "Existing model seal differs; use a new cohort for any later revision"
        )
    write_json(path, new)
    return new


def check_seal():
    locked = read_json(OUT / "selection-seal.json")
    old = locked.pop("seal_sha")
    if (
        digest(locked) != old
        or source_hashes() != locked["source_hashes"]
        or read_json(SELECT) != locked["protocol"]
    ):
        raise ValueError("Candidate source/configuration differs from pre-score seal")
    return dict(locked, seal_sha=old)


def as_input(cam, clock, seen, uv, blobs, trial):
    return dict(
        cam=cam,
        t=clock,
        seen=seen,
        uv=uv,
        rect=cam.rectify(uv[seen]),
        blobs=blobs,
        key=trial,
    )


def fit_trial(args):
    raw, key, locked, do_stress = args
    protocol, trained, cfg = locked["protocol"], locked["trained"], locked["config"]
    stress = protocol["stress"]
    cam, _, t, seen, uv = stream(raw / key, "L")
    images = read_images(raw / key, t)
    by_scenario = {}
    for scenario in stress["scenarios"] if do_stress else ["native"]:
        mask = seen.copy()
        if scenario == "occlusion":
            a, b = stress["occlusion_fraction_native_clock"]
            mask &= (t < a * t[-1]) | (t > b * t[-1])
        blobs = from_images(images, mask, uv)
        f = as_input(cam, t, mask, uv, blobs, key)
        names = protocol["methods"] if scenario == "native" else stress["methods"]
        nominal = {
            m: fit_method(f, protocol["methods"][m], trained, cfg) for m in names
        }
        changes = {}
        if do_stress:
            for i, pat in enumerate(stress["patterns"]):
                changes[pat] = {}
                for amp in stress["amplitudes_px"]:
                    seed = stress["direction_seed_base"] + 100 * int(key) + i
                    moved = perturb(f, pat, amp, seed)
                    features = from_images(images, mask, moved)
                    moved_f = as_input(cam, t, mask, moved, features, key)
                    recorded = {}
                    for m in stress["methods"]:
                        fit = fit_method(moved_f, protocol["methods"][m], trained, cfg)
                        fit.pop("covariance", None)
                        recorded[m] = dict(
                            fit=fit, change=compare_paths(nominal[m], fit, f)
                        )
                    changes[pat][str(amp)] = dict(
                        models=recorded,
                        roi_digest=digest(features),
                        measured=int(sum(row is not None for row in features)),
                    )
        by_scenario[scenario] = dict(
            nominal=nominal,
            changes=changes,
            observed_frames=np.flatnonzero(mask).tolist(),
            nominal_roi_digest=digest(blobs),
        )
    result = dict(
        trial=key,
        seal_sha=locked["seal_sha"],
        left_sha={
            fn: sha256((raw / key / fn).read_bytes()).hexdigest()
            for fn in (
                "CameraReaderL.avi",
                "CameraReaderL_ball.csv",
                "CameraReaderL.cfg",
            )
        },
        scenarios=by_scenario,
    )
    path = OUT / "left" / (key + ".json")
    write_json(path, result)
    print("sealed left", key, flush=True)
    return key, digest(result)


def fit_left(raw, locked, workers):
    protocol = locked["protocol"]
    (OUT / "left").mkdir(parents=True, exist_ok=True)
    jobs = [
        (raw, k, locked, k in protocol["test"])
        for k in protocol["interval_calibration"] + protocol["test"]
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        hashes = dict(ex.map(fit_trial, jobs))
    write_json(
        OUT / "left-seal.json", dict(seal_sha=locked["seal_sha"], trial_hashes=hashes)
    )


def left_record(key, locked):
    manifest = read_json(OUT / "left-seal.json")
    row = read_json(OUT / "left" / (key + ".json"))
    if (
        manifest["seal_sha"] != locked["seal_sha"]
        or digest(row) != manifest["trial_hashes"][key]
    ):
        raise ValueError("Left-only predictions are incomplete or changed")
    return row


def radial(fit, t, center):
    theta = np.asarray(fit["theta"])
    x = np.r_[theta, np.log(fit["k"])] if fit.get("variable_k", False) else theta.copy()

    def distances(v):
        ff = dict(fit, theta=v[:6], k=float(np.exp(v[6])) if len(v) > 6 else fit["k"])
        return np.linalg.norm(predict(ff, t)[:, :3] - center, axis=1)

    steps = 2e-5 * np.maximum(np.abs(x), 1.0)
    jac = np.column_stack(
        [
            (distances(x + d) - distances(x - d)) / (2 * h)
            for d, h in zip(np.diag(steps), steps)
        ]
    )
    var = np.einsum("ij,jk,ik->i", jac, fit["covariance"], jac)
    return distances(x), np.sqrt(np.maximum(var, 1e-15))


def read_reference(raw, key):
    t, xyz, right, right_seen, uv, excluded = reference(raw / key, BASE)
    cam, *_ = stream(raw / key, "L")
    return (
        dict(t=t, ref=xyz, right=right, right_seen=right_seen, right_uv=uv, cam=cam),
        excluded,
    )


def calibrate(raw, locked):
    protocol = locked["protocol"]
    rows = {}
    for key in protocol["interval_calibration"]:
        fits = left_record(key, locked)["scenarios"]["native"]["nominal"]
        f, _ = read_reference(raw, key)
        good = np.isfinite(f["ref"]).all(axis=1)
        truth = np.linalg.norm(f["ref"][good] - f["cam"].center, axis=1)
        row = {}
        for m, fit in fits.items():
            value = None
            if fit["status"] == "ok" and good.any():
                pred, sd = radial(fit, f["t"][good], f["cam"].center)
                value = float(np.max(np.abs(pred - truth) / sd))
            row[m] = value
        rows[key] = row
    order = int(np.ceil((1 + len(rows)) * protocol["coverage_target"]))
    q = {}
    for m in protocol["methods"]:
        ordered = sorted(r[m] if r[m] is not None else np.inf for r in rows.values())
        value = ordered[order - 1] if order <= len(ordered) else np.inf
        q[m] = float(value) if np.isfinite(value) else None
    cal = dict(
        selection_sha=locked["seal_sha"],
        left_sha=digest(read_json(OUT / "left-seal.json")),
        calibration=rows,
        multipliers=q,
    )
    write_json(OUT / "interval-seal.json", dict(cal, interval_sha=digest(cal)))


def paired(rows, label, reference, n_draws, seed):
    a = [r["methods"][reference]["score"] for r in rows]
    b = [r["methods"][label]["score"] for r in rows]
    draw = np.random.default_rng(seed).integers(len(a), size=(n_draws, len(a)))
    result = {}
    for name, count, unit in (("sse", "n", "xyz_m"), ("right_sse", "nr", "right_px")):
        keep = np.array([i[count] == j[count] and i[count] > 0 for i, j in zip(a, b)])
        n = np.array([i[count] for i in a]) * keep
        aa = np.array([i[name] for i in a]) * keep
        bb = np.array([i[name] for i in b]) * keep
        nn = n[draw].sum(axis=1)
        good = nn > 0
        diffs = np.sqrt(bb[draw].sum(axis=1)[good] / nn[good]) - np.sqrt(
            aa[draw].sum(axis=1)[good] / nn[good]
        )
        result[unit] = dict(
            common=int(n.sum()),
            improved_trials=int(((bb < aa) & keep).sum()),
            baseline=float(np.sqrt(aa.sum() / n.sum())) if n.sum() else None,
            candidate=float(np.sqrt(bb.sum() / n.sum())) if n.sum() else None,
            bootstrap95=(
                np.quantile(diffs, [0.025, 0.975]).tolist() if len(diffs) else None
            ),
        )
    return result


def score(raw, locked):
    protocol = locked["protocol"]
    cal = read_json(OUT / "interval-seal.json")
    saved = cal.pop("interval_sha")
    if (
        cal["selection_sha"] != locked["seal_sha"]
        or saved != digest(cal)
        or cal["left_sha"] != digest(read_json(OUT / "left-seal.json"))
    ):
        raise ValueError("Interval calibration does not match the sealed test fits")
    rows = {}
    stress_rows = {}
    for key in protocol["test"]:
        row = left_record(key, locked)
        f, excluded = read_reference(raw, key)
        good = np.isfinite(f["ref"]).all(axis=1)
        truth = np.linalg.norm(f["ref"][good] - f["cam"].center, axis=1)
        methods = {}
        for m, fit in row["scenarios"]["native"]["nominal"].items():
            band = dict(
                target=int(good.sum()), n=0, hit=0, whole=False, width_sum_m=None
            )
            if fit["status"] == "ok" and good.any():
                pred, sd = radial(fit, f["t"][good], f["cam"].center)
                q = cal["multipliers"][m]
                width = sd * (np.inf if q is None else q)
                hits = np.abs(pred - truth) <= width
                band.update(
                    n=len(sd),
                    hit=int(hits.sum()),
                    whole=bool(hits.all()),
                    width_sum_m=float(2 * width.sum()) if q is not None else None,
                )
            methods[m] = dict(score=score_field(f, fit), interval=band)
        rows[key] = dict(methods=methods, reference_exclusions=excluded)
        for scenario, s in row["scenarios"].items():
            for pat, amplitudes in s["changes"].items():
                for amp, p in amplitudes.items():
                    group = stress_rows.setdefault("/".join([scenario, pat, amp]), {})
                    for m, v in p["models"].items():
                        er = score_field(f, v["fit"])
                        group.setdefault(m, []).append(
                            dict(trial=key, change=v["change"], error=er)
                        )
    stats = {}
    for m in protocol["methods"]:
        intervals = [r["methods"][m]["interval"] for r in rows.values()]
        widths = [b["width_sum_m"] for b in intervals if b["n"]]
        n = sum(b["n"] for b in intervals)
        stats[m] = dict(
            pooled=pool([r["methods"][m]["score"] for r in rows.values()]),
            interval=dict(
                target=sum(b["target"] for b in intervals),
                forecast=n,
                hit=sum(b["hit"] for b in intervals),
                whole=sum(b["whole"] for b in intervals),
                mean_width_m=sum(widths) / n if n and None not in widths else None,
            ),
            paired=paired(
                list(rows.values()),
                m,
                "frozen",
                protocol["bootstrap_trials"],
                protocol["bootstrap_seed"],
            ),
        )
    stability = {}
    for group, models in stress_rows.items():
        stability[group] = {}
        for m, rr in models.items():
            changes = [r["change"] for r in rr if r["change"]["n"]]
            n = sum(c["n"] for c in changes)
            rms = [np.sqrt(c["sse"] / c["n"]) for c in changes]
            stability[group][m] = dict(
                target=sum(r["change"]["target"] for r in rr),
                n=n,
                mean_square_change=sum(c["sse"] for c in changes) / n if n else None,
                p90_flight_rms_m=float(np.quantile(rms, 0.9)) if rms else None,
                rms_ray_m=(
                    float(np.sqrt(sum(c["radial_sse"] for c in changes) / n))
                    if n
                    else None
                ),
                rms_transverse_m=(
                    float(np.sqrt(sum(c["transverse_sse"] for c in changes) / n))
                    if n
                    else None
                ),
                max_point_m=max((c["max_m"] for c in changes), default=None),
                perturbed_accuracy=pool([r["error"] for r in rr]),
            )
    report = dict(
        selection_sha=locked["seal_sha"],
        left_sha=cal["left_sha"],
        calibration_sha=saved,
        methods=stats,
        trials=rows,
        finite_stability=stability,
        stress_trials=stress_rows,
    )
    write_json(OUT / "scores.json", report)
    print({m: v["pooled"] for m, v in stats.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--phase", choices=("seal", "fit", "calibrate", "score"), required=True
    )
    cli.add_argument("--raw", type=Path, default=RAW / "vicon_dataset")
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    if args.phase == "seal":
        print(seal(args.raw)["seal_sha"])
    elif args.phase == "fit":
        fit_left(args.raw, check_seal(), args.workers)
    elif args.phase == "calibrate":
        calibrate(args.raw, check_seal())
    else:
        score(args.raw, check_seal())
