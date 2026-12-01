"""Read-only independent audit of the external NYCU split, predictions, errors, intervals and replays."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import subprocess

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from badminton.flight import GRAVITY
from badminton.replay_nycu import nycu_samples
from scripts.depth2_nycu_external import get_reference, left_input
from scripts.depth2_nycu_external_confirm import solve
from scripts.depth2_nycu_holdout import radial

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/depth2/nycu"
D = OUT / "external-confirmation"
RAW = ROOT / "data/raw/nycu-depth2/trajectories_dataset"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def flight(z, t):
    assert (
        z["status"] == "ok"
        and z.get("gamma", 0) == 0
        and not np.any(z.get("accel_xy", [0, 0]))
        and not np.any(z.get("wind_xy", [0, 0]))
    )

    def ode(_, state):
        v = state[3:]
        return np.r_[v, -z["k"] * np.linalg.norm(v) * v - [0, 0, GRAVITY]]

    sol = solve_ivp(
        ode, [0, t[-1]], z["theta"], t_eval=t, method="DOP853", rtol=1e-9, atol=1e-11
    )
    assert sol.success
    return sol.y[:3].T


def rmse(x, n):
    return float(np.sqrt(np.sum(x) / np.sum(n)))


def verify():
    legacy_commit = "bd63e6eefae4d924409606ef7f22dd64f80ac5f1"
    legacy_configs = {}
    for path in ("configs/depth-study/nycu.json", "configs/stage65/nycu.json"):
        git_path = f"{legacy_commit}:{path}"
        blob = subprocess.check_output(["git", "show", git_path], cwd=ROOT)
        working = (ROOT / path).read_bytes()
        normalized = working.replace(b"\r\n", b"\n")
        assert normalized == blob
        legacy_configs[path] = dict(
            lf_sha256=sha256(normalized).hexdigest(),
            original_blob=subprocess.check_output(
                ["git", "rev-parse", git_path], cwd=ROOT
            ).decode().strip(),
            raw_bytes_equal=(working == blob),
        )
    sel = read(D / "selection.json")
    left = read(D / "left-seal.json")
    cal = read(D / "interval-seal.json")
    results = read(D / "scores.json")
    primary = sel["protocol"]["primary"]
    expected = read(ROOT / "configs/depth2/nycu-external-selected.json")
    assert sel["protocol"] == expected
    assert (
        digest({k: v for k, v in sel.items() if k != "seal_sha"})
        == sel["seal_sha"]
        == left["selection"]
        == cal["selection"]
        == results["selection_sha"]
    )
    assert digest(left) == cal["left_sha"] == results["left_sha"]
    assert (
        digest({k: v for k, v in cal.items() if k != "interval_sha"})
        == cal["interval_sha"]
        == results["interval_sha"]
    )
    for n, h in sel["source_hashes"].items():
        assert (
            sha256((ROOT / n).read_text(encoding="utf8").encode()).hexdigest() == h
        ), n
    sources = {
        "development_inputs": "external-development-manifest.json",
        "reserved_inputs": "external-manifest.json",
        "training": "external-training.json",
        "people": "external-people.json",
        "index": "external-index.json",
    }
    for name, file in sources.items():
        assert digest(read(OUT / file)) == sel["source_records"][name]
    assert (
        sha256((ROOT / "data/raw/nycu-stereo6/README.md").read_bytes()).hexdigest()
        == sel["source_records"]["acquisition_readme"]
    )
    ix = read(OUT / "external-index.json")
    assert (
        sel["index"] == ix["trials"]
        and ix["excluded"] == sel["excluded"] == []
        and not ix["overlap"]
    )
    dev = read(ROOT / "configs/depth2/nycu-external-development.json")["blocks"]
    test = read(ROOT / "configs/depth2/nycu-external.json")["blocks"]
    ids = {}
    for g, (train, reserved) in enumerate(zip(dev, test)):
        for role, values in (
            ("dev", train[:9]),
            ("interval", train[9:]),
            ("test", reserved),
        ):
            ids[g, role] = {f"{v:03}" for v in values}
            assert ids[g, role] == {
                key
                for key, r in sel["index"].items()
                if (r["group"], r["role"]) == (g, role)
            }
    assert sum(map(len, ids.values())) == len(set().union(*ids.values())) == 72
    people = read(OUT / "external-people.json")["trials"]
    training = read(OUT / "external-training.json")
    for g in range(3):
        prior = sel["priors"][str(g)]
        train = set().union(*(ids[h, "dev"] for h in range(3) if h != g))
        assert set(prior["training_ids"]) == train and len(train) == 18
        ks = np.array([training[k]["k"] for k in train])
        np.testing.assert_allclose(prior["k"], ks.mean(), rtol=1e-12)
        np.testing.assert_allclose(
            prior["median_logk"], np.median(np.log(ks)), rtol=1e-12
        )
    files = 0
    for file in ("external-manifest.json", "external-development-manifest.json"):
        for key, entry in read(OUT / file)["selected"].items():
            for name, checksum in entry["sha256"].items():
                with (RAW / key / name).open("rb") as f:
                    h = sha256()
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(block)
                assert h.hexdigest() == checksum
                files += 1
    reserved = set().union(*(ids[g, "test"] for g in range(3)))
    interval = set().union(*(ids[g, "interval"] for g in range(3)))
    assert (
        set(left["hashes"]) == reserved | interval
        and set(results["trials"]) == reserved
        and set(cal["calibration"]) == interval
    )
    for key, h in left["hashes"].items():
        z = read(D / "left" / (key + ".json"))
        assert digest(z) == h and z["seal_sha"] == sel["seal_sha"] and z["trial"] == key

    # Refit one member per date in an isolated directory containing only L files.
    # Its body features and training priors are reused from the sealed records.
    reproduced = []
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for g in range(3):
            key = min(reserved & ids[g, "test"])
            (root / key).mkdir()
            for suffix in (".cfg", ".avi", "_ball.csv"):
                source = RAW / key / ("CameraReaderL" + suffix)
                dest = root / key / source.name
                # Temporary reference copies belong solely to this audit, never to a sealed dataset.
                shutil.copyfile(source, dest)
            f = left_input(root, key)
            expected = read(D / "left" / (key + ".json"))["scenarios"]["native"][
                "nominal"
            ][primary]
            z = solve(f, people[key], sel["priors"][str(g)], primary)
            np.testing.assert_allclose(
                z["theta"], expected["theta"], atol=3e-5, rtol=1e-6
            )
            np.testing.assert_allclose(z["k"], expected["k"], atol=1e-8, rtol=1e-6)
            reproduced.append(key)

    quantiles = {}
    for g in range(3):
        scores = []
        for key in sorted(ids[g, "interval"]):
            f = get_reference(RAW, key)
            mask = np.isfinite(f["ref"]).all(1)
            z = read(D / "left" / (key + ".json"))["scenarios"]["native"]["nominal"][
                primary
            ]
            pred, sd = radial(z, f["t"][mask], f["cam"].center)
            truth = np.linalg.norm(f["ref"][mask] - f["cam"].center, axis=1)
            score = np.max(abs(pred - truth) / sd)
            np.testing.assert_allclose(
                score, cal["calibration"][key]["scores"][primary], rtol=3e-6
            )
            scores.append(score)
        q = max(scores)
        np.testing.assert_allclose(q, cal["multipliers"][str(g)][primary], rtol=3e-6)
        quantiles[g] = q

    errors = defaultdict(list)
    interval_width = []
    hit = whole = target = total = right = tri = 0
    missing = Counter()
    stress = defaultdict(list)
    replay = {
        s["id"]: s
        for s, p in nycu_samples(include_depth=True)
        if s["id"].startswith("nycu-main-")
    }
    assert set(replay) == {"nycu-main-" + min(ids[g, "test"]) for g in range(3)}
    replay_frames = 0
    for key in sorted(reserved):
        f = get_reference(RAW, key)
        t, cam = f["t"], f["cam"]
        good = np.isfinite(f["ref"]).all(1)
        rec = read(D / "left" / (key + ".json"))["scenarios"]
        g = sel["index"][key]["group"]
        total += len(t)
        right += int(f["right_seen"].sum())
        tri += int(good.sum())
        missing.update(f["exclusions"])
        for m, z in rec["native"]["nominal"].items():
            xyz = flight(z, t)
            er = np.sum((xyz[good] - f["ref"][good]) ** 2)
            r = f["right_seen"] & (xyz @ f["right"].R[2] + f["right"].t[2] > 0.0)
            assert r.sum() == f["right_seen"].sum()
            uv = f["right"].project(xyz[r])
            np.testing.assert_array_less(-1e-10, uv)
            assert np.all(uv < f["right"].image_size)
            ed = np.sum((uv - f["right_uv"][r]) ** 2)
            stored = results["trials"][key]["methods"][m]["score"]
            np.testing.assert_allclose(
                [er, ed], [stored["sse"], stored["right_sse"]], rtol=4e-6, atol=2e-6
            )
            errors[m].append([er, good.sum(), ed, r.sum()])
            if m == primary:
                distance, sd = radial(z, t[good], cam.center)
                half = quantiles[g] * sd
                contains = (
                    abs(distance - np.linalg.norm(f["ref"][good] - cam.center, axis=1))
                    <= half
                )
                interval_width.extend(2 * half)
                whole += int(contains.all())
                hit += int(contains.sum())
                target += len(contains)
        for scenario, entry in rec.items():
            for m in sel["protocol"]["stress"]["methods"]:
                base = flight(entry["nominal"][m], t)
                for pat, amps in entry["changes"].items():
                    for amp, pert in amps.items():
                        p = flight(pert[m]["fit"], t)
                        d = np.linalg.norm(p - base, axis=1)
                        k = f"{scenario}/{pat}/{amp}"
                        np.testing.assert_allclose(
                            d.max(), pert[m]["change"]["max_m"], rtol=3e-6, atol=2e-7
                        )
                        stress[k, m].append([np.sum(d * d), len(d), max(d)])
        sample = replay.get("nycu-main-" + key)
        if sample:
            np.testing.assert_allclose(t, sample["times"], rtol=0, atol=1e-12)
            for v in sample["variants"]:
                scenario, m = v["id"].split("-", 1)
                points = np.array([p for seg in v["segments"] for p in seg["points"]])
                np.testing.assert_allclose(points[:, 0], t, atol=1e-12)
                z = (
                    rec[scenario]["changes"]["short_block"]["3"][m[:-4]]["fit"]
                    if m.endswith("-3px")
                    else rec[scenario]["nominal"][m]
                )
                np.testing.assert_allclose(
                    flight(z, t), points[:, 1:], rtol=4e-6, atol=3e-7
                )
                replay_frames += len(t)
    models = {}
    for m, r in errors.items():
        err, n, ed, nr = np.array(r).T
        models[m] = [rmse(err, n), rmse(ed, nr)]
    bootstrap = {}
    draws = np.random.default_rng(sel["protocol"]["bootstrap_seed"]).integers(
        len(reserved), size=(10000, len(reserved))
    )
    archived = read(D / "diagnostics.json")["matched_ablations"]
    for control in ("event", "robust_event"):
        comparison = f"{control} -> {primary}"
        bootstrap[control] = {}
        a, b = np.asarray(errors[control]), np.asarray(errors[primary])
        for col, unit in ((0, "xyz_m"), (2, "right_px")):
            np.testing.assert_array_equal(a[:, col + 1], b[:, col + 1])
            counts = a[draws, col + 1].sum(axis=1)
            difference = np.sqrt(b[draws, col].sum(axis=1) / counts) - np.sqrt(
                a[draws, col].sum(axis=1) / counts
            )
            bounds = np.quantile(difference, [0.025, 0.975])
            np.testing.assert_allclose(
                bounds, archived[comparison][unit]["bootstrap95"], atol=2e-6
            )
            bootstrap[control][unit] = bounds.tolist()
    finite = {}
    for k in sorted({key for key, m in stress}):
        e, n, peak = np.array(stress[k, primary]).T
        eb, nb, _ = np.array(stress[k, "frozen"]).T
        ratio = (e.sum() / n.sum()) / (eb.sum() / nb.sum())
        p90 = float(np.quantile(np.sqrt(e / n), 0.9))
        assert n.sum() == nb.sum() == total
        np.testing.assert_allclose(
            [p90, ratio],
            [
                results["finite_stability"][k][primary]["p90_flight_rms_m"],
                results["finite_stability"][k][primary]["mean_square_change"]
                / results["finite_stability"][k]["frozen"]["mean_square_change"],
            ],
            rtol=5e-6,
        )
        finite[k] = dict(ratio=ratio, p90=p90, max_m=max(peak))
    return dict(
        legacy_configs=legacy_configs,
        left_replayed=reproduced,
        checked_files=files,
        source_frames=total,
        right_frames=right,
        triangulated=tri,
        exclusions=dict(missing),
        models=models,
        paired_bootstrap=bootstrap,
        interval=dict(
            point_hit=hit,
            points=target,
            whole=whole,
            trials=len(reserved),
            flight_cp95_lower=float(beta.ppf(0.025, whole, len(reserved) - whole + 1)),
            mean_width_m=float(np.mean(interval_width)),
            width_p50_p90_max=np.quantile(interval_width, [0.5, 0.9, 1]).tolist(),
            date_quantiles=quantiles,
        ),
        finite=finite,
        replay_positions=replay_frames,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(verify(), ensure_ascii=False, indent=2))
