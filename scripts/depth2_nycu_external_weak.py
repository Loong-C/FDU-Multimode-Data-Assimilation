"""Targeted native-pixel sensitivity on the three preselected external replay flights."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from badminton.depth_information import scaled_jacobian
from badminton.posterior import PosteriorModel, flight_states, soft_l1_residual
from scripts.depth2_nycu_external import RAW, PEOPLE, left_input, get_reference
from scripts.depth2_nycu_external_confirm import DEST, BASE, locked, left_record, solve
from scripts.depth2_nycu_deployment import compare_paths
from scripts.depth2_nycu_develop import read_json, write_json
from scripts.depth2_nycu_field import predict, score_field
from scripts.depth_nycu_fit import digest
from scripts.stage65_nycu import fit_left


DIR = DEST / "amplified-pixels"
IDS = ("009", "112", "183")


def local_direction(f, nominal):
    cam, seen = f["cam"], f["seen"]
    t = f["t"]
    uv = f["uv"][seen]
    x = np.asarray(nominal["theta"])
    k = nominal["k"]
    rect = cam.rectify(uv)
    model = PosteriorModel(
        cam.ideal,
        t[seen],
        rect,
        sigma_px=BASE["sigma_rectified_px"],
        fixed_k=k,
        robust_scale=BASE["robust_scale"],
    )
    J = scaled_jacobian(model.residual, x, model.std)
    world = lambda q: flight_states(q, t, k)[:, :3]
    W = scaled_jacobian(world, x, model.std).reshape(-1, len(x)) / np.sqrt(len(t))
    raw = np.einsum("nij,nj->ni", model.whitener, cam.ideal.project(world(x)[seen]) - rect)
    _, weight = soft_l1_residual(raw, BASE["robust_scale"], derivative=True)
    # The perturbation budget is in distorted, native image pixels.
    h = 0.001
    rectify_jac = np.stack(
        [(cam.rectify(uv + h * axis) - cam.rectify(uv - h * axis)) / (2 * h) for axis in np.eye(2)], axis=-1
    )
    block = weight[:, :, None] * (model.whitener @ rectify_jac)
    B = np.zeros((len(J), 2 * len(uv)))
    for i, a in enumerate(block):
        B[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = a
    # Retain broad launch priors. Do not count an active inequality as an observed measurement.
    H = W @ np.linalg.lstsq(J, B, rcond=1e-10)[0]
    _, s, Vt = np.linalg.svd(H, full_matrices=False)
    v = Vt[0].reshape(-1, 2)
    v /= np.max(np.linalg.norm(v, axis=1))
    if v.ravel()[np.argmax(np.abs(v))] < 0:
        v = -v
    out = np.zeros_like(f["uv"])
    out[seen] = v
    Jp = J[: 2 * len(uv)]
    return out, dict(
        scales=model.std.tolist(),
        observation_singular=np.linalg.svd(Jp, compute_uv=False).tolist(),
        map_singular=np.linalg.svd(J, compute_uv=False).tolist(),
        predicted_rms_1px_m=float(np.linalg.norm(H @ v.ravel())),
        gain_per_unit_input_l2_m=float(s[0]),
        input_rms_px=float(np.linalg.norm(v) / np.sqrt(len(v))),
        max_input_px=float(np.linalg.norm(v, axis=1).max()),
        end_height_m=float(model.final_height(x)),
        minimum_box_slack_standardized=float(
            np.minimum((x - model.lower) / model.std, (model.upper - x) / model.std).min()
        ),
    )


def baseline_equivalence(lock, manifest):
    """The archived research wrapper has a 700-iteration ceiling. Check the original 1500-limit entry."""
    differences = {}
    for k, row in lock["index"].items():
        if row["role"] != "test":
            continue
        frozen = left_record(k, lock, manifest)["native"]["nominal"]["frozen"]
        out = fit_left(RAW / k, frozen["k"], BASE["robust_scale"], BASE)
        if out["status"] != "ok":
            raise ValueError("Frozen entry failed on " + k)
        f = left_input(RAW, k)
        old = flight_states(out["theta"], f["t"], frozen["k"])[:, :3]
        delta = old - predict(frozen, f["t"])[:, :3]
        differences[k] = float(np.linalg.norm(delta, axis=1).max())
    return differences


def fit_all():
    lock = locked()
    manifest = read_json(DEST / "left-seal.json")
    primary = lock["protocol"]["primary"]
    people = read_json(PEOPLE)["trials"]
    rows = {}
    for key in IDS:
        f = left_input(RAW, key)
        prior = lock["priors"][str(lock["index"][key]["group"])]
        base = left_record(key, lock, manifest)["native"]["nominal"]
        direction, detail = local_direction(f, base["frozen"])
        runs = []
        for amp in (1, 2, 3):
            for sign in (-1, 1):
                uv = f["uv"] + sign * amp * direction
                changed = dict(f, uv=uv, rect=f["cam"].rectify(uv[f["seen"]]))
                for method in ("frozen", primary):
                    z = solve(changed, people[key], prior, method)
                    z.pop("covariance", None)
                    runs.append(
                        dict(
                            method=method,
                            sign=sign,
                            amplitude_px=amp,
                            change=compare_paths(base[method], z, f),
                            fit=z,
                        )
                    )
        rows[key] = dict(info=detail, direction=direction.tolist(), runs=runs)
    eq = baseline_equivalence(lock, manifest)
    result = dict(
        selection=lock["seal_sha"],
        source=sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest(),
        nominal_baseline_max_point_difference_original_stage65_m=eq,
        trials=rows,
    )
    DIR.mkdir(exist_ok=True)
    write_json(DIR / "left.json", dict(result, sha=digest(result)))
    print("Original baseline max discrepancy (m)", max(eq.values()))


def score_and_plot():
    lock = locked()
    left = read_json(DIR / "left.json")
    sha = left.pop("sha")
    if digest(left) != sha or lock["seal_sha"] != left["selection"]:
        raise ValueError("Targeted left prediction seal mismatch")
    if left["source"] != sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest():
        raise ValueError("Targeted diagnostic code changed after the left fits")
    manifest = read_json(DEST / "left-seal.json")
    primary = lock["protocol"]["primary"]
    fig = Figure(figsize=(11.5, 6.2), layout="constrained")
    axes = fig.subplots(2, 3)
    results = {}
    for column, key in enumerate(IDS):
        datum = left["trials"][key]
        f = get_reference(RAW, key)
        nom = left_record(key, lock, manifest)["native"]["nominal"]
        rows = []
        direction = np.asarray(datum["direction"])
        axes[0, column].plot(f["t"], direction[:, 0], label="horizontal")
        axes[0, column].plot(f["t"], direction[:, 1], label="vertical")
        axes[0, column].set(title="Flight " + key, xlabel="Time (s)", ylabel="Input direction (px)")
        if column == 0:
            axes[0, column].legend(fontsize=8)
        for method, color in (("frozen", "#797f8b"), (primary, "#008473")):
            for sign, style in ((-1, "--"), (1, "-")):
                mm = [s for s in datum["runs"] if s["method"] == method and s["sign"] == sign]
                values = []
                for s in mm:
                    score = score_field(f, s["fit"])
                    delta = s["change"]
                    rms = np.sqrt(delta["sse"] / delta["n"]) if delta["n"] else None
                    values.append(rms)
                    rows.append(
                        dict(
                            method=method,
                            sign=sign,
                            amplitude_px=s["amplitude_px"],
                            path_rms_m=rms,
                            change=delta,
                            score=score,
                        )
                    )
                name = "Frozen" if method == "frozen" else "Selected"
                axes[1, column].plot(
                    (0, 1, 2, 3), [0, *values], style + "o", color=color, label=f"{name} {sign:+}"
                )
        axes[1, column].set(
            xlabel="Max native-pixel displacement", ylabel="Refit path change RMS (m)", xticks=[0, 1, 2, 3]
        )
        if column == 0:
            axes[1, column].legend(fontsize=8)
        results[key] = dict(nominal={m: score_field(f, nom[m]) for m in ("frozen", primary)}, runs=rows)
    fig.savefig(DIR / "amplified-pixels.png", dpi=160)
    write_json(DIR / "scores.json", dict(sealed_left_sha=sha, trials=results))
    for k, r in results.items():
        print(
            k,
            [
                (v["method"], v["sign"], round(v["path_rms_m"], 3))
                for v in r["runs"]
                if v["amplitude_px"] == 3
            ],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", required=True, choices=("fit", "score"))
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        (fit_all if args.phase == "fit" else score_and_plot)()
