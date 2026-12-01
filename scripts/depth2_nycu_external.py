"""Date-held-out external development on complete left-camera flights with court and player constraints."""

import argparse
import numpy as np

from badminton.camera import Camera
from badminton.depth2_nycu_model import DepthModel, states
from badminton.posterior import fit_map
from scripts.depth2_nycu_develop import BASE, OUT, read_json, write_json
from scripts.stage65_nycu import calibrate_k
from scripts.depth2_nycu_field import calibration_block, field_prior, score_field
from scripts.depth2_nycu_external_people import PEOPLE, associate
from scripts.depth2_nycu_external_index import INDEX, RAW
from scripts.depth_nycu_fit import reference, stream


# The original NYCU world has court length along y, while the frozen stroke MAP expects length along x.
ROTATE = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
MODELS = (
    "legacy_bounds",
    "fixed",
    "shrink",
    "shared_field",
    "height",
    "foot",
    "wrist",
    "terminal",
    "foot_terminal",
    "wrist_terminal",
    "shrink_foot",
    "shrink_foot_terminal",
)


def left_input(path, key):
    c, _, t, seen, uv = stream(path / key, "L")
    return dict(key=key, cam=c, t=t, seen=seen, uv=uv, rect=c.rectify(uv[seen]))


def get_reference(path, key):
    f = left_input(path, key)
    t, xyz, right, seen, uv, excluded = reference(path / key, BASE)
    np.testing.assert_array_equal(t, f["t"])
    f.update(ref=xyz, right=right, right_seen=seen, right_uv=uv, exclusions=excluded)
    return f


def nearest_wrist(p, uv):
    if p is None or not p["wrists"]:
        return None
    return min(p["wrists"], key=lambda w: np.linalg.norm(np.asarray(w["uv"]) - uv))


def anchor(people, f, kind):
    uv = f["uv"][f["seen"]][0]
    p = associate(people, uv)
    if p is None:
        return None
    if kind == "wrist":
        w = nearest_wrist(p, uv)
        if w is None:
            return None
        return np.asarray(w["xyz"])
    return np.r_[p["xy"], 0.0]


def relative(theta, a):
    p = np.asarray(theta)
    u = p[3:5] / max(np.linalg.norm(p[3:5]), 1e-6)
    v = np.array([-u[1], u[0]])
    delta = p[:3] - a
    return np.array([delta[:2] @ u, delta[:2] @ v, delta[2]])


def calibration(path):
    ix = read_json(INDEX)
    rows = {}
    for key, item in ix["trials"].items():
        if item["role"] != "dev" or key in ix["excluded"]:
            continue
        f = get_reference(path, key)
        cal = calibrate_k(f["t"], f["ref"])
        f.update(k=cal["k_m_inv"], theta=np.asarray(cal["theta"]))
        h, b = calibration_block(f)
        valid = np.isfinite(f["ref"]).all(axis=1)
        # The source may omit the last reference. End-height training requires the actual last clip frame.
        rows[key] = dict(
            group=item["group"],
            theta=cal["theta"],
            k=cal["k_m_inv"],
            reference_count=int(valid.sum()),
            reference_fit_rmse=cal["stereo_fit_rmse_m"],
            expected=len(valid),
            end_m=float(f["ref"][-1, 2]) if valid[-1] else None,
            end_speed_z=float(states(f["theta"], [f["t"][-1]], f["k"])[0, 5]),
            exclusions=f["exclusions"],
            h=h.tolist(),
            b=b.tolist(),
            first_uv=f["uv"][f["seen"]][0].tolist(),
        )
    write_json(OUT / "external-training.json", rows)


def location_scale(rows, floor):
    arr = np.asarray(rows, float)
    if len(arr) < 4:
        return None
    mean = np.median(arr, axis=0)
    # Winsorize only covariance estimation. A Student-t residual retains every launch in evaluation.
    spread = np.maximum(1.4826 * np.median(np.abs(arr - mean), axis=0), floor)
    dif = np.clip(arr - mean, -3 * spread, 3 * spread)
    cov = np.atleast_2d(np.cov(dif.T)) * (1 + 1 / len(arr)) + np.diag(np.asarray(floor) ** 2)
    return dict(mean=np.atleast_1d(mean).tolist(), cov=cov.tolist(), n=len(arr))


def train_for_date(training, people, heldout_group):
    selected = {k: r for k, r in training.items() if r["group"] != heldout_group}
    k = np.array([r["k"] for r in selected.values()])
    # The same-date stereo development shots cannot influence parameters used on this held-out camera.
    prior = dict(
        training_ids=list(selected),
        k=float(k.mean()),
        logsd=float(np.std(np.log(k), ddof=1) * np.sqrt(1 + 1 / len(k))),
    )
    blocks = [(np.array(v["h"]), np.array(v["b"])) for v in selected.values()]
    fields = field_prior(blocks, ["accel_xy", "image_power"], prior["k"])
    prior["field"] = fields["accel_xy"]
    prior["power"] = fields["image_power"]
    prior["median_logk"] = float(np.median(np.log(k)))
    prior["robust_logsd"] = float(max(0.02, 1.4826 * np.median(np.abs(np.log(k) - prior["median_logk"]))))
    prior["height"] = location_scale([[r["theta"][2]] for r in selected.values()], [0.20])
    prior["terminal"] = location_scale(
        [[r["end_m"]] for r in selected.values() if r["end_m"] is not None], [0.025]
    )
    markers = []
    for r in selected.values():
        if r["end_m"] is not None and "end_speed_z" in r:
            markers.append(r["end_m"] - max(0.0, -r["end_speed_z"]) / 240.0)
    prior["contact_marker_height_m"] = float(np.clip(np.median(markers), -0.02, 0.04)) if markers else 0.0
    for kind in ("foot", "wrist"):
        rows = []
        velocities = []
        for key, r in selected.items():
            f = dict(uv=np.array([r["first_uv"]]), seen=np.array([True]))
            a = anchor(people[key], f, kind)
            if a is not None:
                rows.append(relative(r["theta"], a))
                velocities.append([np.linalg.norm(r["theta"][3:5]), 0.0, r["theta"][5]])
        prior[kind] = location_scale(rows, [0.30, 0.30, 0.20])
        if len(rows) >= 4:
            offsets = np.asarray(rows)
            speeds = np.asarray(velocities)
            delta = speeds - speeds.mean(axis=0)
            # Time between actual contact and measurement-window origin is approximate.
            # Estimate an effective mean on other dates; uncertainty in this interval is retained below.
            lag = float(
                np.clip(
                    np.sum(delta * (offsets - offsets.mean(axis=0))) / max(np.sum(delta**2), 1e-9), 0.0, 0.060
                )
            )
            prior[kind + "_lag"] = dict(lag=lag, **location_scale(offsets - lag * speeds, [0.30, 0.30, 0.20]))
    return prior


class CourtModel(DepthModel):
    def __init__(self, f, people, prior, method):
        self.lab_rotation = np.eye(3) if method == "legacy_bounds" else ROTATE
        old = f["cam"].ideal
        cam = Camera(old.image_size, old.focal_px, old.R @ self.lab_rotation.T, old.t)
        k = prior["k"]
        accel = np.zeros(3)
        gamma = 0.0
        if method == "shared_field":
            k = prior["field"]["k"]
            accel[:2] = prior["field"]["accel_xy"]
        if "power" in method:
            k = prior["power"]["k"]
            gamma = float(np.clip(prior["power"]["gamma"], -0.8, 0.8))
        extra = dict(fixed_k=k)
        if "shrink" in method:
            extra = dict(fixed_k=None, k_prior_median=k, log_k_sd=max(0.015, prior["logsd"]))
        if "robust" in method:
            extra = dict(
                fixed_k=None, k_prior_median=np.exp(prior["median_logk"]), log_k_sd=prior["robust_logsd"]
            )
        self.launch_lag = 0.0
        self.launch = None
        self.contaminated_anchor = "safe" in method
        self.initial_height = prior["height"] if method == "height" else None
        requested = "wrist" if "wrist" in method else "foot" if "foot" in method else None
        if requested:
            for kind in ("wrist", "foot") if requested == "wrist" else ("foot",):
                a = anchor(people, f, kind)
                g = prior[kind]
                if "lag" in method and kind + "_lag" in prior:
                    g = prior[kind + "_lag"]
                    self.launch_lag = g["lag"]
                if a is not None and g is not None:
                    self.launch = (
                        kind,
                        a,
                        np.asarray(g["mean"]),
                        np.linalg.inv(np.linalg.cholesky(g["cov"])),
                    )
                    break
        self.end_factor = prior["terminal"] if "terminal" in method else None
        self.event = (prior["contact_marker_height_m"], float(f["t"][-1])) if "event" in method else None
        self.clip_end = float(f["t"][-1])
        self.physical_accel = accel
        super().__init__(
            cam,
            f["t"][f["seen"]],
            f["rect"],
            sigma_px=BASE["sigma_rectified_px"],
            accel_xy=(self.lab_rotation @ accel)[:2],
            gamma=gamma,
            **extra
        )

    def _evaluate(self, x, strict):
        r = super()._evaluate(x, strict)
        if r is None:
            return None
        extras = []
        if self.launch is not None:
            kind, anchor_xyz, mu, whiten = self.launch
            vec = np.r_[self.lab_rotation.T @ x[:3], self.lab_rotation.T @ x[3:6]]
            offset = relative(vec, anchor_xyz) - mu
            if self.launch_lag:
                offset -= self.launch_lag * np.array([np.linalg.norm(vec[3:5]), 0.0, vec[5]])
            e = whiten @ offset
            q = e @ e
            scale = np.sqrt(7 * np.log1p(q / 4) / q) if q else np.sqrt(7 / 4)
            if self.contaminated_anchor and q:
                # A missed hitter can leave *only the receiver* in the image detections.
                # Give the uninformative association a finite likelihood, capping the influence of a wrong person.
                loss = -2 * np.log(0.20 + 0.80 * np.exp(-0.5 * q * scale**2))
                scale = np.sqrt(loss / q)
            extras.extend(e * scale)
        if self.initial_height:
            g = self.initial_height
            extras.append((x[2] - g["mean"][0]) / np.sqrt(g["cov"][0][0]))
        if self.end_factor:
            g = self.end_factor
            e = (self.end_state(x)[0] - g["mean"][0]) / np.sqrt(g["cov"][0][0])
            extras.append(np.sign(e) * np.sqrt(5 * np.log1p(e * e / 4)))
        if self.event is not None:
            marker, _ = self.event
            z, vz = self.end_state(x)
            # The publisher's 120 Hz acquisition spans racket separation through landing.
            # At the last sample the next downward crossing may be anywhere in one frame.
            lo = marker
            hi = marker + max(-vz, 0.0) / 120.0
            outside = min(0.0, z - lo) + max(0.0, z - hi)
            extras.append(np.sign(outside) * np.sqrt(5 * np.log1p((outside / 0.02) ** 2 / 4)))
        return np.r_[r, extras] if extras else r

    def end_state(self, x):
        theta, k = self.unpack(x)
        if self.grid[-1] == self.clip_end:
            last = self._states(*theta[3:], k)[-1]
            return theta[2] + last[2], last[5]
        last = states(theta, [self.clip_end], k, self.gamma, self.wind_xy, self.accel_xy)[0]
        return last[2], last[5]


def fit(f, people, prior, method):
    model = CourtModel(f, people, prior, method)
    try:
        mode = fit_map(model, max_nfev=700)
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        return dict(status="failed", reason=str(exc))
    x, k = model.unpack(mode.x)
    trans = np.eye(len(mode.x))
    trans[:3, :3] = trans[3:6, 3:6] = model.lab_rotation.T
    theta = trans[:6, :6] @ x
    cov = trans @ mode.cov @ trans.T
    return dict(
        status="ok",
        theta=theta.tolist(),
        k=float(k),
        gamma=model.gamma,
        variable_k=model.fixed_k is None,
        accel_xy=model.physical_accel[:2].tolist(),
        wind_xy=[0.0, 0.0],
        covariance=cov.tolist(),
        start_anchor=model.launch[0] if model.launch else None,
    )


def develop(path):
    from scripts.depth2_nycu_develop import pool

    data = read_json(OUT / "external-training.json")
    people = read_json(PEOPLE)["trials"]
    priors = {g: train_for_date(data, people, g) for g in range(3)}
    rows = {}
    for key, r in data.items():
        f = get_reference(path, key)
        methods = {}
        for m in MODELS:
            result = fit(f, people[key], priors[r["group"]], m)
            methods[m] = dict(fit=result, score=score_field(f, result))
        rows[key] = dict(group=r["group"], methods=methods)
        print(key, flush=True)
    pooled = {}
    for g in ["all", 0, 1, 2]:
        eligible = [r for r in rows.values() if g == "all" or r["group"] == g]
        pooled[str(g)] = {m: pool([r["methods"][m]["score"] for r in eligible]) for m in MODELS}
    write_json(OUT / "external-development.json", dict(priors=priors, pooled=pooled, trials=rows))
    print(pooled["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["calibrate", "develop"], required=True)
    args = parser.parse_args()
    if args.phase == "calibrate":
        calibration(RAW)
    else:
        develop(RAW)
