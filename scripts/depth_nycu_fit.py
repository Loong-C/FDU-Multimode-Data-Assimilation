"""Calibrate on disjoint flights; produce left-only fits before scoring any test right labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from stage65_nycu import RAW, ROOT, calibrate_k, read_json, reference, stream
from badminton.posterior import PosteriorModel, fit_map, flight_states, local_curvature
from badminton.reconstruct import write_json


PROTOCOL = ROOT / "configs/depth-study/nycu.json"
OUT = ROOT / "results/depth-study/nycu"


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def protocols():
    study = read_json(PROTOCOL)
    sets = [study[key] for key in ("drag_training", "state_training", "interval_calibration", "test")]
    ids = sum(sets, [])
    if len(set(ids)) != len(ids) or set(ids) != {f"{i:03}" for i in range(1, 34)}:
        raise ValueError("Flight IDs must partition the released laboratory subset")
    return study, read_json(ROOT / study["stage65_protocol"])


def train_priors(raw, study, base):
    rows = {}
    for trial in study["drag_training"] + study["state_training"]:
        t, xyz, *_ = reference(raw / trial, base)
        rows[trial] = calibrate_k(t, xyz)
    k = np.array([rows[key]["k_m_inv"] for key in study["drag_training"]])
    state = np.array([rows[key]["theta"] for key in study["state_training"]])
    n, p = state.shape
    # Posterior predictive multivariate t for an unknown Gaussian mean and covariance.
    df = n - p
    scale = np.cov(state.T) * (n + 1) * (n - 1) / (n * df)
    np.linalg.cholesky(scale)
    return dict(training=rows, k_fixed=float(k.mean()), log_k_mean=float(np.log(k).mean()),
                log_k_sd=float(np.log(k).std(ddof=1) * np.sqrt(1 + 1 / len(k))),
                state_mean=state.mean(axis=0).tolist(), state_t_scale=scale.tolist(), state_df=df)


class LabStateModel(PosteriorModel):
    """Replace the six broad Gaussian launch factors by a learned joint Student t."""

    def __init__(self, *args, trained, **kwargs):
        super().__init__(*args, **kwargs)
        self.lab_mean = np.asarray(trained["state_mean"])
        self.lab_whitener = np.linalg.inv(np.linalg.cholesky(trained["state_t_scale"]))
        self.lab_df = trained["state_df"]

    def _evaluate(self, x, strict):
        residual = super()._evaluate(x, strict)
        if residual is None:
            return None
        r = self.lab_whitener @ (x[:6] - self.lab_mean)
        q = r @ r
        ratio = np.log1p(q / self.lab_df) / q if q > 0 else 1 / self.lab_df
        start = 2 * len(self.times)
        residual[start:start + 6] = r * np.sqrt((self.lab_df + 6) * ratio)
        return residual


def view_mask(clock, window, study):
    return clock <= study["prefix_seconds"] + 1e-12 if window == "prefix" else np.ones(len(clock), bool)


def fit_one(camera, clock, observed, pixels, model_name, window, trained, base, frozen):
    args = camera.ideal, clock[observed], camera.rectify(pixels[observed])
    opts = dict(sigma_px=base["sigma_rectified_px"], robust_scale=base["robust_scale"])
    if model_name in ("shared", "per_stroke"):
        # Archived left-only estimates; their batch covariance is unavailable.
        return {k: frozen[k] for k in ("status", "theta", "k_m_inv") if k in frozen}
    if model_name in ("fixed", "calibrated_fixed"):
        k = base["default_drag_m_inv"] if model_name == "fixed" else trained["k_fixed"]
        model = PosteriorModel(*args, fixed_k=k, **opts)
    else:
        opts.update(k_prior_median=np.exp(trained["log_k_mean"]), log_k_sd=trained["log_k_sd"])
        model = (LabStateModel(*args, trained=trained, **opts) if model_name == "lab_state_shrinkage"
                 else PosteriorModel(*args, **opts))
    if window == "full" and model_name in ("fixed", "calibrated_fixed"):
        if frozen["status"] != "ok":
            return dict(status="failed", reason=frozen.get("reason", "frozen fit failed"))
        np.testing.assert_allclose(k, frozen["k_m_inv"], rtol=1e-6)
        x = np.asarray(frozen["theta"])
        cov, *_ = local_curvature(model, x)
    else:
        fit = fit_map(model, max_nfev=1500)
        x, cov = fit.x, fit.cov
    theta, k = model.unpack(x)
    return dict(status="ok", theta=theta.tolist(), k_m_inv=float(k), state_cov=cov.tolist(),
                variable_k=model.fixed_k is None)


def left_fits(raw, study, base, trained):
    # File contains left-only parameter estimates, not archived scores or same-flight oracle fits.
    frozen = read_json(ROOT / "results/stage7a/stereo/left-fits.json")
    test = set(study["test"])
    for batch in frozen["batches"]:
        ids = set(batch["ids"])
        if ids & test and not ids <= test:
            raise ValueError("Frozen left-shared batch straddles the test boundary")
    output = {}
    for trial in study["interval_calibration"] + study["test"]:
        cam, _, clock, seen, pixels = stream(raw / trial, "L")
        flights = {}
        for window in study["fit_windows"]:
            observed = seen & view_mask(clock, window, study)
            methods = study["models"] + (study["extra_frozen_full_models"] if window == "full" else [])
            fits = {}
            for name in methods:
                try:
                    fits[name] = fit_one(cam, clock, observed, pixels, name, window, trained,
                                         base, frozen["fits"][trial].get(name))
                except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
                    fits[name] = dict(status="failed", reason=str(exc))
            flights[window] = dict(observed_frames=np.flatnonzero(observed).tolist(), fits=fits)
        output[trial] = flights
    return output


def radial_prediction(fit, times, center):
    """Delta-method SD of camera range from the joint launch and log-k covariance."""
    theta = np.asarray(fit["theta"])
    x = np.r_[theta, np.log(fit["k_m_inv"])] if fit["variable_k"] else theta.copy()

    def ranges(x):
        k = np.exp(x[6]) if fit["variable_k"] else fit["k_m_inv"]
        return np.linalg.norm(flight_states(x[:6], times, k)[:, :3] - center, axis=1)

    step = 2e-5 * np.maximum(np.abs(x), 1)
    jac = np.column_stack([(ranges(x + dx) - ranges(x - dx)) / (2 * h)
                           for dx, h in zip(np.diag(step), step)])
    variances = np.einsum("ij,jk,ik->i", jac, np.asarray(fit["state_cov"]), jac)
    if np.any(variances <= 0):
        raise ValueError("Nonpositive radial variance")
    return ranges(x), np.sqrt(variances)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW / "vicon_dataset")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study, base = protocols()
    trained = train_priors(args.raw, study, base)
    write_json(args.out / "training.json", trained)
    fits = left_fits(args.raw, study, base, trained)
    write_json(args.out / "left-fits.json", dict(study_sha=digest(study), base_sha=digest(base),
               training_sha=digest(trained), fits=fits, fits_sha=digest(fits)))


if __name__ == "__main__":
    main()
