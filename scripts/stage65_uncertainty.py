"""Recheck four-chain posterior convergence and position bands for frozen cases."""

import argparse
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from badminton.flight import DEFAULT_DRAG
from badminton.observations import ContactWindow, StrokeObservations
from badminton.posterior import fit_map, flight_states
from badminton.posterior_sampling import sample_posterior
from badminton.reconstruct import ROOT, write_json, write_rows
from scripts.stage65_broadcast import historical_shots
from scripts.stage65_simulation import CONFIG, make_case, make_model


OUT = ROOT / "results/stage65/posterior"
SETTINGS = CONFIG["mcmc"]


def example(key):
    if key.startswith("sim_"):
        _, shot, scenario, seed = key.split("_")
        case = make_case(shot, scenario, int(seed))
        return make_model(case, "combined"), case.obs.times_s, case.xyz
    shot_id = key.removeprefix("fuzhou_development_")
    shot = next(s for s in historical_shots() if s.meta["shot_id"] == shot_id)
    left, right = shot.meta["contact_uncertainty_frames"]
    def window(t, radius):
        return ContactWindow.from_frames(t, radius, shot.meta["fps"], "Stage 6 reviewed contact")
    obs = StrokeObservations(shot.t, shot.uv, window(0., left), window(shot.horizon, right),
                             source="TrackNet manual labels")
    model = obs.fit_model(shot.camera, shot.role == "fit", player=shot.meta["player_xy_m"],
                          receiver=shot.meta["receiver_xy_m"])
    return model, shot.t, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement-real", action="store_true",
                        help="Longer Monte Carlo check after the preregistered real-data tail ESS failure")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.supplement_real:
        key = SETTINGS["cases"][0]
        if json.loads((OUT / "diagnostics.json").read_text(encoding="utf-8"))[0]["diagnostics"]["converged"]:
            raise ValueError("Long run is only a supplement to the recorded convergence failure")
        model, times, _ = example(key)
        tic = perf_counter()
        fit = fit_map(model, max_nfev=1500)
        result = sample_posterior(model, fit, chains=4, warmup=500, draws=24000, seed=SETTINGS["seed"])
        # Preserve all original study outputs. Record the new interval at the
        # pre-specified temporal midpoint, without another change to the density.
        x = result.chains.reshape(-1, 6)
        unique, inv = np.unique(x, axis=0, return_inverse=True)
        mid = times[len(times)//2]
        pos = np.array([flight_states(v, [mid], DEFAULT_DRAG)[0,:3] for v in unique])[inv]
        write_json(OUT / "long-real.json", dict(case=key, seconds=perf_counter()-tic,
                   interval_status="converged" if result.diagnostics["converged"] else "diagnostic_only",
                   midpoint_s=float(mid), midpoint_xyz_q05_q50_q95_m=np.quantile(pos,[.05,.5,.95],axis=0).tolist(),
                   diagnostics=result.diagnostics))
        np.savez_compressed(OUT / "long-real-chains.npz", chains=result.chains, log_prob=result.log_prob)
        return
    diagnostics, bands, chains = [], [], {}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), constrained_layout=True)
    for i, key in enumerate(SETTINGS["cases"]):
        tic = perf_counter()
        model, times, truth = example(key)
        fit = fit_map(model, max_nfev=1500)
        attempts = []
        for draws in (SETTINGS["draws"], SETTINGS["retry_draws_on_failure"]):
            samples = sample_posterior(model, fit, chains=SETTINGS["chains"], seed=SETTINGS["seed"]+i,
                                       warmup=SETTINGS["warmup"], draws=draws)
            diag = samples.diagnostics
            attempts.append({k: diag[k] for k in ("draws_per_chain", "max_rhat", "min_bulk_ess",
                                                  "min_tail_ess", "converged")})
            if diag["converged"]:
                break
        chains[key] = samples.chains
        chains[key + "_log_prob"] = samples.log_prob
        # Use all saved states when computing pointwise bands. Integrate unique
        # draws once while retaining the multiplicity of repeated MH states.
        unique, index = np.unique(samples.chains.reshape(-1, 6), axis=0, return_inverse=True)
        paths = np.array([flight_states(state, times, DEFAULT_DRAG)[:, :3] for state in unique])[index]
        lower, median, upper = np.quantile(paths, [.05, .5, .95], axis=0)
        interval_status = "converged" if diag["converged"] else "diagnostic_only"
        row = dict(case=key, attempts=attempts, diagnostics=diag, interval_status=interval_status, map=fit.x.tolist(),
                   map_log_prob=model.log_prob(fit.x), training_frames=len(model.times),
                   mean_axis_width_m=np.mean(upper-lower,axis=0).tolist(), seconds=perf_counter()-tic)
        if truth is not None:
            row["truth_fraction_within_pointwise_90_by_axis"] = np.mean((truth>=lower)&(truth<=upper), axis=0).tolist()
        diagnostics.append(row)
        for j, t in enumerate(times):
            frame = dict(case=key, t_s=float(t), interval_status=interval_status)
            for k, axis in enumerate("xyz"):
                for label, array in (("p05", lower), ("p50", median), ("p95", upper), ("true", truth)):
                    frame[axis + "_" + label] = None if array is None else array[j, k]
            bands.append(frame)
        ax = axes[i]
        label = "90% posterior" if diag["converged"] else "5–95% draws (ESS failed)"
        ax.fill_between(times, lower[:, 2], upper[:, 2], color="#9dc6dd", label=label)
        ax.plot(times, median[:, 2], color="#1e5775", label="Median")
        if truth is not None:
            ax.plot(times, truth[:, 2], "--", color="#9a4e34", label="Simulated truth")
        ax.set(title=("Fuzhou development", "Simulation / nominal", "Simulation / mixed")[i],
               xlabel="Time from nominal contact (s)", ylabel="Height (m)")
        ax.legend(fontsize=8)
    np.savez_compressed(OUT / "chains.npz", **chains)
    write_json(OUT / "diagnostics.json", diagnostics)
    write_rows(OUT / "bands.csv", bands)
    fig.savefig(OUT / "height.png", dpi=150)
    plt.close(fig)
    print(json.dumps([r["attempts"] for r in diagnostics]))


if __name__ == "__main__":
    main()
