"""Check the bounded-error confidence construction under an explicit worst bias."""
import numpy as np
from scipy.stats import beta, chi2

from badminton.depth2_cases import ROOT, create_case
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest


def main():
    config = ROOT/"configs/depth8/set-calibration.json"
    cfg = read(config)
    case = create_case(cfg["geometry_seed"], cfg["scenario"])
    n = len(case.score_time)
    rng = np.random.default_rng(cfg["random_seed"])
    sigma = np.sqrt(case.observations.covariance_px2[:, 0, 0])
    noise = rng.normal(size=(cfg["replicates"], n, 2))*sigma[None, :, None]
    length = np.linalg.norm(noise, axis=2)
    bias = cfg["actual_bounded_error_px"]*noise/np.maximum(length[:, :, None], 1e-300)
    observed = case.true_camera.project(case.true_states[:, :3])[None, :, :]+noise+bias
    scheduled_mask = (np.arange(1, n+1)%5 != 0)&(
        np.min(abs(case.score_time[:, None]-case.true_contact_times[None, 1:]), axis=1) > .026)
    observed_mask = scheduled_mask[None, :] & np.all((observed >= 0)&(observed < case.camera.image_size), axis=2)
    threshold = float(chi2.ppf(cfg["confidence_level"], 2*n))
    baseline_noise_statistic = np.sum(np.sum(noise**2, axis=2)/sigma[None, :]**2, axis=1)
    rows = []
    for budget in cfg["assumed_budgets_px"]:
        excess = np.maximum(np.linalg.norm(noise+bias, axis=2)-budget, 0.)/sigma[None, :]
        complete = np.sum(excess**2, axis=1)
        selected = np.sum(excess**2*observed_mask, axis=1)
        if budget == cfg["actual_bounded_error_px"]:
            np.testing.assert_allclose(complete, baseline_noise_statistic, atol=1e-10, rtol=1e-12)
            assert np.all(selected <= baseline_noise_statistic+1e-10)
        for name, statistic in (("complete_acquisition", complete), ("visibility_selected_fit", selected)):
            hits = int(np.sum(statistic <= threshold))
            total = cfg["replicates"]
            interval = [float(beta.ppf(.025, hits, total-hits+1)) if hits else 0.,
                        float(beta.ppf(.975, hits+1, total-hits)) if hits < total else 1.]
            rows.append(dict(assumed_budget_px=budget, selection=name, covered=hits, total=total,
                coverage=hits/total, binomial_95_interval=interval,
                mean_statistic_ratio=float(np.mean(statistic)/threshold)))
    write_json(ROOT/"results/depth8/bounded-set/calibration.json", dict(config=cfg, rows=rows,
        scheduled_frames=n, threshold=threshold,
        selected_frames_min=int(observed_mask.sum(axis=1).min()),
        selected_frames_max=int(observed_mask.sum(axis=1).max()),
        source_hashes={s:source_digest(ROOT/s) for s in [str(config.relative_to(ROOT)).replace("\\", "/"),
            "scripts/depth8_set_calibration.py", "badminton/depth2_cases.py"]}))


if __name__ == "__main__":
    main()
