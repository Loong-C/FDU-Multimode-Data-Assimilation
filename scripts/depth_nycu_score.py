"""Calibrate flight-wise depth intervals, then score sealed left-only fits on held-out flights."""
import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np

from scripts.depth_nycu_fit import (OUT, RAW, digest, flight_states, protocols, radial_prediction,
                                    read_json, reference, stream, view_mask, write_json)
from badminton.stereo import _at_time, _reference_error


METRICS = ("right_px", "xyz_m", "ray_m", "transverse_m", "height_m", "speed_mps", "left_px")


def load_fits(out, study, base):
    seal = read_json(out / "left-fits.json")
    if (seal["study_sha"] != digest(study) or seal["base_sha"] != digest(base)
            or seal["training_sha"] != digest(read_json(out / "training.json"))
            or seal["fits_sha"] != digest(seal["fits"])):
        raise ValueError("Protocol, training or left fit seal has changed")
    return seal


def calibrate_intervals(raw, out, study, base, seal):
    quantiles, scores = {}, {}
    for key in study["interval_calibration"]:
        times, xyz, *_ = reference(raw / key, base)
        cam, *_ = stream(raw / key, "L")
        for window in study["fit_windows"]:
            ref = view_mask(times, window, study) & np.isfinite(xyz).all(axis=1)
            for model in study["models"]:
                name = window + "/" + model
                fit = seal["fits"][key][window]["fits"][model]
                score = None
                if fit["status"] == "ok" and ref.any():
                    pred, sd = radial_prediction(fit, times[ref], cam.center)
                    truth = np.linalg.norm(xyz[ref] - cam.center, axis=1)
                    score = float(np.max(np.abs(pred - truth) / sd))
                scores.setdefault(name, {})[key] = score
    for name, observed in scores.items():
        ordered = sorted((np.inf if value is None else value) for value in observed.values())
        rank = int(np.ceil((len(ordered) + 1) * study["coverage_target"]))
        q = ordered[rank - 1] if rank <= len(ordered) else np.inf
        quantiles[name] = float(q) if np.isfinite(q) else None
    cal = dict(study_sha=digest(study), fits_sha=seal["fits_sha"], quantiles=quantiles,
               scores=scores, target=study["coverage_target"])
    write_json(out / "intervals.json", dict(cal, calibration_sha=digest(cal)))


def reference_details(cam, clock, left_seen, left_uv, xyz, right, right_uv, base, study):
    seen = np.isfinite(xyz).all(axis=1)
    left_times = clock[left_seen]
    rect = cam.rectify(left_uv[left_seen])
    rms = []
    for i in np.flatnonzero(seen):
        u, derivative, weight = _at_time(clock[i], left_times, rect, 1.5 / base["fps"])
        e = _reference_error(cam.ideal, right, u, right_uv[i], derivative, weight,
                             base["sigma_rectified_px"], base["sigma_rectified_px"],
                             study["reference_clock_sd_s"])
        if "reference_rms_m" in e:
            rms.append(e["reference_rms_m"])
    # Nine-frame symmetric local quadratic differentiator; leave four frames unscored at both ends.
    velocity = np.full_like(xyz, np.nan)
    for i in range(4, len(xyz) - 4):
        section = slice(i - 4, i + 5)
        if seen[section].all():
            dt = clock[section] - clock[i]
            velocity[i] = np.linalg.lstsq(np.column_stack([dt**0, dt, dt**2]), xyz[section], rcond=None)[0][1]
    return np.linalg.norm(velocity, axis=1), dict(n=len(rms), sum_variance=float(np.square(rms).sum()))


def errors(fit, cam, clock, left_seen, left_uv, xyz, speed, right, right_seen, right_uv):
    out = {metric: np.full(len(clock), np.nan) for metric in METRICS}
    in_image = np.zeros(len(clock), bool)
    if fit["status"] != "ok":
        return out, in_image
    state = flight_states(fit["theta"], clock, fit["k_m_inv"])
    pos = state[:, :3]
    d = pos - xyz
    ray = xyz - cam.center
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    depth = (d * ray).sum(axis=1)
    out.update(xyz_m=np.linalg.norm(d, axis=1), ray_m=depth,
               transverse_m=np.linalg.norm(d - depth[:, None] * ray, axis=1),
               height_m=d[:, 2], speed_mps=np.linalg.norm(state[:, 3:], axis=1) - speed)
    for view, camera, seen, uv in (("right_px", right, right_seen, right_uv),
                                    ("left_px", cam, left_seen, left_uv)):
        take = seen & (pos @ camera.R[2] + camera.t[2] > 0)
        if take.any():
            predicted = camera.project(pos[take])
            out[view][take] = np.linalg.norm(predicted - uv[take], axis=1)
            if view == "right_px":
                in_image[take] = np.all((predicted >= 0) & (predicted < camera.image_size), axis=1)
    return out, in_image


def interval_score(fit, cam, t, xyz, q, normal_q):
    n = len(xyz)
    result = dict(target=n)
    if not n or fit["status"] != "ok":
        return dict(result, n=0, unbounded=False)
    pred, sd = radial_prediction(fit, t, cam.center)
    e = np.abs(pred - np.linalg.norm(xyz - cam.center, axis=1))
    result.update(n=n, unbounded=q is None)
    for name, multiplier in (("local", normal_q), ("calibrated", np.inf if q is None else q)):
        halfwidth = sd * multiplier
        hits = e <= halfwidth
        result[name] = dict(hit=int(hits.sum()), whole_flight=bool(hits.all()),
                            total_width_m=float(2 * halfwidth.sum()) if np.isfinite(multiplier) else None)
    return result


def score_trial(raw, key, fit_windows, study, base, quantiles):
    path = raw / key
    times, xyz, right, right_seen, right_uv, exclusions = reference(path, base)
    cam, _, left_times, left_seen, left_uv = stream(path, "L")
    np.testing.assert_array_equal(times, left_times)
    speed, ref_noise = reference_details(cam, times, left_seen, left_uv, xyz, right, right_uv, base, study)
    valid_ref = np.isfinite(xyz).all(axis=1)
    targets = {k: valid_ref for k in METRICS}
    targets.update(right_px=right_seen, left_px=left_seen, speed_mps=np.isfinite(speed))
    pred = {}
    interval = {}
    normal_q = NormalDist().inv_cdf((1 + study["coverage_target"]) / 2)
    for window, flight in fit_windows.items():
        fit_span = view_mask(times, window, study)
        interval[window] = {}
        for model, fit in flight["fits"].items():
            pred[window, model] = errors(fit, cam, times, left_seen, left_uv, xyz, speed,
                                         right, right_seen, right_uv)
            if model in study["models"]:
                use = valid_ref & fit_span
                interval[window][model] = interval_score(fit, cam, times[use], xyz[use],
                        quantiles[window + "/" + model], normal_q)
    rows = {}
    # Both time windows and every competing model use one common prefix scoring mask.
    for scope, which in (("full", ["full"]), ("prefix", ["full", "prefix"])):
        mask = view_mask(times, scope, study)
        relevant = [pair for pair in pred if pair[0] in which]
        common = {k: mask & targets[k] & np.logical_and.reduce(
                    [np.isfinite(pred[pair][0][k]) for pair in relevant]) for k in METRICS}
        for window, model in relevant:
            e, in_image = pred[window, model]
            fit = fit_windows[window]["fits"][model]
            row = dict(status=fit["status"], metrics={})
            for metric, error in e.items():
                target = mask & targets[metric]
                available = target & np.isfinite(error)
                matched = common[metric]
                row["metrics"][metric] = dict(target=int(target.sum()), available=int(available.sum()),
                        available_sse=float(np.square(error[available]).sum()),
                        common=int(matched.sum()), common_sse=float(np.square(error[matched]).sum()))
            row["right_out_of_image"] = int((mask & np.isfinite(e["right_px"]) & ~in_image).sum())
            rows[scope + "/" + window + "/" + model] = row
    return dict(frames=len(times), right_missing=int((~right_seen).sum()),
                reference_missing=int((~valid_ref).sum()), reference_exclusions=exclusions,
                reference_noise=ref_noise, scores=rows, intervals=interval)


def summarize(trials, study):
    pooled, coverage = {}, {}
    flights = list(trials.values())
    for name in flights[0]["scores"]:
        rows = [f["scores"][name] for f in flights]
        pool = dict(failed_fits=sum(r["status"] != "ok" for r in rows),
                    right_out_of_image=sum(r["right_out_of_image"] for r in rows), metrics={})
        for metric in METRICS:
            vals = [r["metrics"][metric] for r in rows]
            group = dict(target=sum(v["target"] for v in vals))
            for mask in ("available", "common"):
                n = sum(v[mask] for v in vals)
                group[mask] = n
                group[mask + "_rmse"] = (float(np.sqrt(sum(v[mask + "_sse"] for v in vals) / n))
                                         if n else None)
            pool["metrics"][metric] = group
        pooled[name] = pool
    for window in study["fit_windows"]:
        for model in study["models"]:
            vals = [f["intervals"][window][model] for f in flights]
            scores = dict(target_frames=sum(v["target"] for v in vals), forecast_frames=sum(v["n"] for v in vals),
                          target_flights=len(vals), unbounded_flights=sum(v["unbounded"] for v in vals))
            for band in ("local", "calibrated"):
                present = [v[band] for v in vals if v["n"]]
                width = [v["total_width_m"] for v in present]
                scores[band] = dict(covered_frames=sum(v["hit"] for v in present),
                        covered_flights=sum(v["whole_flight"] for v in present),
                        mean_width_m=(sum(width) / scores["forecast_frames"] if width and None not in width else None))
            coverage[window + "/" + model] = scores
    return pooled, coverage


def paired_differences(trials):
    """Descriptive paired uncertainty, resampling entire test flights with replacement."""
    flights = list(trials.values())
    rng = np.random.default_rng(81042)
    draw = rng.integers(len(flights), size=(10000, len(flights)))
    records = {}
    for scope in ("full", "prefix"):
        for model in ("calibrated_shrinkage", "lab_state_shrinkage"):
            record = {}
            for metric in ("xyz_m", "right_px"):
                def by_flight(label):
                    return [f["scores"][f"{scope}/{scope}/{label}"]["metrics"][metric] for f in flights]
                old, new = by_flight("calibrated_fixed"), by_flight(model)
                count = np.array([r["common"] for r in old])
                a, b = (np.array([r["common_sse"] for r in rows]) for rows in (old, new))
                total = count[draw].sum(axis=1)
                valid = total > 0
                diffs = (np.sqrt(b[draw].sum(axis=1)[valid] / total[valid]) -
                         np.sqrt(a[draw].sum(axis=1)[valid] / total[valid]))
                record[metric] = dict(improved_flights=int(((b < a) & (count > 0)).sum()),
                    comparable_flights=int((count > 0).sum()), usable_draws=int(valid.sum()),
                    percentile95=np.quantile(diffs, [.025, .975]).tolist() if valid.any() else None)
            records[scope + "/" + model] = record
    return records


def plot(out, pooled, coverage, study):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = study["models"]
    labels = ["Fixed drag", "Calibrated drag", "Shrunk drag", "Lab state + shrunk drag"]
    colors = ["#697887", "#4472A4", "#D38730", "#127568"]
    x = np.arange(len(models))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    for ax, scope, title in zip(axes[:2], ("full", "prefix"), ("Whole clip", "First 0.12 s")):
        for offset, window in ((0, "full"),) if scope == "full" else ((-.17, "prefix"), (.17, "full")):
            y = [100 * pooled[f"{scope}/{window}/{m}"]["metrics"]["xyz_m"]["common_rmse"] for m in models]
            ax.bar(x + offset, y, .58 if scope == "full" else .32, color=colors,
                   hatch="//" if window == "full" and scope == "prefix" else "", alpha=.9,
                   label="All left frames" if window == "full" else "Only prefix")
        ax.set(title=title, ylabel="Stereo reference RMSE (cm)")
        if scope == "prefix":
            ax.legend(fontsize=8)
    ax = axes[2]
    for off, band in ((-.17, "local"), (.17, "calibrated")):
        y = [coverage["full/" + m][band]["covered_flights"] for m in models]
        ax.bar(x + off, y, .32, color=colors, hatch="//" if band == "calibrated" else "",
               label="Flight-calibrated" if band == "calibrated" else "Local 90%")
    ax.set(title="Full-clip range intervals", ylabel="Entire flights covered (of 12)", ylim=(0, 13))
    ax.legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(x, labels, rotation=25, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)


def plot_examples(raw, out, fits, examples, study):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(examples), 3, figsize=(12.2, 6.3), layout="constrained")
    labels = (("full", "calibrated_fixed", "Full / calibrated drag", "#4472a4", "-"),
              ("prefix", "calibrated_fixed", "Prefix / calibrated drag", "#cc7b25", "--"),
              ("prefix", "lab_state_shrinkage", "Prefix / lab state", "#168273", "-."))
    for row, (trial, reference_row) in enumerate(examples.items()):
        cam, _, times, seen, left = stream(raw / trial, "L")
        right, _, _, right_seen, uv = stream(raw / trial, "R")
        take = view_mask(times, "prefix", study)
        ref = np.array(reference_row["position_m"], dtype=float)
        axes[row, 0].scatter(*left[seen & take].T, s=17, color="#353535", label="Measured")
        axes[row, 1].scatter(*uv[right_seen & take].T, s=17, color="#353535")
        axes[row, 2].scatter(times[take], np.linalg.norm(ref[take] - cam.center, axis=1), s=17, color="#353535")
        for window, model, label, color, style in labels:
            fit = fits[trial][window]["fits"][model]
            if fit["status"] != "ok":
                continue
            xyz = flight_states(fit["theta"], times[take], fit["k_m_inv"])[:, :3]
            for ax, data in zip(axes[row, :2], (cam.project(xyz), right.project(xyz))):
                ax.plot(*data.T, color=color, ls=style, label=label, lw=1.8)
            axes[row, 2].plot(times[take], np.linalg.norm(xyz - cam.center, axis=1), color=color, ls=style)
        for j, ax in enumerate(axes[row, :2]):
            ax.set_aspect("equal", adjustable="datalim")
            ax.invert_yaxis()
            ax.set(xlabel="u (native px)", ylabel="v (native px)")
            ax.set_title(f"{trial}   " + ("Fit view (L)" if j == 0 else "Held-out view (R)"))
        axes[row, 2].set(title=f"{trial}   Distance from L camera", xlabel="Clip time (s)", ylabel="Range (m)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(out / "independent-views.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW / "vicon_dataset")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--phase", choices=("calibrate", "score", "all"), default="all")
    args = parser.parse_args()
    study, base = protocols()
    seal = load_fits(args.out, study, base)
    if args.phase in ("calibrate", "all"):
        calibrate_intervals(args.raw, args.out, study, base, seal)
    if args.phase in ("score", "all"):
        cal = read_json(args.out / "intervals.json")
        key = cal.pop("calibration_sha")
        if (digest(cal) != key or cal["fits_sha"] != seal["fits_sha"] or cal["study_sha"] != digest(study)):
            raise ValueError("Interval calibration or its input changed")
        trials = {t: score_trial(args.raw, t, seal["fits"][t], study, base, cal["quantiles"])
                  for t in study["test"]}
        pooled, coverage = summarize(trials, study)
        noise = [f["reference_noise"] for f in trials.values()]
        ref_budget = np.sqrt(sum(r["sum_variance"] for r in noise) / sum(r["n"] for r in noise))
        write_json(args.out / "scores.json", dict(test_ids=study["test"], fits_sha=seal["fits_sha"],
            calibration_sha=key, reference_assumed_rms_m=float(ref_budget), pooled=pooled,
            coverage=coverage, paired_difference_vs_calibrated_fixed=paired_differences(trials), trials=trials))
        # Retrospective comparison examples. Only the scoring process exports the stereo reference.
        examples = {}
        for trial in ("022", "031"):
            t, xyz, *_ = reference(args.raw / trial, base)
            widths = {}
            for window, methods in trials[trial]["intervals"].items():
                for model, v in methods.items():
                    total = v.get("calibrated", {}).get("total_width_m")
                    widths[window + "/" + model] = total / v["n"] if total is not None and v["n"] else None
            examples[trial] = dict(times=t.tolist(), position_m=[
                p.tolist() if np.isfinite(p).all() else None for p in xyz], mean_band_width_m=widths)
        write_json(args.out / "replay-references.json", examples)
        plot(args.out, pooled, coverage, study)
        plot_examples(args.raw, args.out, seal["fits"], examples, study)


if __name__ == "__main__":
    main()
