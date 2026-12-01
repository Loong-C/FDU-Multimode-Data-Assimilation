"""Single development rally, fixed normal-return facts and four archived 3-px changes."""

import argparse
from dataclasses import replace
from functools import partial
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from badminton.court import DOUBLES_HALF_WIDTH
from badminton.depth2_cases import ROOT, create_case
from badminton.depth2_rally import _foot_model, _support_between_neighbours, fit_depth2_rally
from badminton.depth3_rally import _ClockLikelihood, fit_depth3_rally
from badminton.depth4_stability import StabilityPrior
from badminton.depth_broadcast_passage import constrained_passages, slacks
from badminton.flight import DEFAULT_DRAG
from badminton.rally import fit_rally
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import fit_estimator
from scripts.depth5_physical_audit import SOURCE, MODELS, inspect_fit, rms


OUT = ROOT / "results/depth5/hard-passage"
KNOWN = (0, 1)
MARGIN = 0.003


class MixtureObjective:
    """Adapt the exact normalized image-error mixture density to the existing SLSQP interface."""

    def __init__(self, problem, receiver=None):
        self.problem = problem
        self.likelihood = _ClockLikelihood(problem, receiver)

    def __getattr__(self, key):
        return getattr(self.problem, key)

    def evaluate(self, x, derivative):
        native, _, pos, jp = self.problem.evaluate(x, derivative)
        ell = []
        gradients = []
        for branch in (False, True) if self.likelihood.groups else (False,):
            r = self.likelihood.evaluate(x, False, branch)
            ell.append(-0.5 * r @ r - self.likelihood.log_normalizer(x, branch))
            if derivative:
                jac = self.likelihood.evaluate(x, True, branch)
                gradients.append(r @ jac)
        marginal = logsumexp(ell)
        loss = np.log(len(ell)) - marginal
        # A scalar residual sqrt(2*loss) gives the exact mixture loss and
        # gradient. Zero padding preserves the shared numerical SLSQP scaling.
        output = np.zeros(len(native))
        output[0] = np.sqrt(2 * loss)
        jac = None
        if derivative:
            jac = np.zeros((len(native), self.problem.d))
            jac[0] = np.exp(ell - marginal) @ np.asarray(gradients) / output[0]
        return output, jac, pos, jp


def body_slacks(positions, raw_feet, camera):
    """Existence of a foot height in [0,.35] with the frozen 1.50 m shoulder reach."""
    feet = np.asarray(raw_feet)
    axis = np.column_stack(((camera.center[:2] - feet) / camera.center[2], np.ones(len(feet))))
    delta = positions - np.column_stack((feet, np.full(len(feet), 1.4)))
    jump = np.clip(np.sum(axis * delta, axis=1) / np.sum(axis**2, axis=1), 0, 0.35)
    offset = delta - jump[:, None] * axis
    distance = np.linalg.norm(offset, axis=1)
    # At a minimizing jump, the envelope derivative has no jump-gradient term.
    return 1.50 - distance, -offset / np.maximum(distance[:, None], 1e-12), jump


def hard_body_solver(obj, budget, raw_feet, sides, net):
    ref, scale = obj.x0, obj.scale
    grids = (
        {
            j: np.linspace(
                0,
                1,
                1 + int(np.ceil((obj.obs.contacts[j + 1].latest_s - obj.obs.contacts[j].earliest_s) * 240)),
            )
            for j in KNOWN
        }
        if net
        else {}
    )
    cache = {}

    def evaluate(y):
        if "y" in cache and np.array_equal(cache["y"], y):
            return cache["v"]
        x = ref + scale * y
        r, jac, pos, jp = obj.evaluate(x, True)
        tau, vel, k = obj.unpack(x)
        body, grad, _ = body_slacks(pos, raw_feet, obj.camera)
        values = [body]
        jacs = [np.einsum("ni,nid->nd", grad, jp)]
        for j, grid in grids.items():
            state = np.r_[pos[j], vel[j], tau[j + 1] - tau[j]]
            base = slacks(state, sides[j], grid, k[j], MARGIN)
            local = []
            for axis in range(7):
                step = 2e-5 * max(1.0, abs(state[axis]))
                changed = state.copy()
                changed[axis] += step
                local.append((slacks(changed, sides[j], grid, k[j], MARGIN) - base) / step)
            deriv = np.column_stack(local)
            grad = deriv[:, :3] @ jp[j]
            grad[:, 3 + 3 * j : 6 + 3 * j] += deriv[:, 3:6]
            grad += deriv[:, 6, None] * (obj.tau_jac[j + 1] - obj.tau_jac[j])
            values.append(base)
            jacs.append(grad)
        result = (
            0.5 * r @ r / len(r),
            (r @ jac) * scale / len(r),
            np.concatenate(values),
            np.vstack(jacs) * scale,
        )
        cache.update(y=y.copy(), v=result)
        return result

    opt = minimize(
        lambda y: evaluate(y)[:2],
        np.zeros_like(ref),
        jac=True,
        method="SLSQP",
        bounds=list(zip((obj.low - ref) / scale, (obj.high - ref) / scale)),
        constraints=[dict(type="ineq", fun=lambda y: evaluate(y)[2], jac=lambda y: evaluate(y)[3])],
        options={"ftol": 1e-8, "maxiter": budget},
    )
    y = opt.x.copy()
    opt.x = ref + scale * y
    rr = obj.evaluate(opt.x, False)[0]
    opt.cost = float(0.5 * rr @ rr)
    if np.min(evaluate(y)[2]) < -1e-4:
        opt.success = False
        opt.message = "Body or net feasible-set tolerance failed"
    return opt


def solve_on_density(problem, budget, *, method, sides, hard, receiver, raw_feet):
    obj = MixtureObjective(problem, receiver) if method == "feet_posture_white" else problem
    if raw_feet is not None:
        return hard_body_solver(obj, budget, raw_feet, sides, hard)
    if hard:
        return constrained_passages(KNOWN, sides, MARGIN)(obj, budget)
    # Exact same SLSQP solver, objective, scales and iteration tolerances.
    # The empty constraint Jacobian has no geometric columns, so call ordinary
    # bound-constrained SLSQP directly.
    x0 = obj.x0
    scale = obj.scale

    def evaluate(y):
        r, jac, _, _ = obj.evaluate(x0 + scale * y, True)
        return 0.5 * r @ r / len(r), (r @ jac) * scale / len(r)

    opt = minimize(
        evaluate,
        np.zeros_like(x0),
        jac=True,
        method="SLSQP",
        bounds=list(zip((obj.low - x0) / scale, (obj.high - x0) / scale)),
        options={"ftol": 1e-8, "maxiter": budget},
    )
    opt.x = x0 + scale * opt.x
    r = obj.evaluate(opt.x, False)[0]
    opt.cost = float(0.5 * r @ r)
    return opt


def fit_one(case, method, arm, same_input_fit=None):
    if arm == "published":
        return fit_estimator(method, case)
    if arm == "conditioned":
        return fit_depth3_rally(
            case.camera,
            case.observations,
            case.fit_mask,
            method="passage_conditional",
            confirmed_crossings=KNOWN,
        )
    if arm == "soft":
        if method == "baseline":
            return fit_rally(
                case.camera,
                case.observations,
                case.fit_mask,
                use_terminal=False,
                fixed_k=DEFAULT_DRAG,
                confirmed_crossings=KNOWN,
            )
        return fit_depth2_rally(
            case.camera, case.observations, case.fit_mask, method=method, confirmed_crossings=KNOWN
        )
    obs = case.observations
    feet = None
    if method == "feet_posture_white":
        obs, feet = _foot_model(
            case.camera, replace(obs, covariance_px2=obs.covariance_px2 + 1.5**2 * np.eye(2))
        )
    sides = {j: float(np.sign(obs.feet_xy_m[j, 0] - obs.feet_xy_m[j + 1, 0])) for j in KNOWN}
    receiver = (
        StabilityPrior("reach_xyz", case.observations.feet_xy_m) if arm.startswith("reach_") else None
    )
    solver = partial(
        solve_on_density,
        method=method,
        sides=sides,
        hard=arm.endswith("hard_map"),
        receiver=receiver,
        raw_feet=case.observations.feet_xy_m if arm.startswith("body_") else None,
    )
    # Starting from the published result for each input is a complete cold
    # pipeline. No fit from the unperturbed input initializes a changed input.
    fit = fit_rally(
        case.camera,
        obs,
        case.fit_mask,
        robust=method == "baseline",
        fixed_k=DEFAULT_DRAG,
        use_terminal=False,
        contact_evidence=feet,
        warm_start=same_input_fit,
        constrained_solver=solver,
        max_nfev=180,
    )
    if method == "feet_posture_white":
        fit = _support_between_neighbours(case.camera, obs, case.fit_mask, fit)
    return fit


def assess(case, fit, arm, *, score_truth=True):
    if not fit.success:
        return dict(
            status="optimizer_or_support_failed",
            available=int(np.isfinite(fit.predict(case.score_time)[0]).all(axis=1).sum()),
            planned=len(case.score_time),
            message=fit.optimizer_message,
        )
    evidence = inspect_fit(case, fit, score_truth=score_truth)
    tests = []
    for i in KNOWN:
        stroke = evidence["strokes"][i]
        crossing = stroke["net_plane_crossing"]
        side = np.sign(case.observations.feet_xy_m[i, 0] - case.observations.feet_xy_m[i + 1, 0])
        tests.append(
            bool(
                side * stroke["initial_m"][0] > 0
                and -side * stroke["x_at_end_m"] > 0
                and crossing
                and abs(crossing["point_m"][1]) < DOUBLES_HALF_WIDTH
                and crossing["clearance_m"] >= 0
            )
        )
    margin_ok = all(
        s["net_plane_crossing"]
        and s["net_plane_crossing"]["clearance_m"] is not None
        and s["net_plane_crossing"]["clearance_m"] >= MARGIN - 1e-4
        for s in evidence["strokes"][:2]
    )
    geometry_ok = (
        min(s["minimum_height_m"] for s in evidence["strokes"]) >= 0
        and max(s["seam_to_next_m"] for s in evidence["strokes"][:2]) < 1e-5
    )
    accepted = not arm.endswith("hard_map") or (all(tests) and margin_ok and geometry_ok)
    body, _, jump = body_slacks(fit.launches[:, :3], case.observations.feet_xy_m, case.camera)
    if arm.startswith("body_"):
        accepted = accepted and min(body) >= -1e-4 and geometry_ok
    return dict(
        status="ok" if accepted else "independent_geometry_failed",
        available=len(case.score_time) if accepted else 0,
        planned=len(case.score_time),
        normal_returns_valid=tests,
        normal_return_net_clearances_m=[
            (s["net_plane_crossing"] or {}).get("clearance_m") for s in evidence["strokes"][:2]
        ],
        contact_longitudinal_m=fit.launches[:, 0].tolist(),
        body_slack_m=body.tolist(),
        closest_foot_elevations_m=jump.tolist(),
        contact_heights_m=fit.launches[:, 2].tolist(),
        raw_foot_horizontal_distance_m=[s["foot_horizontal_distance_m"] for s in evidence["strokes"]],
        final_unconfirmed_net_crossing=evidence["strokes"][-1]["net_plane_crossing"],
        cost=fit.cost,
        reported_nfev=fit.nfev,
        minimum_height_m=min(s["minimum_height_m"] for s in evidence["strokes"]),
        max_seam_m=max(s["seam_to_next_m"] for s in evidence["strokes"][:2]),
        train_rmse_px=evidence["training_radial_residual_rmse_px"],
        truth_rmse_m=evidence["truth_rmse_m"],
    )


def main(reach_cross=False, body_cross=False):
    case = create_case(87001, "manual_clean")
    seeds = json.loads((SOURCE / "directions.json").read_text(encoding="utf8"))
    cases = {"nominal": case}
    for r in seeds:
        if r["seed"] == 87001 and r["method"] in MODELS:
            for sign in [-1, 1]:
                for amplitude in (1, 2, 3) if body_cross else (3,):
                    change = sign * amplitude * np.asarray(r["direction"])
                    label = f"{r['method']}/{sign:+d}" + (f"/{amplitude}" if body_cross else "")
                    cases[label] = replace(
                        case, observations=replace(case.observations, uv=case.observations.uv + change)
                    )
    assert len(cases) == (13 if body_cross else 5)
    rows = []
    original = {}
    for label, input_case in cases.items():
        for method in ["feet_posture_white"] if reach_cross or body_cross else MODELS:
            start = None
            arms = ["published", "soft", "free_map", "hard_map"]
            if method == "feet_posture_white":
                arms.insert(2, "conditioned")
            if reach_cross:
                arms = ["published", "reach_free_map", "reach_hard_map"]
            if body_cross:
                arms = ["published", "free_map", "hard_map", "body_free_map", "body_hard_map"]
            for arm in arms:
                fit = fit_one(input_case, method, arm, start)
                if arm == "published":
                    start = fit
                d = assess(input_case, fit, arm)
                row = dict(input=label, method=method, arm=arm, **d)
                xyz = fit.predict(case.score_time)[0]
                if label == "nominal":
                    original[(method, arm)] = xyz
                if row["status"] == "ok":
                    delta = xyz - original[(method, arm)]
                    ray = case.true_states[:, :3] - case.true_camera.center
                    ray /= np.linalg.norm(ray, axis=1)[:, None]
                    row.update(
                        shift_rms_m=rms(delta),
                        radial_rms_m=rms(np.sum(delta * ray, axis=1)),
                        max_point_shift_m=float(np.linalg.norm(delta, axis=1).max()),
                    )
                rows.append(row)
            print(label, method, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    report_name = "body-hard.json" if body_cross else "reach-cross.json" if reach_cross else "results.json"
    body_truth, _, jump = body_slacks(case.true_launches[:, :3], case.observations.feet_xy_m, case.camera)
    write_json(
        OUT / report_name,
        dict(
            seed=87001,
            margin_m=MARGIN,
            budget=180,
            rows=rows,
            posthoc_truth_body_slack_m=body_truth.tolist(),
            posthoc_truth_closest_jump_m=jump.tolist(),
        ),
    )


def report():
    from matplotlib.figure import Figure

    rows = json.loads((OUT / "results.json").read_text(encoding="utf8"))["rows"]
    archived = json.loads((SOURCE / "runs.json").read_text(encoding="utf8"))
    cond = json.loads(
        (ROOT / "results/depth4/landing/development/amplified-pixels.json").read_text(encoding="utf8")
    )
    diffs = []
    for r in rows:
        if r["input"] == "nominal" or r["arm"] not in ("conditioned", "published"):
            continue
        source, sign = r["input"].split("/")
        if r["arm"] == "published":
            other = next(
                x
                for x in archived
                if x["seed"] == 87001
                and x["amplitude_px"] == 3
                and x["direction_source"] == source
                and x["method"] == r["method"]
                and x["sign"] == int(sign)
            )
            previous = other["path_change_rms_m"]
        else:
            other = next(
                x
                for x in cond
                if x["arm"] == "crop_confirmed_normal_returns"
                and x["source"] == source
                and x["seed"] == 87001
                and x["method"] == "passage_conditional"
                and x["sign"] == int(sign)
            )
            previous = np.sqrt(other["original"]["sse"] / other["original"]["available"])
        diffs.append(abs(previous - r["shift_rms_m"]))
    assert len(diffs) == 12 and max(diffs) < 1e-6
    ar = [r for r in rows if r["arm"] == "hard_map"]
    write_json(
        OUT / "verification.json",
        dict(
            archive_comparisons=len(diffs),
            archive_max_rms_difference_m=max(diffs),
            fits=len(rows),
            hard_ok=sum(r["status"] == "ok" for r in ar),
            hard_planned=len(ar),
            hard_common_frames_available=sum(r["available"] for r in ar),
            hard_common_frames_planned=sum(r["planned"] for r in ar),
            hard_min_clearance_m=min(
                min(r["normal_return_net_clearances_m"]) for r in ar if r["status"] == "ok"
            ),
            hard_max_seam_m=max(r["max_seam_m"] for r in ar if r["status"] == "ok"),
        ),
    )
    fig = Figure(figsize=(9, 3.9), layout="constrained")
    left, right = fig.subplots(1, 2)
    labels = [f"{m}/{sg:+d}" for m in MODELS for sg in (-1, 1)]
    x = np.arange(4)
    for arm, name, color in [
        ("free_map", "Same-density MAP", "#944a2a"),
        ("hard_map", "Hard passage MAP", "#25697e"),
    ]:
        rr = [
            next(
                r
                for r in rows
                if r["arm"] == arm and r["method"] == "feet_posture_white" and r["input"] == l
            )
            for l in labels
        ]
        left.plot(x, [r["shift_rms_m"] for r in rr], "o-", label=name, color=color)
        right.plot(x, [r["normal_return_net_clearances_m"][1] for r in rr], "o-", label=name, color=color)
    left.set(ylabel="Rally RMS change (m)", title="Trajectory response to a 3 px change")
    right.set(ylabel="Second-return clearance (m)", title="Signed height above the net")
    right.axhline(0, color="#333", lw=0.8, ls="--")
    for ax in (left, right):
        ax.set(
            xticks=x,
            xticklabels=["Old −", "Old +", "New −", "New +"],
            xlabel="Source and sign of pixel direction",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    left.legend()
    fig.savefig(OUT / "return-facts.png", dpi=160)

    body_file = OUT / "body-hard.json"
    if body_file.exists():
        body = json.loads(body_file.read_text(encoding="utf8"))
        rr = body["rows"]
        factors = ["free_map", "hard_map", "body_free_map", "body_hard_map"]
        panel = []
        for arm in factors:
            for amp in (1, 2, 3):
                group = [r for r in rr if r["arm"] == arm and r["input"].endswith(f"/{amp}")]
                assert len(group) == 4
                valid = [r for r in group if r["status"] == "ok"]
                clearances = [c for r in valid for c in r["normal_return_net_clearances_m"]]
                panel.append(
                    dict(
                        arm=arm,
                        amplitude_px=amp,
                        available=sum(r["available"] for r in group),
                        planned=sum(r["planned"] for r in group),
                        accepted=len(valid),
                        largest_shift_rms_m=max(r["shift_rms_m"] for r in valid) if valid else None,
                        largest_truth_rmse_m=max(r["truth_rmse_m"] for r in valid) if valid else None,
                        largest_point_shift_m=max(r["max_point_shift_m"] for r in valid) if valid else None,
                        min_net_m=min(clearances) if clearances and None not in clearances else None,
                        min_body_slack_m=min(min(r["body_slack_m"]) for r in valid) if valid else None,
                    )
                )
        write_json(
            OUT / "body-factor-summary.json",
            dict(posthoc_truth_body_slack_m=body["posthoc_truth_body_slack_m"], panel=panel),
        )
        fig = Figure(figsize=(7.4, 3.8), layout="constrained")
        ax = fig.subplots()
        for name, arm, col in zip(
            ["No extra domain", "Net only", "Body only", "Both"],
            factors,
            ["#586576", "#c87543", "#8173a0", "#00796f"],
        ):
            vals = [r["largest_shift_rms_m"] for r in panel if r["arm"] == arm]
            ax.plot([1, 2, 3], vals, "o-", color=col, label=name)
        ax.set(
            xticks=[1, 2, 3],
            xlabel="Maximum change of each training center (px)",
            ylabel="Largest whole-rally RMS change (m)",
            title="Four fixed input directions, same posterior density",
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8)
        fig.savefig(OUT / "body-and-net.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--body-cross", action="store_true", help="true hard body and hard net factorial, 1/2/3 px"
    )
    parser.add_argument(
        "--reach-cross",
        action="store_true",
        help="repeat selected-model MAP factors with frozen body reach",
    )
    parser.add_argument("--report", action="store_true", help="verify stored results and rebuild the graph")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if not args.report:
            main(args.reach_cross, args.body_cross)
        report()
