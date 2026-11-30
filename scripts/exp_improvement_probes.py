"""Exploratory probes on a topic branch to rank candidate reconstruction improvements.

Does not modify frozen Stage 1-6 results. Evaluates orthogonal hypotheses on:
1. Fuzhou single-shot ablations (boundary/robust likelihood, continuous contact time,
   explicit physical structure constraints, radial camera distortion k1).
2. Fuzhou adjacent-shot continuity coupling (Stage 7 preview on 3 consecutive pairs).
3. Fuzhou shared-rally drag estimation across rally 3_18_17 (5 strokes).
4. NYCU real stereo error attribution (3D physics floor vs monocular depth drift causes).
5. BFMD Malaysia rally audio transient feasibility check for Stage 7.
"""

from collections import defaultdict
import csv
import json
from math import log
from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
from scipy.optimize import brentq, least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from badminton.camera import fit_camera
from badminton.court import DOUBLES_HALF_WIDTH, net_height
from badminton.flight import DEFAULT_DRAG, GRAVITY
from badminton.inverse import LOWER, UPPER, PRIOR_MEAN, PRIOR_STD, _seeds
from badminton.posterior import PosteriorModel, fit_map, flight_states
from badminton.real_study import FOOT_SD, PIXEL_SD, Shot, StrokeModel, inputs, metrics, net_check, rms
from badminton.reconstruct import write_json
from badminton.stereo import Settings, _fit_a, _score
from nycu_stereo6 import RAW as NYCU_RAW, TRIALS as NYCU_TRIALS, stream as nycu_stream


OUT_DIR = ROOT / "results" / "experiments" / "improvement_probes"
STAGE6_DIR = ROOT / "results" / "stage6"


def _soft_l1_scale(resid, threshold=2.0):
    """Signed square root of soft-L1 weight at `threshold` standard deviations."""
    return resid * np.sqrt(2.0 / (1.0 + np.hypot(1.0, resid / threshold)))


class ProbeStrokeModel(StrokeModel):
    """StrokeModel extended with optional robust pixels, contact time shift and physical barriers."""

    def __init__(
        self,
        camera,
        times,
        pixels,
        *,
        horizon,
        player,
        receiver,
        fixed_k=DEFAULT_DRAG,
        sigma_px=PIXEL_SD,
        robust_sigma=None,
        fit_dt=False,
        dt_prior_sd=0.025,
        dt_bounds=(-0.04, 0.038),
        physics_constraints=False,
        height_prior_mean=1.8,
        height_prior_sd=1.0,
    ):
        super().__init__(
            camera,
            times,
            pixels,
            horizon=horizon,
            player=player,
            receiver=receiver,
            fixed_k=fixed_k,
            sigma_px=sigma_px,
        )
        self.robust_sigma = robust_sigma
        self.fit_dt = fit_dt
        self.dt_prior_sd = dt_prior_sd
        self.physics_constraints = physics_constraints
        self.height_prior_mean = height_prior_mean
        self.height_prior_sd = height_prior_sd
        self.hitter_sign = None if player is None else (1.0 if player[0] > 0 else -1.0)
        self.receiver_sign = None if receiver is None else (1.0 if receiver[0] > 0 else -1.0)
        if fit_dt:
            # Append continuous launch-time shift dt (seconds). Effective elapsed time is t - dt.
            max_dt = min(dt_bounds[1], float(self.times[0]) - 1e-4)
            min_dt = min(dt_bounds[0], max_dt - 1e-4)
            self.mean = np.r_[self.mean, 0.0]
            self.std = np.r_[self.std, dt_prior_sd]
            self.lower = np.r_[self.lower, min_dt]
            self.upper = np.r_[self.upper, max_dt]

    def unpack_full(self, x):
        x = np.asarray(x, dtype=float)
        dt = float(x[-1]) if self.fit_dt else 0.0
        base = x[:-1] if self.fit_dt else x
        theta = base[:6]
        k = self.fixed_k if self.fixed_k is not None else float(np.exp(base[6]))
        return theta, k, dt

    def unpack(self, x):
        theta, k, _ = self.unpack_full(x)
        return theta, k

    def _flight_world(self, x, query_times):
        theta, k, dt = self.unpack_full(x)
        elapsed = np.maximum(np.asarray(query_times, dtype=float) - dt, 0.0)
        return flight_states(theta, elapsed, k)[:, :3]

    def end_position(self, x):
        if not self.fit_dt:
            return super().end_position(x)
        return self._flight_world(x, [self.airborne_until])[0]

    def final_height(self, x):
        return float(self.end_position(x)[2])

    def _evaluate(self, x, strict):
        theta, k, dt = self.unpack_full(x)
        if self.fit_dt:
            obs_elapsed = self.times - dt
            horizon_elapsed = self.airborne_until - dt
            if np.any(obs_elapsed < -1e-9) or horizon_elapsed <= 0:
                return None if strict else np.full(2 * len(self.times) + len(x), 1e4)
            all_t = np.r_[obs_elapsed, horizon_elapsed]
            states = flight_states(theta, np.maximum(all_t, 0.0), k)
            world = states[:-1, :3]
            end = states[-1, :3]
        else:
            states = self._states(*theta[3:], k)
            world = states[self.indices, :3] + theta[:3]
            end = states[self.end_index, :3] + theta[:3]

        q = world @ self.camera.R.T + self.camera.t
        if strict and (world[-1, 2] < -1e-9 or end[2] < -1e-8 or np.any(q[:, 2] <= 1e-8)):
            return None
        xy = q[:, :2] / np.maximum(q[:, 2:], 1e-8)
        if self.camera.k1:
            kr2 = self.camera.k1 * np.sum(xy * xy, axis=1, keepdims=True)
            if strict and np.any(1 + 3 * kr2 <= 0):
                return None
            xy *= 1 + kr2
        d = self.camera.focal_px * xy + self._principal - self.uv
        pix = np.einsum("nij,nj->ni", self.whitener, d).ravel()
        if self.robust_sigma is not None:
            pix = _soft_l1_scale(pix, self.robust_sigma)

        parts = [pix, (x - self.mean) / self.std]
        if "player_xy" in self.constraints:
            val, sd = self.constraints["player_xy"]
            parts.append((theta[:2] - val) / sd)
        if self.receiver is not None:
            parts.append((end[:2] - self.receiver) / FOOT_SD)

        if self.physics_constraints:
            # Soft contact height prior + floor clearance margin (0.20 m)
            parts.append(np.array([
                (theta[2] - self.height_prior_mean) / self.height_prior_sd,
                (end[2] - self.height_prior_mean) / self.height_prior_sd,
                min(0.0, theta[2] - 0.20) / 0.05,
                min(0.0, end[2] - 0.20) / 0.05,
            ]))
            # Half-court side penalties
            side_pen = []
            if self.hitter_sign is not None:
                side_pen.append(min(0.0, self.hitter_sign * theta[0] - 0.10) / 0.15)
            if self.receiver_sign is not None:
                side_pen.append(min(0.0, self.receiver_sign * end[0] - 0.10) / 0.15)
            # Net crossing clearance barrier (only active when crossing x=0)
            horizon_elapsed = self.airborne_until - dt
            if theta[0] * end[0] < 0 and horizon_elapsed > 1e-4:
                try:
                    t_net = brentq(
                        lambda t: flight_states(theta, [t], k)[0, 0],
                        0.0,
                        horizon_elapsed,
                        xtol=1e-6,
                    )
                    _, y_net, z_net = flight_states(theta, [t_net], k)[0, :3]
                    h_net = float(net_height(np.clip(y_net, -DOUBLES_HALF_WIDTH, DOUBLES_HALF_WIDTH)))
                    side_pen.append(min(0.0, z_net - (h_net + 0.03)) / 0.08)
                except ValueError:
                    side_pen.append(-10.0)
            else:
                side_pen.append(-5.0)
            parts.append(np.asarray(side_pen, dtype=float))

        return np.concatenate(parts)


def fit_probe_model(model, *, max_nfev=1500):
    """Multistart MAP matching posterior.fit_map, supporting optional dt parameter."""
    starts = []
    for i, seed6 in enumerate(_seeds(model.camera, model.times, model.uv)):
        seed = seed6.copy()
        if model.fixed_k is None:
            seed = np.r_[seed, model.mean[6] + (i - 1) * model.std[6]]
        if model.fit_dt:
            seed = np.r_[seed, 0.0]
        seed = np.clip(seed, model.lower + 1e-6, model.upper - 1e-6)
        options = dict(x_scale=model.std, diff_step=1e-5, ftol=2e-9, xtol=2e-9, gtol=1e-7, max_nfev=max_nfev)
        opt = least_squares(model.residual, seed, bounds=(model.lower, model.upper), **options)
        x = opt.x
        if model.final_height(x) < -1e-9:
            def decode(p):
                state = p.copy()
                low_v, high_v = model.lower[5], model.upper[5]

                def height(vz):
                    state[5] = vz
                    return model.final_height(state)

                if height(low_v) >= 0:
                    minimum = low_v
                elif height(high_v) <= 0:
                    minimum = high_v
                else:
                    minimum = brentq(height, low_v, high_v, xtol=1e-10)
                state[5] = minimum + p[5] * (high_v - minimum)
                return state

            def bounded_residual(p):
                state = decode(p)
                return np.r_[model.residual(state), min(model.final_height(state), 0.0) / 0.01]

            low, high = model.lower.copy(), model.upper.copy()
            low[5], high[5] = 0.0, 1.0
            p = x.copy()
            p[5] = 0.001
            options["x_scale"] = model.std.copy()
            options["x_scale"][5] = 0.25
            opt = least_squares(bounded_residual, p, bounds=(low, high), **options)
            x = decode(opt.x)
        cost = -model.log_prob(x)
        starts.append((x.copy(), cost, bool(opt.success and np.isfinite(cost))))
    valid = [s for s in starts if s[2]]
    if not valid:
        raise ValueError("No feasible probe MAP converged")
    best_x, best_cost, _ = min(valid, key=lambda s: s[1])
    return best_x, best_cost


def evaluate_fuzhou_probe(shots, checks, variant_name, *, exclude_t0=False, robust_sigma=None,
                          fit_dt=False, physics_constraints=False, fit_k1=False, fixed_k=DEFAULT_DRAG):
    """Run one variant across all 9 Fuzhou shots without touching holdout frames."""
    k1_cameras = {}
    if fit_k1:
        for rally_id, check in checks.items():
            train = [p for p in check["landmarks"] if p["split"] == "train"]
            xyz = np.array([p["world_m"] for p in train])
            uv = np.array([p["pixel"] for p in train])
            size = next(s.camera.image_size for s in shots if s.meta["rally_id"] == rally_id)
            k1_cameras[rally_id] = fit_camera(xyz, uv, size, fit_k1=True)

    per_shot = []
    fit_map_by_id = {}
    holdout_sq = {"development": [], "test": []}

    for shot in shots:
        cam = k1_cameras[shot.meta["rally_id"]] if fit_k1 else shot.camera
        player = shot.meta["player_xy_m"]
        receiver = shot.meta["receiver_xy_m"]
        if fit_k1:
            from badminton.real_study import ground_xy
            if player is not None:
                player = ground_xy(cam, shot.camera.project([*player, 0.0]))
            if receiver is not None:
                receiver = ground_xy(cam, shot.camera.project([*receiver, 0.0]))

        used = shot.role == "fit"
        if exclude_t0:
            used = used & (shot.t > 1e-10)
        model = ProbeStrokeModel(
            cam,
            shot.t[used],
            shot.uv[used],
            horizon=shot.horizon,
            player=player,
            receiver=receiver,
            fixed_k=fixed_k,
            robust_sigma=robust_sigma,
            fit_dt=fit_dt,
            physics_constraints=physics_constraints,
        )
        x, _ = fit_probe_model(model)
        theta, k, dt = model.unpack_full(x)

        # Score holdout frames (all holdout offsets are >= 2 frames = 0.08 s > max dt)
        hold_mask = shot.role == "holdout"
        hold_states = flight_states(theta, np.maximum(shot.t[hold_mask] - dt, 0.0), k)
        hold_pred = cam.project(hold_states[:, :3])
        hold_deltas = hold_pred - shot.uv[hold_mask]
        hold_rmse = rms(hold_deltas)
        holdout_sq[shot.meta["split"]].extend(np.sum(hold_deltas ** 2, axis=1).tolist())

        fit_states = flight_states(theta, np.maximum(shot.t[used] - dt, 0.0), k)
        fit_rmse = rms(cam.project(fit_states[:, :3]) - shot.uv[used])

        nc = net_check(shot, theta, k, shift=dt)
        speed = float(np.linalg.norm(theta[3:]))
        row = dict(
            variant=variant_name,
            **shot.key,
            dt_s=dt,
            k_m_inv=k,
            fit_rmse_px=fit_rmse,
            holdout_rmse_px=hold_rmse,
            launch_x_m=float(theta[0]),
            launch_y_m=float(theta[1]),
            launch_z_m=float(theta[2]),
            launch_speed_m_s=speed,
            next_contact_x_m=nc["next_contact_x_m"],
            next_contact_y_m=nc["next_contact_y_m"],
            next_contact_z_m=nc["next_contact_z_m"],
            net_clearance_m=nc["net_clearance_m"],
            physics_screen=nc["physics_screen"],
        )
        per_shot.append(row)
        fit_map_by_id[shot.meta["shot_id"]] = (theta, k, dt, nc)

    gaps = {}
    for a, b in (("1_03_02_07", "1_03_02_08"), ("3_18_17_13", "3_18_17_14"), ("3_18_17_17", "3_18_17_18")):
        _, _, _, nca = fit_map_by_id[a]
        tb, _, _, _ = fit_map_by_id[b]
        end_a = np.array([nca["next_contact_x_m"], nca["next_contact_y_m"], nca["next_contact_z_m"]])
        gaps[f"{a}->{b}"] = float(np.linalg.norm(end_a - tb[:3]))

    dev_rows = [r for r in per_shot if r["split"] == "development"]
    test_rows = [r for r in per_shot if r["split"] == "test"]
    summary = dict(
        variant=variant_name,
        dev_pooled_holdout_px=float(np.sqrt(np.mean(holdout_sq["development"]))),
        dev_mean_holdout_px=float(np.mean([r["holdout_rmse_px"] for r in dev_rows])),
        dev_physics_pass=sum(r["physics_screen"] == "passes" for r in dev_rows),
        test_pooled_holdout_px=float(np.sqrt(np.mean(holdout_sq["test"]))),
        test_median_holdout_px=float(np.median([r["holdout_rmse_px"] for r in test_rows])),
        test_physics_pass=sum(r["physics_screen"] == "passes" for r in test_rows),
        max_launch_speed_m_s=float(max(r["launch_speed_m_s"] for r in per_shot)),
        median_junction_gap_m=float(np.median(list(gaps.values()))),
        junction_gaps_m=gaps,
    )
    return summary, per_shot


def run_coupled_pairs(shots):
    """Block 2: Joint two-shot continuity coupling on the 3 consecutive Fuzhou pairs."""
    by_id = {s.meta["shot_id"]: s for s in shots}
    pairs = [
        ("1_03_02_07", "1_03_02_08"),
        ("3_18_17_13", "3_18_17_14"),
        ("3_18_17_17", "3_18_17_18"),
    ]
    results = []

    for id_a, id_b in pairs:
        sa, sb = by_id[id_a], by_id[id_b]
        cam = sa.camera
        principal = cam.K[:2, 2]
        horizon_a, horizon_b = sa.horizon, sb.horizon

        # Fit independent starts (using exclude_t0 for clean initializations)
        def single_init(shot, exclude_t0=False):
            used = (shot.role == "fit") & ((shot.t > 1e-10) if exclude_t0 else True)
            m = StrokeModel(
                shot.camera, shot.t[used], shot.uv[used],
                horizon=shot.horizon,
                player=shot.meta["player_xy_m"],
                receiver=shot.meta["receiver_xy_m"],
                fixed_k=DEFAULT_DRAG,
            )
            return fit_map(m, max_nfev=1500).x

        init_a_raw = single_init(sa, False)
        init_b_raw = single_init(sb, False)
        init_a_trim = single_init(sa, True)
        init_b_trim = single_init(sb, True)

        configs = [
            ("independent_baseline", False, False, False, False, False),
            ("coupled_pos_raw", True, False, False, False, False),
            ("coupled_pos_robust", True, True, False, False, False),
            ("coupled_pos_exclude_boundary", True, False, True, False, False),
            ("coupled_pos_shared_tc_excl_bdy", True, False, True, True, False),
            ("coupled_pos_shared_tc_shared_k", True, False, True, True, True),
        ]

        for name, coupled, robust, excl_bdy, fit_tc, shared_k in configs:
            if not coupled:
                xa, xb = init_a_raw, init_b_raw
                ka = kb = DEFAULT_DRAG
                dt_c = 0.0
            else:
                used_a = sa.role == "fit"
                used_b = sb.role == "fit"
                if excl_bdy:
                    # Exclude ambiguous start frames of both shots (t=0 on A and t=0 on B)
                    used_a = used_a & (sa.t > 1e-10)
                    used_b = used_b & (sb.t > 1e-10)
                ta_fit, uva_fit = sa.t[used_a], sa.uv[used_a]
                tb_fit, uvb_fit = sb.t[used_b], sb.uv[used_b]

                # Parameter vector: [theta_a(6), theta_b(6), optional dt_c(1), optional log_k(1)]
                x0 = np.r_[init_a_trim if (excl_bdy or robust) else init_a_raw,
                           init_b_trim if (excl_bdy or robust) else init_b_raw]
                lo = np.r_[LOWER, LOWER]
                hi = np.r_[UPPER, UPPER]
                scale = np.r_[PRIOR_STD, PRIOR_STD]
                if fit_tc:
                    # Junction time shift relative to nominal start_frame of B (horizon_a)
                    max_dtc = min(0.038, float(tb_fit[0]) - 1e-4)
                    min_dtc = max(-0.038, float(ta_fit[-1]) - horizon_a + 1e-4)
                    x0 = np.r_[x0, 0.0]
                    lo = np.r_[lo, min_dtc]
                    hi = np.r_[hi, max_dtc]
                    scale = np.r_[scale, 0.025]
                if shared_k:
                    mu_k = log(DEFAULT_DRAG)
                    x0 = np.r_[x0, mu_k]
                    lo = np.r_[lo, mu_k - 6 * 0.35]
                    hi = np.r_[hi, mu_k + 6 * 0.35]
                    scale = np.r_[scale, 0.35]

                def unpack_pair(v):
                    ta = v[:6]
                    tb = v[6:12]
                    idx = 12
                    dtc = float(v[idx]) if fit_tc else 0.0
                    if fit_tc:
                        idx += 1
                    k_val = float(np.exp(v[idx])) if shared_k else DEFAULT_DRAG
                    return ta, tb, dtc, k_val

                def proj_resid(world, uv_obs):
                    q = world @ cam.R.T + cam.t
                    xy = q[:, :2] / np.maximum(q[:, 2:], 1e-8)
                    d = (cam.focal_px * xy + principal - uv_obs) / PIXEL_SD
                    r = d.ravel()
                    if robust:
                        r = _soft_l1_scale(r, 2.0)
                    return np.r_[r, np.minimum(q[:, 2] - 1e-4, 0.0) / 0.001]

                def residual(v):
                    ta, tb, dtc, k_val = unpack_pair(v)
                    ha = horizon_a + dtc
                    hb = horizon_b - dtc
                    sa_all = flight_states(ta, np.r_[ta_fit, ha], k_val)
                    wa, end_a = sa_all[:-1, :3], sa_all[-1, :3]
                    sb_all = flight_states(tb, np.r_[np.maximum(tb_fit - dtc, 0.0), hb], k_val)
                    wb, end_b = sb_all[:-1, :3], sb_all[-1, :3]

                    parts = [
                        proj_resid(wa, uva_fit),
                        proj_resid(wb, uvb_fit),
                        (ta - PRIOR_MEAN) / PRIOR_STD,
                        (tb - PRIOR_MEAN) / PRIOR_STD,
                        # Tight 3D continuity constraint at the racket contact between shot A and B
                        (end_a - tb[:3]) / 0.03,
                        # Soft floor positivity barriers for endpoints
                        np.array([min(0.0, end_a[2]) / 0.01, min(0.0, end_b[2]) / 0.01]),
                    ]
                    if sa.meta["player_xy_m"] is not None:
                        parts.append((ta[:2] - sa.meta["player_xy_m"]) / FOOT_SD)
                    if sb.meta["player_xy_m"] is not None:
                        # Junction player's foot proxy anchors the shared contact position once
                        parts.append((0.5 * (end_a[:2] + tb[:2]) - sb.meta["player_xy_m"]) / FOOT_SD)
                    if sb.meta["receiver_xy_m"] is not None:
                        parts.append((end_b[:2] - sb.meta["receiver_xy_m"]) / FOOT_SD)
                    if fit_tc:
                        parts.append(np.array([dtc / 0.025]))
                    if shared_k:
                        parts.append(np.array([(log(k_val) - log(DEFAULT_DRAG)) / 0.35]))
                    return np.concatenate(parts)

                opt = least_squares(
                    residual,
                    np.clip(x0, lo + 1e-6, hi - 1e-6),
                    bounds=(lo, hi),
                    x_scale=scale,
                    diff_step=1e-5,
                    ftol=2e-9,
                    xtol=2e-9,
                    gtol=1e-7,
                    max_nfev=1200,
                )
                xa, xb, dt_c, ka = unpack_pair(opt.x)
                kb = ka

            # Evaluate holdout errors and physical checks
            ha_mask = sa.role == "holdout"
            hb_mask = sb.role == "holdout"
            err_a = rms(cam.project(flight_states(xa, sa.t[ha_mask], ka)[:, :3]) - sa.uv[ha_mask])
            err_b = rms(cam.project(flight_states(xb, np.maximum(sb.t[hb_mask] - dt_c, 0.0), kb)[:, :3]) - sb.uv[hb_mask])
            end_a = flight_states(xa, [horizon_a + dt_c], ka)[0, :3]
            gap = float(np.linalg.norm(end_a - xb[:3]))
            nca = net_check(sa, xa, ka, shift=-dt_c)
            # Recompute shot A net check cleanly with modified horizon_a + dt_c
            # (net_check uses shot.horizon - shift, so shift=-dt_c gives horizon_a + dt_c)
            ncb = net_check(sb, xb, kb, shift=dt_c)
            results.append(dict(
                pair=f"{id_a}->{id_b}",
                split=sa.meta["split"],
                variant=name,
                dt_c_s=dt_c,
                k_m_inv=ka,
                junction_gap_m=gap,
                a_holdout_px=err_a,
                b_holdout_px=err_b,
                a_speed_m_s=float(np.linalg.norm(xa[3:])),
                b_speed_m_s=float(np.linalg.norm(xb[3:])),
                a_physics=nca["physics_screen"],
                b_physics=ncb["physics_screen"],
            ))
    return results


def run_shared_rally_k(shots):
    """Block 3: Estimate ONE shared drag k across all 5 shots of rally 3_18_17."""
    rally_shots = [s for s in shots if s.meta["rally_id"] == "3_18_17"]
    cam = rally_shots[0].camera
    principal = cam.K[:2, 2]
    out = {}

    for mode, exclude_t0, robust in (
        ("shared_k_raw", False, False),
        ("shared_k_exclude_t0", True, False),
        ("shared_k_robust", False, True),
    ):
        # Independent per-shot initializations at fixed k
        inits = []
        fit_masks = []
        for s in rally_shots:
            used = (s.role == "fit") & ((s.t > 1e-10) if exclude_t0 else True)
            fit_masks.append(used)
            m = StrokeModel(
                cam, s.t[used], s.uv[used],
                horizon=s.horizon,
                player=s.meta["player_xy_m"],
                receiver=s.meta["receiver_xy_m"],
                fixed_k=DEFAULT_DRAG,
            )
            inits.append(fit_map(m, max_nfev=1200).x)

        mu_k = log(DEFAULT_DRAG)
        x0 = np.r_[np.concatenate(inits), mu_k]
        lo = np.r_[np.tile(LOWER, len(rally_shots)), mu_k - 6 * 0.35]
        hi = np.r_[np.tile(UPPER, len(rally_shots)), mu_k + 6 * 0.35]
        scale = np.r_[np.tile(PRIOR_STD, len(rally_shots)), 0.35]

        def residual(v):
            k_val = float(np.exp(v[-1]))
            parts = [np.array([(v[-1] - mu_k) / 0.35])]
            for i, (s, used) in enumerate(zip(rally_shots, fit_masks)):
                th = v[6 * i : 6 * (i + 1)]
                st = flight_states(th, np.r_[s.t[used], s.horizon], k_val)
                world, end = st[:-1, :3], st[-1, :3]
                q = world @ cam.R.T + cam.t
                xy = q[:, :2] / np.maximum(q[:, 2:], 1e-8)
                d = ((cam.focal_px * xy + principal - s.uv[used]) / PIXEL_SD).ravel()
                if robust:
                    d = _soft_l1_scale(d, 2.0)
                parts.extend([
                    d,
                    (th - PRIOR_MEAN) / PRIOR_STD,
                    np.minimum(q[:, 2] - 1e-4, 0.0) / 0.001,
                    np.array([min(0.0, end[2]) / 0.01]),
                ])
                if s.meta["player_xy_m"] is not None:
                    parts.append((th[:2] - s.meta["player_xy_m"]) / FOOT_SD)
                if s.meta["receiver_xy_m"] is not None:
                    parts.append((end[:2] - s.meta["receiver_xy_m"]) / FOOT_SD)
            return np.concatenate(parts)

        opt = least_squares(
            residual,
            np.clip(x0, lo + 1e-6, hi - 1e-6),
            bounds=(lo, hi),
            x_scale=scale,
            diff_step=1e-5,
            ftol=2e-9,
            xtol=2e-9,
            gtol=1e-7,
            max_nfev=1200,
        )
        k_est = float(np.exp(opt.x[-1]))
        hold_sq = []
        passes = 0
        shot_details = []
        for i, s in enumerate(rally_shots):
            th = opt.x[6 * i : 6 * (i + 1)]
            hm = s.role == "holdout"
            pred = cam.project(flight_states(th, s.t[hm], k_est)[:, :3])
            deltas = pred - s.uv[hm]
            hold_sq.extend(np.sum(deltas ** 2, axis=1).tolist())
            nc = net_check(s, th, k_est)
            passes += int(nc["physics_screen"] == "passes")
            shot_details.append(dict(
                shot_id=s.meta["shot_id"],
                shot_type=s.meta["shot_type"],
                holdout_rmse_px=rms(deltas),
                speed_m_s=float(np.linalg.norm(th[3:])),
                physics_screen=nc["physics_screen"],
            ))
        out[mode] = dict(
            shared_k_m_inv=k_est,
            pooled_holdout_rmse_px=float(np.sqrt(np.mean(hold_sq))),
            physics_pass=passes,
            total_shots=len(rally_shots),
            shots=shot_details,
        )
    return out


def run_nycu_diagnostics():
    """Block 4: Error attribution on NYCU 001/002/003 real stereo trials."""
    report = {"trials": []}
    for trial in NYCU_TRIALS:
        path = NYCU_RAW / "vicon_dataset" / trial
        left, frames, times, seen_a, ua = nycu_stream(path, "L")
        right, _, times_b, seen_b, ub = nycu_stream(path, "R")

        # Baseline Stage 6 monocular fit + stereo reference
        opts = Settings(
            launch_a_s=0.0,
            stop_a_s=np.nextafter(times[-1], np.inf),
            model="fixed_drag_map",
            clock_source="published_shared",
            sigma_a_px=2.5,
            sigma_b_px=2.5,
            sync_sigma_s=1 / 120 / np.sqrt(12),
            max_gap_a_s=1.5 / 120,
        )
        base_fit = _fit_a(left.ideal, times[seen_a], left.rectify(ua[seen_a]), opts)
        base_rep, base_rows = _score(left.ideal, right, base_fit, times_b[seen_b], ub[seen_b], None, opts)
        ref_xyz = np.array([[r["x_ref_m"], r["y_ref_m"], r["z_ref_m"]] for r in base_rows])
        ref_t = np.array([r["t_since_launch_s"] for r in base_rows])

        # 4a) 3D Physics Floor: fit ODE directly to stereo-triangulated 3D trajectory
        def fit_3d_ode(free_k=False, fixed_k=DEFAULT_DRAG, free_accel_bias=False):
            # Simple linear start from first 10 frames
            v0_est = (ref_xyz[10] - ref_xyz[0]) / (ref_t[10] - ref_t[0])
            x0 = np.r_[ref_xyz[0], v0_est]
            if free_k:
                x0 = np.r_[x0, log(DEFAULT_DRAG)]
            if free_accel_bias:
                x0 = np.r_[x0, 0.0, 0.0, 0.0]

            def res(v):
                th = v[:6]
                idx = 6
                k_val = float(np.exp(v[idx])) if free_k else fixed_k
                if free_k:
                    idx += 1
                pos = flight_states(th, ref_t, k_val)[:, :3]
                if free_accel_bias:
                    ab = v[idx : idx + 3]
                    pos = pos + 0.5 * (ref_t[:, None] ** 2) * ab[None, :]
                return (pos - ref_xyz).ravel()

            opt = least_squares(res, x0, ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=800)
            th = opt.x[:6]
            idx = 6
            k_val = float(np.exp(opt.x[idx])) if free_k else fixed_k
            if free_k:
                idx += 1
            pos = flight_states(th, ref_t, k_val)[:, :3]
            ab = opt.x[idx : idx + 3].tolist() if free_accel_bias else None
            if free_accel_bias:
                pos = pos + 0.5 * (ref_t[:, None] ** 2) * np.asarray(ab)[None, :]
            err_3d = rms(pos - ref_xyz)
            err_l = rms(left.project(pos) - ua[seen_a])
            err_r = rms(right.project(pos) - ub[seen_b])
            return dict(
                k_m_inv=k_val,
                accel_bias_m_s2=ab,
                launch_xyz_m=th[:3].tolist(),
                launch_v_m_s=th[3:].tolist(),
                speed_m_s=float(np.linalg.norm(th[3:])),
                rmse_3d_m=err_3d,
                left_rmse_px=err_l,
                right_rmse_px=err_r,
            )

        floor_fixed_k = fit_3d_ode(free_k=False, fixed_k=DEFAULT_DRAG)
        floor_free_k = fit_3d_ode(free_k=True)
        floor_free_k_bias = fit_3d_ode(free_k=True, free_accel_bias=True)

        # 4b) Monocular Left-Only Ablations (strictly blind to right view!)
        ua_rect = left.rectify(ua[seen_a])
        t_vis = times[seen_a]
        mono_variants = {}

        def eval_mono(name, theta, k_val):
            pred = flight_states(theta, ref_t, k_val)[:, :3]
            pred_l = left.project(pred)
            pred_r = right.project(pred)
            du = pred_r[:, 0] - ub[seen_b, 0]
            dv = pred_r[:, 1] - ub[seen_b, 1]
            mono_variants[name] = dict(
                k_m_inv=float(k_val),
                left_rmse_px=rms(pred_l - ua[seen_a]),
                right_rmse_px=rms(pred_r - ub[seen_b]),
                right_du_start_end_px=[float(du[0]), float(du[-1])],
                right_dv_rmse_px=float(np.sqrt(np.mean(dv ** 2))),
                rmse_3d_to_stereo_m=rms(pred - ref_xyz),
                launch_depth_err_m=float(np.linalg.norm(pred[0] - ref_xyz[0])),
            )

        eval_mono("baseline_fixed_k_sigma2.5", base_fit.theta, base_fit.k)

        # Variant: joint_drag (Stage 5 prior, sigma=2.5)
        opts_j = Settings(
            launch_a_s=0.0, stop_a_s=np.nextafter(times[-1], np.inf),
            model="joint_drag", clock_source="published_shared", sigma_a_px=2.5, sigma_b_px=2.5,
        )
        fit_j = _fit_a(left.ideal, t_vis, ua_rect, opts_j)
        eval_mono("mono_joint_drag_sigma2.5", fit_j.theta, fit_j.k)

        # Variant: tighter realistic pixel sigma (1.0 px instead of 2.5 px — reduces prior pull!)
        for sig in (1.0, 0.5):
            opts_s = Settings(
                launch_a_s=0.0, stop_a_s=np.nextafter(times[-1], np.inf),
                model="fixed_drag_map", clock_source="published_shared", sigma_a_px=sig, sigma_b_px=2.5,
            )
            fit_s = _fit_a(left.ideal, t_vis, ua_rect, opts_s)
            eval_mono(f"mono_fixed_k_sigma{sig}", fit_s.theta, fit_s.k)

            opts_js = Settings(
                launch_a_s=0.0, stop_a_s=np.nextafter(times[-1], np.inf),
                model="joint_drag", clock_source="published_shared", sigma_a_px=sig, sigma_b_px=2.5,
            )
            fit_js = _fit_a(left.ideal, t_vis, ua_rect, opts_js)
            eval_mono(f"mono_joint_drag_sigma{sig}", fit_js.theta, fit_js.k)

        # Variant: uninformative prior (remove court-centered PRIOR_MEAN pull at sigma=1.0)
        m_weak = PosteriorModel(left.ideal, t_vis, ua_rect, sigma_px=1.0, fixed_k=DEFAULT_DRAG)
        m_weak.std = np.array([1e4, 1e4, 1e4, 1e4, 1e4, 1e4])
        fit_weak = fit_map(m_weak, max_nfev=1500)
        eval_mono("mono_fixed_k_no_prior_sigma1.0", *m_weak.unpack(fit_weak.x))

        # Variant: oracle true-k from stereo_3d_fit (tests if error is drag mismatch vs weak monocular signal)
        opts_ok = Settings(
            launch_a_s=0.0, stop_a_s=np.nextafter(times[-1], np.inf),
            model="fixed_drag_map", k=floor_free_k["k_m_inv"],
            clock_source="published_shared", sigma_a_px=1.0, sigma_b_px=2.5,
        )
        fit_ok = _fit_a(left.ideal, t_vis, ua_rect, opts_ok)
        eval_mono("mono_oracle_k_sigma1.0", fit_ok.theta, fit_ok.k)

        # Also check stereo ray-gap & epipolar quality
        gaps = [r["ray_gap_m"] for r in base_rows]
        tri_a = [r["tri_a_px"] for r in base_rows]
        tri_b = [r["tri_b_px"] for r in base_rows]
        report["trials"].append(dict(
            trial=trial,
            n_frames=len(ref_t),
            duration_s=float(ref_t[-1]),
            stereo_mean_ray_gap_mm=float(np.mean(gaps) * 1000),
            stereo_tri_rms_px=[float(np.sqrt(np.mean(np.square(tri_a)))),
                               float(np.sqrt(np.mean(np.square(tri_b))))],
            floor_3d_fixed_k=floor_fixed_k,
            floor_3d_free_k=floor_free_k,
            floor_3d_free_k_accel_bias=floor_free_k_bias,
            monocular_variants=mono_variants,
        ))

    # 4c) Shared-k monocular (left-only) across all 3 NYCU trials jointly
    trials_cache = []
    for trial, trep in zip(NYCU_TRIALS, report["trials"]):
        path = NYCU_RAW / "vicon_dataset" / trial
        left, _, times, seen_a, ua = nycu_stream(path, "L")
        right, _, times_b, seen_b, ub = nycu_stream(path, "R")
        t_vis = times[seen_a]
        ua_rect = left.rectify(ua[seen_a])
        opts0 = Settings(
            launch_a_s=0.0, stop_a_s=np.nextafter(t_vis[-1], np.inf),
            model="fixed_drag_map", clock_source="published_shared", sigma_a_px=1.0, sigma_b_px=2.5,
        )
        fit0 = _fit_a(left.ideal, t_vis, ua_rect, opts0)
        _, rows0 = _score(left.ideal, right, fit0, times_b[seen_b], ub[seen_b], None, opts0)
        ref_xyz = np.array([[r["x_ref_m"], r["y_ref_m"], r["z_ref_m"]] for r in rows0])
        trials_cache.append((trial, left, right, t_vis, ua_rect, ub[seen_b], fit0.theta, ref_xyz))

    shared_results = {}
    for sig_a in (2.5, 1.0):
        mu_k = log(DEFAULT_DRAG)
        x0 = np.r_[np.concatenate([c[6] for c in trials_cache]), mu_k]
        lo = np.r_[np.tile(LOWER, len(trials_cache)), mu_k - 6 * 0.35]
        hi = np.r_[np.tile(UPPER, len(trials_cache)), mu_k + 6 * 0.35]
        scale = np.r_[np.tile(PRIOR_STD, len(trials_cache)), 0.35]

        def res_shared(v):
            k_val = float(np.exp(v[-1]))
            parts = [np.array([(v[-1] - mu_k) / 0.35])]
            for i, (_, left, _, t_vis, ua_rect, _, _, _) in enumerate(trials_cache):
                th = v[6 * i : 6 * (i + 1)]
                pos = flight_states(th, t_vis, k_val)[:, :3]
                q = pos @ left.ideal.R.T + left.ideal.t
                xy = q[:, :2] / np.maximum(q[:, 2:], 1e-8)
                d = ((left.ideal.focal_px * xy + left.ideal.K[:2, 2] - ua_rect) / sig_a).ravel()
                parts.extend([d, (th - PRIOR_MEAN) / PRIOR_STD])
            return np.concatenate(parts)

        opt = least_squares(
            res_shared, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=scale, max_nfev=800
        )
        k_est = float(np.exp(opt.x[-1]))
        per_t = {}
        for i, (tr, _, right, t_vis, _, ub_nat, _, ref_xyz) in enumerate(trials_cache):
            th = opt.x[6 * i : 6 * (i + 1)]
            pos = flight_states(th, t_vis, k_est)[:, :3]
            per_t[tr] = dict(
                right_rmse_px=rms(right.project(pos) - ub_nat),
                rmse_3d_to_stereo_m=rms(pos - ref_xyz),
            )
        shared_results[f"sigma_{sig_a}"] = dict(shared_k_m_inv=k_est, trials=per_t)
    report["shared_k_left_only"] = shared_results
    return report


def run_bfmd_audio_probe():
    """Block 5: Check if BFMD Malaysia rally has clear acoustic hit peaks near annotated hits."""
    video = ROOT / "data" / "raw" / "bfmd" / "demo_petronas.mp4"
    events_csv = ROOT / "artifacts" / "stage1_supplements" / "bfmd" / "malaysia_game1_rally0" / "events.csv"
    if not video.exists() or not events_csv.exists():
        return {"available": False}
    events = list(csv.DictReader(events_csv.open(encoding="utf-8-sig")))
    hit_times = [float(r["timestamp_s"]) for r in events]

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    sr = 16000
    proc = subprocess.run(
        [ff, "-i", str(video), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    wav = np.frombuffer(proc.stdout, dtype=np.float32)
    # High-pass emphasize sharp racket-impact transients (>1.5 kHz) via short-time energy
    win = int(0.010 * sr)  # 10 ms bins
    n_bins = len(wav) // win
    frames = wav[: n_bins * win].reshape(n_bins, win)
    # First-order difference acts as simple high-pass filter suppressing commentary/crowd rumble
    hp = np.diff(frames, axis=1)
    energy = np.sqrt(np.mean(hp ** 2, axis=1))
    times = (np.arange(n_bins) + 0.5) * (win / sr)
    med = float(np.median(energy))
    mad = float(np.median(np.abs(energy - med))) + 1e-9
    zscore = (energy - med) / (1.4826 * mad)

    matches = []
    for r, t_hit in zip(events, hit_times):
        near = np.abs(times - t_hit) <= 0.10
        local_idx = np.flatnonzero(near)
        best = local_idx[int(np.argmax(zscore[local_idx]))]
        matches.append(dict(
            shot_index=int(r["shot_index"]),
            shot_type=r["shot_type_en"],
            video_time_s=round(t_hit, 4),
            peak_audio_time_s=round(float(times[best]), 4),
            offset_ms=round((float(times[best]) - t_hit) * 1000, 1),
            peak_zscore=round(float(zscore[best]), 2),
        ))
    return dict(
        available=True,
        audio_duration_s=round(len(wav) / sr, 3),
        sample_rate_hz=sr,
        n_annotated_hits=len(events),
        hit_audio_peaks=matches,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shots, checks = inputs(STAGE6_DIR)

    print("Running Block 1: Fuzhou single-shot ablations...")
    single_configs = [
        ("0_baseline", dict()),
        ("A1_robust_2sigma", dict(robust_sigma=2.0)),
        ("A2_exclude_t0", dict(exclude_t0=True)),
        ("A3_robust_and_excl_t0", dict(exclude_t0=True, robust_sigma=2.0)),
        ("A4_free_dt_excl_t0", dict(exclude_t0=True, fit_dt=True)),
        ("B1_physics_only", dict(physics_constraints=True)),
        ("B2_excl_t0_plus_physics", dict(exclude_t0=True, physics_constraints=True)),
        ("B3_robust_plus_physics", dict(robust_sigma=2.0, physics_constraints=True)),
        ("D1_k1_camera_baseline", dict(fit_k1=True)),
        ("D2_k1_camera_excl_t0", dict(fit_k1=True, exclude_t0=True)),
    ]
    single_summaries = []
    single_rows = []
    for name, kwargs in single_configs:
        summary, rows = evaluate_fuzhou_probe(shots, checks, name, **kwargs)
        single_summaries.append(summary)
        single_rows.extend(rows)

    print("Running Block 2: Fuzhou adjacent-shot continuity coupling...")
    coupled_rows = run_coupled_pairs(shots)

    print("Running Block 3: Fuzhou shared-rally drag k (rally 3_18_17)...")
    rally_k = run_shared_rally_k(shots)

    print("Running Block 4: NYCU stereo error attribution...")
    nycu = run_nycu_diagnostics()

    print("Running Block 5: BFMD Malaysia audio transient check...")
    bfmd_audio = run_bfmd_audio_probe()

    # Save structured outputs
    write_json(OUT_DIR / "fuzhou-single-summary.json", {"variants": single_summaries})
    with (OUT_DIR / "fuzhou-single-shots.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in single_rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(single_rows)
    with (OUT_DIR / "fuzhou-coupled-pairs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in coupled_rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(coupled_rows)
    write_json(OUT_DIR / "fuzhou-shared-rally-k.json", rally_k)
    write_json(OUT_DIR / "nycu-attribution.json", nycu)
    write_json(OUT_DIR / "bfmd-audio-probe.json", bfmd_audio)

    # Print compact console digest
    print("\n=== BLOCK 1: FUZHOU SINGLE-SHOT SUMMARY ===")
    for s in single_summaries:
        print(
            f"{s['variant']:26s} | dev={s['dev_pooled_holdout_px']:.2f}px ({s['dev_physics_pass']}/2) "
            f"| test={s['test_pooled_holdout_px']:.2f}px med={s['test_median_holdout_px']:.2f}px ({s['test_physics_pass']}/7) "
            f"| maxV={s['max_launch_speed_m_s']:.1f}m/s | medGap={s['median_junction_gap_m']:.2f}m"
        )

    print("\n=== BLOCK 2: COUPLED CONSECUTIVE PAIRS ===")
    for r in coupled_rows:
        print(
            f"{r['pair']} | {r['variant']:30s} | gap={r['junction_gap_m']:.3f}m | dt={r['dt_c_s']*1000:+5.1f}ms "
            f"| k={r['k_m_inv']:.3f} | hold=({r['a_holdout_px']:.2f}, {r['b_holdout_px']:.2f})px "
            f"| V=({r['a_speed_m_s']:.1f}, {r['b_speed_m_s']:.1f}) | phys=({r['a_physics']} | {r['b_physics']})"
        )

    print("\n=== BLOCK 3: SHARED RALLY K (3_18_17, 5 SHOTS) ===")
    for mode, d in rally_k.items():
        print(f"{mode:22s} | k={d['shared_k_m_inv']:.4f} | pooled_hold={d['pooled_holdout_rmse_px']:.2f}px | phys={d['physics_pass']}/{d['total_shots']}")

    print("\n=== BLOCK 4: NYCU STEREO ERROR ATTRIBUTION ===")
    for t in nycu["trials"]:
        f0 = t["floor_3d_fixed_k"]
        fk = t["floor_3d_free_k"]
        fb = t["floor_3d_free_k_accel_bias"]
        print(
            f"Trial {t['trial']} (gap={t['stereo_mean_ray_gap_mm']:.1f}mm): "
            f"3D-floor[k=0.217]={f0['rmse_3d_m']*100:.2f}cm (R={f0['right_rmse_px']:.1f}px) | "
            f"3D-floor[free k={fk['k_m_inv']:.3f}]={fk['rmse_3d_m']*100:.2f}cm (R={fk['right_rmse_px']:.1f}px) | "
            f"3D-floor[k={fb['k_m_inv']:.3f}+ab]={fb['rmse_3d_m']*100:.2f}cm (ab={[round(x,2) for x in fb['accel_bias_m_s2']]})"
        )
        for mname, md in t["monocular_variants"].items():
            print(
                f"   {mname:32s}: k={md['k_m_inv']:.3f} | L={md['left_rmse_px']:.2f}px "
                f"| R={md['right_rmse_px']:5.2f}px du={md['right_du_start_end_px'][0]:+.1f}->{md['right_du_start_end_px'][1]:+.1f} "
                f"| 3D={md['rmse_3d_to_stereo_m']:.3f}m"
            )

    print("   Shared-k left-only across NYCU 001+002+003:")
    for sk, sd in nycu["shared_k_left_only"].items():
        rlist = [round(sd["trials"][t]["right_rmse_px"], 2) for t in NYCU_TRIALS]
        mlist = [round(sd["trials"][t]["rmse_3d_to_stereo_m"], 3) for t in NYCU_TRIALS]
        print(f"      {sk}: shared_k={sd['shared_k_m_inv']:.4f} | R={rlist} px | 3D={mlist} m")

    print("\n=== BLOCK 5: BFMD MALAYSIA AUDIO TRANSIENTS ===")
    print(json.dumps(bfmd_audio, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
