"""Fast structural proposals for the fixed-drag rally fitter.

The candidate graph profiles a local approximation to damped flight. Only
shortlisted paths are reconstructed and ranked with the original drag ODE.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .court import DOUBLES_HALF_WIDTH, NET_DEPTH, net_height
from .crossing import passage_residual
from .flight import DEFAULT_DRAG, GRAVITY
from .inverse import LOWER, PRIOR_MEAN, PRIOR_STD, UPPER
from .observations import FOOT_SD, PIXEL_SD
from .posterior import pixel_whitener, soft_l1_residual


@dataclass(frozen=True)
class SearchSettings:
    complexity_scale: float = 1.0
    clutter_cost: float = 15.0
    missing_cost: float = 17.0
    min_separation_s: float = .16
    max_edge_s: float = 2.8
    beam: int = 5
    finalists: int = 3
    max_nfev: int = 48
    long_nfev: int = 16
    local_nfev: int = 40
    weak_gap_s: float = .62
    weak_residual: float = 5.
    audio_gain: float = 3.
    same_side_cost: float = 3.

    def __post_init__(self):
        if (not all(np.isfinite(x) and x > 0 for x in vars(self).values())
                or self.missing_cost < self.clutter_cost or self.max_edge_s <= self.min_separation_s):
            raise ValueError("Invalid structural search settings")
        for v in (self.beam, self.finalists, self.max_nfev, self.long_nfev, self.local_nfev):
            if not isinstance(v, int):
                raise ValueError("Search and optimizer budgets must be positive integers")


def observation_cost(whitened, settings):
    """Stage 6.5 soft-L1 with a uniform outlier component (relative peak density)."""
    loss = .5 * np.square(soft_l1_residual(whitened, 2.)).sum(axis=-1)
    return np.logaddexp(0., -settings.clutter_cost) - np.logaddexp(-loss, -settings.clutter_cost)


def normal_return(a, b):
    """Only use the net condition when distinct players on opposite halves support it."""
    if a.get("side") is None or b.get("side") is None or a["side"] == b["side"]:
        return False
    f = np.asarray([a.get("feet_xy_m", [None]*2), b.get("feet_xy_m", [None]*2)], float)
    return bool(np.isfinite(f).all() and f[0, 0] * f[1, 0] < -.10)


def collision_at_rest(t, p, sd):
    """Estimate the beginning of a stationary suffix from training data alone."""
    if len(t) < 8:
        return None
    centre = np.median(p[-4:], axis=0)
    distance = np.linalg.norm(p-centre, axis=1)
    i = len(t)-1
    while i > 0 and distance[i-1] <= 3*sd and t[i]-t[i-1] < .17:
        i -= 1
    if i < 3 or len(t)-i < 4 or t[-1]-t[i] < .14:
        return None
    if t[i] - t[i-1] > .19 or np.linalg.norm(p[i-3]-centre) < 4*sd:
        return None
    return float(t[i])


def end_hypotheses(t, uv, camera, last_view_s, enabled, external):
    """Unknown always competes. Disappearance supports only visibility censoring."""
    unknown = dict(kind="unknown", time_s=None, sigma_s=.08, source="no observed impact")
    hypotheses = [unknown]
    if not enabled:
        return hypotheses
    stop = collision_at_rest(t, uv, PIXEL_SD)
    if stop is not None:
        for kind in ("collision", "ground", "net"):
            hypotheses.append(dict(kind=kind, time_s=stop, sigma_s=.08,
                                   source="sustained stationary suffix following motion"))
    if len(t) >= 3 and last_view_s-t[-1] >= .32:
        w, h = camera.image_size
        u, v = uv[-1]
        delta = uv[-1]-uv[-3]
        edge = np.array([u, w-1-u, v, h-1-v]) < .04*min(w, h)
        outward = np.r_[-delta[0], delta[0], -delta[1], delta[1]] > 2*PIXEL_SD
        kind = "out_of_view" if np.any(edge & outward) else "interruption"
        hypotheses.append(dict(kind=kind, time_s=float(t[-1]), sigma_s=.10,
                               source="motion toward image edge and trailing loss" if kind == "out_of_view"
                               else "trailing tracking gap"))
    for event in external or ():
        if event["kind"] not in {"ground", "net", "collision", "out_of_view", "interruption"}:
            raise ValueError("Unknown externally proposed terminal kind")
        if not np.isfinite(event["time_s"]) or not np.isfinite(event["sigma_s"]) or event["sigma_s"] <= 0:
            raise ValueError("Terminal candidate requires a time and positive temporal scale")
        hypotheses.append(dict(event))
    return hypotheses


def terminal_cost(end, state):
    """Relative prior/type and surface evidence. Missing-tail candidates carry no impact anchor."""
    kind = end["kind"]
    if kind == "unknown":
        return 0.
    if kind in {"out_of_view", "interruption"}:
        return -1.
    if kind == "collision":
        return 2.5
    if state is None:
        return 10.
    if kind == "ground":
        scale = max(.12, abs(state[5])*end["sigma_s"])
        return .5*(state[2]/scale)**2 + .5*(max(state[5], 0.)/2.)**2
    top = net_height(np.clip(state[1], -DOUBLES_HALF_WIDTH, DOUBLES_HALF_WIDTH))
    return 1. + .5*((state[0]/.20)**2 + (max(abs(state[1])-DOUBLES_HALF_WIDTH, 0.)/.20)**2
                    + (max(state[2]-top, top-NET_DEPTH-state[2], 0.)/.18)**2)


def _basis(t, b):
    # dv/dt = -b/(1+bt)*v + g integrates in closed form. b spans plausible
    # k*launch speeds. Stage 7A's exact nonlinear drag replaces this screen.
    h = np.log1p(b*t)/b
    drop = -GRAVITY*(.25*t*t + .5*(t-h)/b)
    return h, drop


class CandidateGraph:
    def __init__(self, camera, times, uv, mask, covariance, candidates, geometry, ends, settings):
        self.camera, self.candidates, self.use_geometry = camera, candidates, geometry
        self.ends, self.s = ends, settings
        self.t, self.uv = times[mask], uv[mask]
        self.W = pixel_whitener(uv, mask, sigma_px=PIXEL_SD, R=covariance)
        self.penalty = settings.complexity_scale * 2*np.log(max(3, len(self.t)))
        self.floor = np.array([c.get("feet_xy_m", [None, None]) for c in candidates], float).reshape(-1, 2)
        self.has_floor = np.isfinite(self.floor).all(axis=1) & bool(geometry)
        self.hits = np.array([c["time_s"] for c in candidates])
        self.principal = camera.K[:2, 2]
        if len(self.t):
            # For each image ray, form the two equations (R_i - u_i R_z)(p-C)=0.
            _, rays = camera.rays(self.uv)
            rays_camera = rays @ camera.R.T
            normalized = rays_camera[:, :2] / rays_camera[:, 2, None]
            self.planes = camera.R[:2][None] - normalized[:, :, None]*camera.R[2]
        self.edge = lru_cache(maxsize=None)(self._edge)
        self.static = lru_cache(maxsize=None)(self._static)

    def _static(self, lo, hi):
        if lo >= hi:
            return 0.
        centre = np.median(self.uv[lo:hi], axis=0)
        white = np.einsum("nij,nj->ni", self.W[lo:hi], self.uv[lo:hi]-centre)
        return float(observation_cost(white, self.s).sum()) + np.log(max(2, hi-lo))

    def background(self, end):
        # After a visible stop, stationary centres are still scored on the same clock.
        if end["time_s"] is None:
            return 0.
        lo = int(np.searchsorted(self.t, end["time_s"], side="right"))
        if end["kind"] in {"ground", "collision", "net"}:
            return self.static(lo, len(self.t))
        return (len(self.t)-lo)*self.s.missing_cost

    def event_cost(self, i):
        strength = float(self.candidates[i].get("audio_confidence", 0.) or 0.)
        return self.penalty - self.s.audio_gain*np.clip(strength, 0., 1.)

    def same_side(self, i, j):
        side = self.candidates[i].get("side")
        return self.s.same_side_cost if self.use_geometry and side is not None and side == self.candidates[j].get("side") else 0.

    def _edge(self, i, j, end_id=-1):
        start = self.hits[i]
        end = self.ends[end_id] if j is None else None
        stop = self.hits[j] if j is not None else (end["time_s"] if end["time_s"] is not None else self.t[-1])
        lo = np.searchsorted(self.t, start)
        hi = np.searchsorted(self.t, stop, side="left" if j is not None else "right")
        dt = self.t[lo:hi]-start
        dur = max(0., stop-start)
        fallback = np.r_[self.floor[i] if self.has_floor[i] else [0., 0.], 1.7, 0., 0., 3.]
        if len(dt) < 3 or dur <= 0:
            return self.s.missing_cost*len(dt)+6., fallback
        A, W = self.planes[lo:hi], self.W[lo:hi]
        camera = self.camera
        side = np.sign(self.floor[i, 0]) if self.has_floor[i] else 0.
        normal = j is not None and self.use_geometry and normal_return(self.candidates[i], self.candidates[j])
        best = (np.inf, fallback)
        for b in (1.3, 4.5, 12.):
            h, drop = _basis(dt, b)
            h_end, z_end = _basis(dur, b)
            design = np.concatenate((A, A*h[:, None, None]), axis=2)
            rhs = A @ camera.center - A[:, :, 2]*drop[:, None]
            fixed_A, fixed_y = [np.diag(1/PRIOR_STD)], [PRIOR_MEAN/PRIOR_STD]
            if self.has_floor[i]:
                fixed_A.append(np.eye(6)[:2]/FOOT_SD)
                fixed_y.append(self.floor[i]/FOOT_SD)
            if j is not None and self.has_floor[j]:
                fixed_A.append((np.eye(6)[:2]+h_end*np.eye(6)[3:5])/FOOT_SD)
                fixed_y.append(self.floor[j]/FOOT_SD)
            if j is not None:
                fixed_A.append((np.eye(6)[2:3]+h_end*np.eye(6)[5:6])/PRIOR_STD[2])
                fixed_y.append([(PRIOR_MEAN[2]-z_end)/PRIOR_STD[2]])
            fixed_A, fixed_y = np.vstack(fixed_A), np.concatenate(fixed_y)
            depth = np.full(len(dt), max(1., np.linalg.norm(camera.center)))
            weights = np.ones(len(dt))
            for _ in range(3):
                scale = (camera.focal_px / depth * weights)
                X = (W @ design) * scale[:, None, None]
                y = (W @ rhs[:, :, None])[:, :, 0] * scale[:, None]
                state = np.linalg.lstsq(np.vstack((X.reshape(-1, 6), fixed_A)),
                                        np.r_[y.ravel(), fixed_y], rcond=None)[0]
                path = state[:3] + h[:, None]*state[3:]
                path[:, 2] += drop
                depth = np.maximum(path @ camera.R[2] + camera.t[2], 1.)
                residual = (np.einsum("nij,j->ni", design, state)-rhs) * (camera.focal_px/depth[:, None])
                white = np.einsum("nij,nj->ni", W, residual)
                weights = np.minimum(1., np.sqrt(2./np.maximum(1., np.linalg.norm(white, axis=1))))
            finish = state[:3]+h_end*state[3:]+[0., 0., z_end]
            loss = observation_cost(white, self.s).sum() + .5*np.square(fixed_A@state-fixed_y).sum()
            excess = np.maximum(LOWER[:3]-state[:3], 0.) + np.maximum(state[:3]-UPPER[:3], 0.)
            loss += .5*np.square(excess/.30).sum() + .5*(min(0., finish[2])/.28)**2
            if normal:
                passage = passage_residual(np.vstack((state[:3], path, finish)), side)
                loss += .5*np.square(passage).sum()
            if end is not None:
                vend = state[3:]/(1+b*dur) + [0., 0., -GRAVITY*(dur+.5*b*dur**2)/(1+b*dur)]
                loss += terminal_cost(end, np.r_[finish, vend])
            if loss < best[0]:
                best = (float(loss), np.clip(state, LOWER+1e-6, UPPER-1e-6))
        return best

    def proposals(self, fixed):
        n = len(self.hits)
        if not len(self.t) or not n:
            return []
        completed = []
        for e, end in enumerate(self.ends):
            horizon = self.t[-1] if end["time_s"] is None else end["time_s"]
            allowed = np.flatnonzero(self.hits < horizon-1e-7)
            if fixed:
                if len(allowed) == n:
                    path = tuple(range(n))
                    cost = sum(self.edge(i, j)[0] for i, j in zip(path, path[1:]))
                    completed.append((cost+self.edge(path[-1], None, e)[0]+self.background(end), path, e))
                continue
            paths = []
            for i in allowed:
                opts = [(self.static(0, np.searchsorted(self.t, self.hits[i])), ())]
                for j in range(i-1, -1, -1):
                    duration = self.hits[i]-self.hits[j]
                    if duration > self.s.max_edge_s and j < i-1:
                        break
                    if duration < self.s.min_separation_s:
                        continue
                    edge = self.edge(j, i)[0] + self.same_side(j, i)
                    opts.extend((cost+edge, prefix) for cost, prefix in paths[j])
                opts.sort(key=lambda x: x[0])
                paths.append([(cost+self.event_cost(i), prefix+(int(i),)) for cost, prefix in opts[:self.s.beam]])
                if horizon-self.hits[i] <= self.s.max_edge_s or i == allowed[-1]:
                    tail = self.edge(i, None, e)[0] + self.background(end)
                    completed.extend((cost+tail, prefix, e) for cost, prefix in paths[-1])
        return sorted(completed, key=lambda x: x[0])
