"""Joint single-camera inference for a rally with continuous positions at racket contacts.

Times and contact candidates use one clock in seconds. Every hit starts a flight.
The state contains the first position, the outgoing velocity of each flight,
optional contact-time offsets and optional log drag. Subsequent positions come
directly from integrating the preceding flight. A camera, global frame mask
and terminal evidence are supplied separately from evaluation observations.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .court import DOUBLES_HALF_WIDTH, NET_DEPTH, net_height
from .crossing import rally_passage
from .flight import DEFAULT_DRAG, GRAVITY
from .inverse import LOWER, PRIOR_MEAN, PRIOR_STD, UPPER
from .observations import ContactWindow, FOOT_SD, PIXEL_SD, StrokeObservations
from .posterior import fit_map, flight_states, landing_event, pixel_whitener, soft_l1_residual


@dataclass(frozen=True)
class TerminalEvent:
    """Terminal observation on the video clock. Unknown or censored is not a collision."""
    kind: str
    time_s: float | None
    source: str
    sigma_s: float = .04

    def __post_init__(self):
        if self.kind not in {"unknown", "ground", "net", "collision", "out_of_view", "interruption"}:
            raise ValueError(f"Unknown terminal event kind {self.kind}")
        if not self.source or not (np.isfinite(self.sigma_s) and self.sigma_s > 0):
            raise ValueError("Terminal evidence needs a source and positive time error")
        if self.time_s is None and self.kind != "unknown":
            raise ValueError("A terminal observation needs a timestamp")
        if self.time_s is not None and not np.isfinite(self.time_s):
            raise ValueError("Invalid terminal time")


@dataclass(frozen=True)
class AudioTime:
    """Soft evidence of one matched transient after clock and propagation calibration.

    confidence is the probability that this transient came from the specified
    racket event. The remaining probability is a uniform background over its
    candidate interval. sigma_s includes synchronization and propagation errors.
    """
    contact_index: int
    time_s: float
    sigma_s: float
    confidence: float
    source: str

    def __post_init__(self):
        if (not isinstance(self.contact_index, (int, np.integer)) or self.contact_index < 0
                or not np.isfinite([self.time_s, self.sigma_s, self.confidence]).all()
                or self.sigma_s <= 0 or not 0 <= self.confidence <= 1 or not self.source):
            raise ValueError("Invalid audio time evidence")


@dataclass
class RallyObservations:
    times_s: np.ndarray
    uv: np.ndarray
    contacts: list
    source: str = field(kw_only=True)
    feet_xy_m: np.ndarray | None = field(default=None, kw_only=True)
    covariance_px2: np.ndarray | None = field(default=None, kw_only=True)
    terminal: TerminalEvent | None = field(default=None, kw_only=True)
    audio: tuple = field(default=(), kw_only=True)

    def __post_init__(self):
        self.contacts = tuple(self.contacts)
        if (not self.contacts or not all(isinstance(x, ContactWindow) for x in self.contacts)
                or np.any(np.diff([w.time_s for w in self.contacts]) <= 0)):
            raise ValueError("Supply distinct ordered racket-contact candidates")
        frames = StrokeObservations(self.times_s, self.uv, self.contacts[0], source=self.source,
                                    covariance_px2=self.covariance_px2)
        self.times_s, self.uv, self.covariance_px2 = frames.times_s, frames.uv, frames.covariance_px2
        self.feet_xy_m = (np.full((len(self.contacts), 2), np.nan) if self.feet_xy_m is None
                          else np.asarray(self.feet_xy_m, dtype=float))
        if (self.feet_xy_m.shape != (len(self.contacts), 2) or
                not (np.isfinite(self.feet_xy_m).all(axis=1) | np.isnan(self.feet_xy_m).all(axis=1)).all()):
            raise ValueError("Each contact needs a finite floor proxy or a pair of NaNs")
        if self.terminal and self.terminal.time_s is not None and self.terminal.time_s <= self.contacts[-1].time_s:
            raise ValueError("A terminal event must follow the final racket event")
        if any(a.contact_index >= len(self.contacts) for a in self.audio):
            raise ValueError("Audio candidate points to an unknown contact")


@dataclass
class RallyFit:
    contact_times_s: np.ndarray
    launches: np.ndarray
    k: np.ndarray
    segment_status: list
    fit_mask: np.ndarray
    success: bool
    cost: float
    nfev: int
    contact_position_sd_m: np.ndarray
    contact_time_sd_s: np.ndarray
    terminal_kind: str
    terminal_time_s: float | None
    optimizer_message: str
    candidate_contacts: tuple
    terminal_observation: TerminalEvent | None
    segment_audit: list
    contact_ray_sd_m: np.ndarray | None = None

    def predict(self, times_s, *, include_unreliable=False):
        """Return one position or NaNs and a status for every original query timestamp."""
        t = np.asarray(times_s, dtype=float)
        if t.ndim != 1 or not np.isfinite(t).all():
            raise ValueError("Prediction timestamps must be a finite vector")
        owner = np.searchsorted(self.contact_times_s, t, side="right")-1
        xyz = np.full((len(t), 3), np.nan)
        status = np.full(len(t), "before_first_contact", dtype=object)
        for j, start in enumerate(self.contact_times_s):
            use = owner == j
            status[use] = self.segment_status[j]
            if j == len(self.k)-1 and self.terminal_time_s is not None:
                after = use & (t > self.terminal_time_s + 1e-8)
                kind = self.terminal_kind
                status[after] = kind if kind in {"out_of_view", "interruption"} else "after_" + kind
                use &= ~after
            if use.any() and (self.segment_status[j] == "ok" or include_unreliable):
                xyz[use] = flight_states(self.launches[j], t[use]-start, self.k[j])[:, :3]
        return xyz, status


def _initial_states(camera, obs, used, end, k):
    n = len(obs.contacts)
    states = []
    for j, contact in enumerate(obs.contacts):
        following = obs.contacts[j+1] if j+1 < n else None
        start = contact.time_s
        stop = following.time_s if following is not None else max(end, start+.04)
        feet = [None if not np.isfinite(x).all() else x for x in obs.feet_xy_m]
        receiver = feet[j+1] if following is not None else None
        segment = StrokeObservations(obs.times_s, obs.uv, contact, following, source=obs.source,
                                     covariance_px2=obs.covariance_px2)
        try:
            local = segment.fit_model(camera, used, player=feet[j], receiver=receiver, fixed_k=k)
            state = fit_map(local, max_nfev=160).x
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            # Missing flights initialize from independent foot proxies, or the
            # first training ray intersecting a nominal 1.7 m height plane.
            xy = feet[j]
            here = used & (obs.times_s >= start) & (obs.times_s < stop)
            if xy is None and here.any():
                origin, ray = camera.rays(obs.uv[here][0])
                if abs(ray[2]) > 1e-8:
                    distance = (1.7-origin[2])/ray[2]
                    if distance > 0:
                        xy = np.clip((origin+distance*ray)[:2], LOWER[:2], UPPER[:2])
            if xy is None:
                xy = np.zeros(2)
            target = receiver if receiver is not None else -np.asarray(xy)
            h = max(stop-start, .04)
            state = np.r_[xy, 1.7, (target-xy)/h, .5*GRAVITY*h]
        states.append(np.asarray(state))
    states = np.array(states)
    # Initialize continuity without accumulating independent segment endpoint
    # errors. Each local shooting solve moves only its own outgoing velocity.
    for j in range(n-1):
        duration = obs.contacts[j+1].time_s-obs.contacts[j].time_s
        target = states[j+1,:3] - states[j,:3]
        def miss(v):
            return flight_states(np.r_[np.zeros(3), v], [duration], k)[0,:3] - target
        init = np.clip(states[j,3:], LOWER[3:]+1e-5, UPPER[3:]-1e-5)
        states[j,3:] = least_squares(miss, init, bounds=(LOWER[3:],UPPER[3:]), max_nfev=30).x
    return states


class _RallyProblem:
    def __init__(self, camera, obs, mask, estimate_times, drag, fixed_k, use_terminal, robust, warm_start,
                 confirmed_crossings=(), contact_evidence=None):
        self.camera, self.obs, self.robust, self.fixed_k = camera, obs, robust, fixed_k
        self.contact_evidence = contact_evidence
        self.n = len(obs.contacts)
        self.nominal = np.array([w.time_s for w in obs.contacts], dtype=float)
        left = np.array([w.earliest_s for w in obs.contacts], dtype=float)
        right = np.array([w.latest_s for w in obs.contacts], dtype=float)
        # Intersect overlapping candidate windows with their temporal Voronoi
        # cells. This keeps every allowed parameter vector ordered.
        mid = .5*(self.nominal[1:]+self.nominal[:-1])
        left[1:] = np.maximum(left[1:], np.nextafter(mid, np.inf))
        right[:-1] = np.minimum(right[:-1], np.nextafter(mid, -np.inf))
        self.terminal = obs.terminal if use_terminal else None
        self.use_terminal = use_terminal
        if self.terminal and self.terminal.time_s is not None:
            right[-1] = min(right[-1], np.nextafter(self.terminal.time_s, -np.inf))
        self.time_sd = np.maximum((right-left)/np.sqrt(12.), 1e-6)
        self.vary = np.flatnonzero((right-left > 1e-9) & estimate_times)
        self.drag = drag
        width = 0 if drag == "fixed" else 1 if drag == "shared" else self.n
        self.tv = 3+3*self.n
        self.kv = self.tv+len(self.vary)
        self.d = self.kv+width
        used = mask & np.isfinite(obs.uv).all(axis=1)
        # The unknown incoming trajectory before the first identified hit
        # cannot explain these frames. Interior boundaries use both segments.
        used &= obs.times_s >= obs.contacts[0].latest_s
        if self.terminal and self.terminal.time_s is not None and self.terminal.kind != "unknown":
            used &= obs.times_s <= self.terminal.time_s
        if not used.any():
            raise ValueError("No observed training pixels in the modeled rally")
        self.fit_mask = used
        self.t, self.uv = obs.times_s[used], obs.uv[used]
        self.whitener = pixel_whitener(obs.uv, used, sigma_px=PIXEL_SD, R=obs.covariance_px2)
        self.end = max(self.t[-1], self.nominal[-1])
        if self.terminal and self.terminal.kind in {"ground", "net", "collision"}:
            self.end = self.terminal.time_s
        if warm_start is None:
            starts = _initial_states(camera, obs, used, self.end, fixed_k)
            offsets = np.zeros(len(self.vary))
            initial_logk = np.full(width, np.log(fixed_k)) if width else []
        else:
            starts = warm_start.launches
            if starts.shape != (self.n,6):
                raise ValueError("Warm start has a different number of contacts")
            offsets = warm_start.contact_times_s[self.vary] - self.nominal[self.vary]
            initial_logk = np.log(warm_start.k) if width == self.n else [np.log(warm_start.k).mean()] if width else []
        self.low = np.r_[LOWER[:3], np.tile(LOWER[3:],self.n), (left-self.nominal)[self.vary],
                         np.full(width, np.log(fixed_k)-6*.35) if width else []]
        self.high = np.r_[UPPER[:3], np.tile(UPPER[3:],self.n), (right-self.nominal)[self.vary],
                          np.full(width, np.log(fixed_k)+6*.35) if width else []]
        self.x0 = np.clip(np.r_[starts[0,:3], starts[:,3:].ravel(), offsets, initial_logk], self.low, self.high)
        self.scale = np.r_[PRIOR_STD[:3], np.tile(PRIOR_STD[3:],self.n), self.time_sd[self.vary],
                           np.full(width,.35)]
        self.tau_jac = np.zeros((self.n,self.d))
        self.tau_jac[self.vary, self.tv+np.arange(len(self.vary))] = 1.
        self.passages = {}
        for j in confirmed_crossings:
            if (isinstance(j, (bool, np.bool_)) or not isinstance(j, (int, np.integer))
                    or not 0 <= j < self.n-1 or j in self.passages):
                raise ValueError("Each confirmed crossing needs a distinct zero-based stroke with a next contact")
            foot = obs.feet_xy_m[[j, j+1], 0]
            side = np.sign(foot[0]-foot[1]) if np.isfinite(foot).all() else 0.
            # A fixed number of subdivisions keeps the evidence differentiable
            # in the contact clock, at most 1/240 s apart throughout its support.
            subdivisions = max(1, int(np.ceil(240*(right[j+1]-left[j]))))
            self.passages[j] = (np.linspace(0., 1., subdivisions+1), side)

    def unpack(self, x):
        tau = self.nominal.copy()
        tau[self.vary] += x[self.tv:self.kv]
        k = np.full(self.n,self.fixed_k) if self.drag == "fixed" else np.broadcast_to(np.exp(x[self.kv:]), self.n)
        return tau, x[3:self.tv].reshape(-1,3), k

    def _project(self, world):
        cam = self.camera
        q = world @ cam.R.T + cam.t
        depth = np.maximum(q[:,2], 1e-5)
        normalized = q[:,:2]/depth[:,None]
        uv_j = np.broadcast_to(cam.R[:2], (len(q),2,3)).copy()
        uv_j -= normalized[:,:,None]*cam.R[2] * (q[:,2] > 1e-5)[:,None,None]
        uv_j /= depth[:,None,None]
        radial = cam.k1*(normalized**2).sum(axis=1)
        if cam.k1:
            distortion = (1+radial)[:,None,None]*np.eye(2) + 2*cam.k1*normalized[:,:,None]*normalized[:,None,:]
            uv_j = distortion @ uv_j
        projected = cam.K[:2,2] + cam.focal_px*normalized*(1+radial)[:,None]
        return projected, cam.focal_px*uv_j, q[:,2]

    def evaluate(self, x, derivative):
        tau, velocity, drag = self.unpack(x)
        owner = np.searchsorted(tau, self.t, side="right")-1
        p = x[:3].copy()
        jp = np.zeros((3,self.d))
        jp[:,:3] = np.eye(3)
        world = np.empty((len(owner),3))
        jw = np.zeros((len(owner),3,self.d)) if derivative else None
        contacts, jcontacts = [], []
        for j in range(self.n):
            contacts.append(p)
            if derivative:
                jcontacts.append(jp)
            take = np.flatnonzero(owner == j)
            end = tau[j+1] if j+1 < self.n else max(self.end,tau[j])
            query = np.r_[self.t[take]-tau[j], end-tau[j]]
            initial = np.r_[np.zeros(3), velocity[j]]
            state = flight_states(initial, query, drag[j])
            points = state[:,:3]+p
            world[take] = points[:-1]
            if derivative:
                # Only three local velocity directions and one log-drag
                # sensitivity require ODE solves. Transport earlier derivatives
                # by translation and differentiate elapsed time with the ODE velocity.
                local = np.broadcast_to(jp,(len(query),3,self.d)).copy()
                for axis in range(3):
                    moved = initial.copy()
                    step = 2e-5*max(1.,abs(initial[3+axis]))
                    moved[3+axis] += step
                    local[:,:,3+3*j+axis] += (flight_states(moved,query,drag[j])[:,:3]-state[:,:3])/step
                if self.drag != "fixed":
                    step = 2e-5
                    col = self.kv + (j if self.drag == "per_stroke" else 0)
                    shifted = flight_states(initial,query,drag[j]*np.exp(step))
                    local[:,:,col] += (shifted[:,:3]-state[:,:3])/step
                local -= state[:,3:,None]*self.tau_jac[j]
                if j+1 < self.n:
                    local[-1] += state[-1,3:,None]*self.tau_jac[j+1]
                elif self.end < tau[j]:
                    local[-1] += state[-1,3:,None]*self.tau_jac[j]
                jw[take], jp = local[:-1], local[-1].copy()
            p = points[-1]
        contacts = np.asarray(contacts)
        jc = np.asarray(jcontacts) if derivative else None
        parts, gradients = [], []
        def add(value, grad=None):
            parts.append(np.asarray(value).ravel())
            if derivative:
                gradients.append(np.asarray(grad).reshape(-1,self.d))
        projected, proj_j, depth = self._project(world)
        pixel = np.einsum("nij,nj->ni", self.whitener, projected-self.uv)
        weight = np.ones_like(pixel)
        if self.robust:
            pixel, weight = soft_l1_residual(pixel, 2., derivative=True)
        add(pixel, weight[:,:,None]*(self.whitener @ proj_j @ jw) if derivative else None)
        add(np.minimum(depth-1e-5,0.)/.01,
            (depth<=1e-5)[:,None]*(self.camera.R[2] @ jw)/.01 if derivative else None)
        add((contacts-PRIOR_MEAN[:3])/PRIOR_STD[:3], jc/PRIOR_STD[None,:3,None] if derivative else None)
        add(velocity/PRIOR_STD[3:], np.eye(self.d)[3:self.tv]/np.tile(PRIOR_STD[3:],self.n)[:,None] if derivative else None)
        feet = np.isfinite(self.obs.feet_xy_m).all(axis=1)
        add((contacts[feet,:2]-self.obs.feet_xy_m[feet])/FOOT_SD, jc[feet,:2]/FOOT_SD if derivative else None)
        if self.contact_evidence is not None:
            indices, residuals, gradients_xyz = self.contact_evidence(contacts)
            add(residuals, np.einsum("ni,nij->nj", gradients_xyz, jc[indices]) if derivative else None)
        # Eliminated contact positions retain the single-shot support. These
        # one-sided numerical barriers are followed by an explicit physical audit.
        for delta, low in ((contacts-LOWER[:3],True),(contacts-UPPER[:3],False)):
            active = delta < 0 if low else delta > 0
            add(np.where(active,delta,0.)/.005, jc*active[:,:,None]/.005 if derivative else None)
        ground = self.terminal and self.terminal.kind == "ground"
        if not ground:
            add(min(p[2],0.)/.005, jp[2]*(p[2]<0.)/.005 if derivative else None)
        if self.terminal and self.terminal.kind == "net":
            add(p[0]/.15, jp[0]/.15 if derivative else None)
        if ground:
            th = np.r_[contacts[-1],velocity[-1]]
            th[2] = max(th[2], 0.)
            duration = landing_event(th,drag[-1])[0]
            slope = None
            if derivative:
                at = flight_states(th,[duration],drag[-1])[0]
                z_j = jc[-1,2].copy()
                for a in range(3):
                    moved = th.copy()
                    step = 2e-5*max(1.,abs(th[a+3]))
                    moved[a+3] += step
                    z_j[self.tv-3+a] += (flight_states(moved,[duration],drag[-1])[0,2]-at[2])/step
                if self.drag != "fixed":
                    moved = flight_states(th,[duration],drag[-1]*np.exp(2e-5))
                    z_j[-1] += (moved[0,2]-at[2])/2e-5
                slope = (self.tau_jac[-1] - z_j/min(at[5],-1e-3))/self.terminal.sigma_s
            add((tau[-1]+duration-self.terminal.time_s)/self.terminal.sigma_s,slope)
        add((tau[self.vary]-self.nominal[self.vary])/self.time_sd[self.vary],
            self.tau_jac[self.vary]/self.time_sd[self.vary,None] if derivative else None)
        if self.drag != "fixed":
            add((x[self.kv:]-np.log(self.fixed_k))/.35, np.eye(self.d)[self.kv:]/.35 if derivative else None)
        for j, (fractions, side) in self.passages.items():
            state = np.r_[contacts[j], velocity[j], np.log(drag[j]), tau[j+1]-tau[j]]
            residual, local_jac = rally_passage(state, fractions, side, derivative)
            grad = None
            if derivative:
                grad = local_jac[:, :3] @ jc[j]
                grad[:, 3+3*j:6+3*j] += local_jac[:, 3:6]
                grad += local_jac[:, 7, None]*(self.tau_jac[j+1]-self.tau_jac[j])
                if self.drag != "fixed":
                    col = self.kv + (j if self.drag == "per_stroke" else 0)
                    grad[:, col] += local_jac[:, 6]
            add(residual, grad)
        for audio in self.obs.audio:
            j = audio.contact_index
            e = (tau[j]-audio.time_s)/audio.sigma_s
            width = max(self.obs.contacts[j].latest_s-self.obs.contacts[j].earliest_s, audio.sigma_s)
            peak = audio.confidence/(np.sqrt(2*np.pi)*audio.sigma_s)
            background = (1-audio.confidence)/width
            if background == 0:
                z, dz = e, 1./audio.sigma_s
            else:
                signal = peak*np.exp(-.5*e**2)
                logratio = np.log1p(peak*(-np.expm1(-.5*e**2))/(background+signal))
                z = np.sign(e)*np.sqrt(2.*logratio)
                dz = ((signal/(background+signal))*e/z if z else np.sqrt(peak/(peak+background)))/audio.sigma_s
            add(z, dz*self.tau_jac[j] if derivative else None)
        return np.concatenate(parts), np.vstack(gradients) if derivative else None, contacts, jc


def fit_rally(camera, obs, fit_mask, *, estimate_times=True, drag="fixed", fixed_k=DEFAULT_DRAG,
              use_terminal=True, robust=True, max_nfev=180, warm_start=None, confirmed_crossings=(),
              fixed_start_position=None, contact_evidence=None, constrained_solver=None):
    """Fit all flights jointly. Nonconverged/underobserved segments carry explicit statuses.

    Local SDs use Gauss–Newton curvature conditional on event identities, camera
    and the chosen terminal hypothesis. A fixed event time has conditional SD 0.
    confirmed_crossings contains zero-based nonterminal stroke indices with
    independently established ordinary passages between the posts. Empty by
    default. These soft conditions are evidence only for the designated strokes.
    Optional contact_evidence(positions) returns contact indices, standardized
    scalar residuals, and their local position derivatives in inverse metres.
    A constrained_solver may solve the full problem subject to extra conditions.
    """
    mask = np.asarray(fit_mask)
    if mask.shape != obs.times_s.shape or mask.dtype != bool:
        raise ValueError("Schedule one boolean fit decision for each input timestamp")
    if drag not in {"fixed", "shared", "per_stroke"} or not np.isfinite(fixed_k) or fixed_k <= 0:
        raise ValueError("Expected positive baseline drag and fixed/shared/per_stroke mode")
    problem = _RallyProblem(camera,obs,mask,estimate_times,drag,fixed_k,use_terminal,robust,warm_start,
                            confirmed_crossings, contact_evidence)
    # A recovered window can inherit an already estimated 3-D contact exactly.
    # The original unrestricted problem uses the same coordinates and Jacobian.
    nfixed = 0 if fixed_start_position is None else 3
    first = np.asarray([] if nfixed == 0 else fixed_start_position, dtype=float)
    if first.shape != (nfixed,) or not np.isfinite(first).all():
        raise ValueError("A fixed window anchor needs a finite three-dimensional position")
    def full(x):
        return np.r_[first, x] if nfixed else x
    if constrained_solver is None:
        result = least_squares(lambda x: problem.evaluate(full(x),False)[0], problem.x0[nfixed:],
                               jac=lambda x: problem.evaluate(full(x),True)[1][:,nfixed:],
                               bounds=(problem.low[nfixed:],problem.high[nfixed:]),
                               x_scale=problem.scale[nfixed:], ftol=1e-7, xtol=1e-7, gtol=1e-6, max_nfev=max_nfev)
    else:
        if nfixed:
            raise ValueError("Custom constrained solver requires the full parameter vector")
        result = constrained_solver(problem, max_nfev)
    tau, v, k = problem.unpack(full(result.x))
    _, jac, pos, jp = problem.evaluate(full(result.x),True)
    jac, jp = jac[:,nfixed:], jp[:,:,nfixed:]
    launches = np.column_stack((pos,v))
    _, s, vt = np.linalg.svd(jac,full_matrices=False)
    # The unconstrained inverse curvature does not describe a truncated
    # distribution at an active inequality. Do not export that as a local SD.
    if constrained_solver is None and len(s) == problem.d-nfixed and s[-1] > 1e-10*s[0]:
        root_cov = vt.T/s
        contact_root = jp @ root_cov
        sd_pos = np.linalg.norm(contact_root,axis=2)
        rays = pos - camera.center
        rays /= np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),1e-12)
        sd_ray = np.linalg.norm(np.einsum("ni,nij->nj", rays, contact_root),axis=1)
        sd_t = np.linalg.norm(problem.tau_jac[:,nfixed:] @ root_cov,axis=1)
    else:
        sd_pos = np.full_like(pos,np.nan)
        sd_ray = np.full(len(pos),np.nan)
        sd_t = np.full(len(tau),np.nan)
        sd_t[np.setdiff1d(np.arange(len(tau)),problem.vary)] = 0.
    owner = np.searchsorted(tau,problem.t,side="right")-1
    status, audit = [], []
    for j in range(problem.n):
        take = owner == j
        xyz = flight_states(launches[j],problem.t[take]-tau[j],k[j])[:,:3] if take.any() else np.empty((0,3))
        median_error = max_gap = None
        projected = True
        if take.any():
            try:
                uv = camera.project(xyz)
                white = np.einsum("nij,nj->ni",problem.whitener[take],uv-problem.uv[take])
                median_error = float(np.median(np.linalg.norm(white,axis=1)))
            except ValueError:
                projected = False
            max_gap = float(np.max(np.diff(np.r_[tau[j],problem.t[take],
                                tau[j+1] if j+1 < problem.n else max(problem.end,problem.t[take][-1])])))
        endpoint_z = pos[j+1,2] if j+1 < problem.n else None
        if not result.success:
            label = "optimizer_failed"
        elif take.sum() < 3:
            label = "insufficient_observations"
        elif (np.any(pos[j] < LOWER[:3]-.005) or np.any(pos[j] > UPPER[:3]+.005)
              or (endpoint_z is not None and endpoint_z < -.005) or not projected
              or np.min(xyz[:,2]) < -.005):
            label = "infeasible"
        else:
            label = "ok"
        status.append(label)
        audit.append(dict(training_pixels=int(take.sum()), largest_unobserved_gap_s=max_gap,
                          median_whitened_radius=median_error, source=obs.source))
    event = problem.terminal
    kind, end = "unmodeled", None
    if use_terminal:
        kind = event.kind if event else "unknown"
        if kind in {"ground","unknown"} and pos[-1,2] >= 0:
            end = tau[-1]+landing_event(launches[-1],k[-1])[0]
            if kind == "unknown":
                kind = "inferred_ground"
        elif event:
            end = event.time_s
        if kind == "net":
            point = flight_states(launches[-1],[end-tau[-1]],k[-1])[0,:3]
            height = net_height(point[1])
            audit[-1]["net_diagnostics"] = dict(plane_distance_m=float(abs(point[0])),
                inside_mesh_extent_yz=bool(np.isfinite(height) and height-NET_DEPTH <= point[2] <= height),
                inside_posts=bool(abs(point[1]) <= DOUBLES_HALF_WIDTH))
    return RallyFit(tau.copy(),launches,k.copy(),status,problem.fit_mask.copy(),all(s=="ok" for s in status),
                    float(result.cost),result.nfev,sd_pos,sd_t,kind,end,result.message,
                    obs.contacts,problem.terminal,audit,sd_ray)
