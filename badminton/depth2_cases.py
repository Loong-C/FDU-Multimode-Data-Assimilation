"""Synthetic validation cases with private truth and an observation-only estimator interface."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from .camera import Camera
from .court import net_height
from .flight import GRAVITY, DEFAULT_DRAG
from .observations import ContactWindow
from .rally import RallyObservations


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("exact_clean", "manual_clean", "occlusion", "coherent_bias",
             "drag_mismatch", "camera_bias", "combined")


@dataclass
class ValidationCase:
    camera: Camera
    observations: RallyObservations
    fit_mask: np.ndarray
    score_time: np.ndarray
    true_states: np.ndarray
    true_contact_times: np.ndarray
    true_launches: np.ndarray
    true_drag: np.ndarray
    true_camera: Camera
    owner: np.ndarray
    seed: int
    scenario: str


def reference_motion(initial, duration, drag):
    def rhs(time, state):
        velocity = state[3:]
        acceleration = -drag * np.linalg.norm(velocity) * velocity
        acceleration[2] -= GRAVITY
        return np.r_[velocity, acceleration]
    solution = solve_ivp(rhs, (0., duration), initial, method="DOP853",
                         rtol=2e-10, atol=1e-11, dense_output=True)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.sol


def create_case(seed, scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Unknown validation scenario")
    generators = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    geometry, pixel, player, clock, stress = generators
    contacts = np.array([[-4.8,-.6,2.15], [4.2,.6,2.63], [-2.5,-.4,1.42], [4.2,.4,2.15]])
    contacts += geometry.uniform(-1.,1.,contacts.shape) * [.3,.35,.15]
    durations = np.array([1.20,.36,1.04]) * geometry.uniform(.94,1.06,3)
    clock_true = np.r_[0., np.cumsum(durations)]
    times = np.arange(1, int(np.floor(clock_true[-1]*25))+1) / 25
    owner = np.searchsorted(clock_true[1:-1], times, side="right")
    true_drag = np.full(3, DEFAULT_DRAG)
    # Draw the same perturbations regardless of which single-factor arm is selected.
    drag_offsets = stress.uniform(-.15,.15,3)
    focal_offset = stress.choice([-1.,1.])*.005
    bias = stress.choice([-1.,1.],2) * stress.uniform([4.,7.], [8.,13.])
    if scenario in ("drag_mismatch","combined"):
        true_drag *= 1+drag_offsets
    truth = np.empty((len(times),6))
    launches = []
    for j,(position,target,dt,k) in enumerate(zip(contacts,contacts[1:],durations,true_drag)):
        def miss(velocity):
            return reference_motion(np.r_[position,velocity],dt,k)(dt)[:3]-target
        guess = (target-position)/dt + [0.,0.,GRAVITY*dt/2]
        solution = root(miss,guess)
        if not solution.success or np.linalg.norm(solution.fun)>1e-6:
            raise RuntimeError("Truth shooting failed")
        state = np.r_[position,solution.x]
        launches.append(state)
        trajectory = reference_motion(state,dt,k)
        grid = trajectory(np.linspace(0,dt,301))[:3].T
        # Validate the generator's intended ordinary returns before any model fitting.
        if np.min(grid[:,2])<0:
            raise RuntimeError("Generated trajectory crossed ground")
        if grid[0,0]>grid[-1,0]:
            grid=grid[::-1]
        y = np.interp(0.,grid[:,0],grid[:,1])
        z = np.interp(0.,grid[:,0],grid[:,2])
        if j<2 and (not grid[0,0]<0<grid[-1,0] or z<net_height(y)):
            raise RuntimeError("Generated normal return violates net geometry")
        take=owner==j
        truth[take]=trajectory(times[take]-clock_true[j]).T
    true_camera = Camera.from_dict(json.loads((ROOT/"results/stage3/camera.json").read_text()))
    camera = true_camera
    if scenario in ("camera_bias","combined"):
        camera = Camera(camera.image_size,camera.focal_px*(1+focal_offset),camera.R,camera.t,camera.k1)
    sigma = np.full(len(times),2.5)
    if seed%2:
        sigma[owner!=1]=.8
    observed = true_camera.project(truth[:,:3]) + sigma[:,None]*pixel.normal(size=(len(times),2))
    hold = np.arange(1,len(times)+1)%5==0
    train = ~hold & (np.min(abs(times[:,None]-clock_true[None,1:-1]),axis=1)>.026)
    visible = np.all((observed>=0)&(observed<true_camera.image_size),axis=1)
    train &= visible
    if scenario in ("occlusion","combined"):
        # Fixed acquisition loss across part of the rapid middle shot.
        hidden = (times>clock_true[1]+.06)&(times<clock_true[1]+.19)
        train &= ~hidden
    if scenario in ("coherent_bias","combined"):
        observed[train & (owner==1)]+=bias
    # Feet include physical reach offset plus projection bias caused by jumping.
    feet=[]
    for contact in contacts[:3]:
        orientation = player.uniform(-np.pi,np.pi)
        reach = player.uniform(.25,1.1)*np.array([np.cos(orientation),np.sin(orientation)])
        jump = player.uniform(.12,.32) if player.random()<.35 else 0.
        foot = np.r_[contact[:2]-reach,jump]
        uv = true_camera.project(foot)+player.normal(0.,3.,2)
        centre,ray=camera.rays(uv)
        feet.append((centre-centre[2]/ray[2]*ray)[:2])
    nominal = clock_true[:3].copy()
    shift = clock.uniform(-.025,.025,2)
    if scenario!="exact_clean":
        nominal[1:]+=shift
    windows = []
    for j,time in enumerate(nominal):
        radius = .025 if j and scenario!="exact_clean" else 0.
        windows.append(ContactWindow(time,time-radius,time+radius,"simulated manual window"))
    observations=RallyObservations(times,observed,windows,source="simulation observations",
                                  feet_xy_m=np.asarray(feet),covariance_px2=sigma[:,None,None]**2*np.eye(2))
    return ValidationCase(camera,observations,train,times,truth,clock_true[:3],
                          np.asarray(launches),true_drag,true_camera,owner,seed,scenario)
