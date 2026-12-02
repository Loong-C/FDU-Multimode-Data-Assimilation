"""Optional compiled batch kernel with the same public functions as bvp_flight.

This backend is opt-in and is not imported by the frozen default estimator.
"""
import ctypes
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from .bvp_flight import interpolate, refine_native
from .flight import GRAVITY


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).with_name("bvp_native.cpp")
BUILD = ROOT/"artifacts/depth9-native"


def prepare():
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("Optional native BVP backend requires a local g++ compiler")
    BUILD.mkdir(parents=True, exist_ok=True)
    digest = sha256(SOURCE.read_bytes()).hexdigest()[:16]
    suffix = ".dll" if sys.platform == "win32" else ".so"
    output = BUILD/("bvp-"+digest+suffix)
    flags = ["-std=c++17", "-O3", "-shared", "-fno-fast-math", "-ffp-contract=off"]
    flags += ["-static-libgcc", "-static-libstdc++"] if sys.platform == "win32" else ["-fPIC"]
    command = [compiler, *flags, str(SOURCE), "-o", str(output)]
    if not output.exists():
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    return output, command


@lru_cache(maxsize=1)
def library():
    path, _ = prepare()
    lib = ctypes.CDLL(str(path))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.bvp_integrate.argtypes = [array, array, array, ctypes.c_int, ctypes.c_int, array]
    lib.bvp_integrate.restype = ctypes.c_int
    return lib


def integrate(velocity, duration, drag, steps=64):
    velocity = np.ascontiguousarray(velocity, dtype=np.float64)
    duration = np.ascontiguousarray(np.broadcast_to(duration, (len(velocity),)), dtype=np.float64)
    drag = np.ascontiguousarray(np.broadcast_to(drag, (len(velocity),)), dtype=np.float64)
    if velocity.ndim != 2 or velocity.shape[1] != 3 or len(velocity) == 0:
        raise ValueError("Expected a nonempty array of three-component velocities")
    if not (np.isfinite(velocity).all() and np.isfinite(duration).all() and np.isfinite(drag).all()) or np.any(duration <= 0) or np.any(drag < 0):
        raise ValueError("Finite velocities, positive durations and nonnegative drag are required")
    required = int(np.ceil(np.max(2*drag*np.linalg.norm(velocity, axis=1)*duration)/1.4))
    count = max(steps, required)
    grid = np.empty((count+1, len(velocity), 6))
    if library().bvp_integrate(velocity, duration, drag, len(velocity), count, grid):
        raise RuntimeError("Native batch integration failed")
    return grid


def solve(displacement, duration, drag, guess=None, steps=64):
    """Same Newton and clipping schedule as the frozen NumPy implementation."""
    target = np.asarray(displacement, dtype=float)
    n = len(target)
    duration = np.asarray(duration, dtype=float)
    drag = np.broadcast_to(drag, (n,))
    if np.any(duration <= 0):
        raise ValueError("Ordered distinct BVP endpoints are required")
    velocity = (target/duration[:, None]+np.array([0., 0., .5*GRAVITY])*duration[:, None]
                if guess is None else np.array(guess, copy=True))
    velocity = np.clip(velocity, -130., 130.)
    for iteration in range(14):
        perturbation = 2e-5*np.maximum(1., abs(velocity))
        variants = np.broadcast_to(velocity, (4, n, 3)).copy()
        for axis in range(3):
            variants[axis+1, :, axis] += perturbation[:, axis]
        grids = integrate(variants.reshape(-1, 3), np.tile(duration, 4), np.tile(drag, 4), steps)
        end = grids[-1, :n, :3]
        jac = np.stack([(grids[-1, (axis+1)*n:(axis+2)*n, :3]-end)/perturbation[:, axis, None]
                        for axis in range(3)], axis=-1)
        error = end-target
        converged = np.max(abs(error), axis=1) < 3e-14
        if converged.all():
            break
        correction = np.linalg.solve(jac, error[..., None])[..., 0]
        factor = np.maximum(1., np.linalg.norm(correction, axis=1)/50.)
        next_velocity = np.clip(velocity-correction/factor[:, None], -130., 130.)
        next_velocity[converged] = velocity[converged]
        if np.max(abs(next_velocity-velocity)) < 1e-12:
            break
        velocity = next_velocity
    else:
        grids = integrate(velocity, duration, drag, steps)
        return velocity, grids, grids[-1, :, :3]-target, iteration+1
    return velocity, grids[:, :n], error, iteration+1
