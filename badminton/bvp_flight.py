"""Batched endpoint shooting for fixed quadratic drag, with native-ODE refinement."""
import numpy as np

from .flight import GRAVITY
from .posterior import flight_states


def integrate(velocity, duration, drag, steps=64):
    velocity = np.asarray(velocity, dtype=float)
    duration = np.broadcast_to(duration, (len(velocity),))
    drag = np.broadcast_to(drag, (len(velocity),))
    # Preserve RK4 stability even for clipped, infeasible optimizer trial nodes.
    required = int(np.ceil(np.max(2*drag*np.linalg.norm(velocity, axis=1)*duration)/1.4))
    count = max(steps, required)
    dt = duration[:, None]/count
    state = np.column_stack((np.zeros_like(velocity), velocity))
    grid = np.empty((count+1, len(velocity), 6))
    grid[0] = state
    def rhs(value):
        v = value[:, 3:]
        acceleration = -drag[:, None]*np.linalg.norm(v, axis=1)[:, None]*v
        acceleration[:, 2] -= GRAVITY
        return np.column_stack((v, acceleration))
    for i in range(count):
        a = rhs(state)
        b = rhs(state+.5*dt*a)
        c = rhs(state+.5*dt*b)
        d = rhs(state+dt*c)
        state = state+dt*(a+2*b+2*c+d)/6
        grid[i+1] = state
    return grid


def solve(displacement, duration, drag, guess=None, steps=64):
    """Shoot all segments and their three velocity perturbations together.

    Infeasible trial endpoints retain an explicit endpoint mismatch for the
    caller to penalize. They are never silently published as continuous paths.
    """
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
        # A limited step prevents extreme targets from destabilizing the next
        # integration. It does not change converged interior endpoint solutions.
        factor = np.maximum(1., np.linalg.norm(correction, axis=1)/50.)
        next_velocity = np.clip(velocity-correction/factor[:, None], -130., 130.)
        next_velocity[converged] = velocity[converged]
        if np.max(abs(next_velocity-velocity)) < 1e-12:
            break
        velocity = next_velocity
    else:
        grids = integrate(velocity, duration, drag, steps)
        end = grids[-1, :, :3]
        error = end-target
        return velocity, grids, error, iteration+1
    # grids contain all four batches; only the unperturbed trajectory is needed.
    return velocity, grids[:, :n], error, iteration+1


def interpolate(grid, segment, fractions, duration):
    """Cubic Hermite positions on each segment's normalized time grid."""
    count = len(grid)-1
    s = np.asarray(fractions)*count
    left = np.clip(np.floor(s).astype(int), 0, count-1)
    f = s-left
    a, b = grid[left, segment], grid[left+1, segment]
    dt = np.asarray(duration)[segment]/count
    f2, f3 = f*f, f*f*f
    return ((2*f3-3*f2+1)[:, None]*a[:, :3]+(f3-2*f2+f)[:, None]*dt[:, None]*a[:, 3:]
            +(-2*f3+3*f2)[:, None]*b[:, :3]+(f3-f2)[:, None]*dt[:, None]*b[:, 3:])


def refine_native(nodes, clocks, velocity, drag, iterations=3):
    """Refine each shooting velocity against the frozen LSODA flight_states API."""
    result = np.array(velocity, copy=True)
    errors = []
    for j, dt in enumerate(np.diff(clocks)):
        delta = nodes[j+1]-nodes[j]
        for _ in range(iterations):
            end = flight_states(np.r_[np.zeros(3), result[j]], [dt], drag[j])[0, :3]
            error = end-delta
            if np.max(abs(error)) < 2e-12:
                break
            jac = np.empty((3, 3))
            for axis in range(3):
                step = 2e-5*max(1., abs(result[j, axis]))
                moved = result[j].copy()
                moved[axis] += step
                jac[:, axis] = (flight_states(np.r_[np.zeros(3), moved], [dt], drag[j])[0, :3]-end)/step
            result[j] -= np.linalg.solve(jac, error)
        final = flight_states(np.r_[np.zeros(3), result[j]], [dt], drag[j])[0, :3]-delta
        errors.append(float(np.linalg.norm(final)))
    return result, errors
