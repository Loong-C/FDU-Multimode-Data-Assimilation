"""Articulated monocular landmark likelihood with ambiguous elbow, wrist and racket depths."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc


@dataclass(frozen=True)
class HandLandmarks:
    """Independent image inputs, in native pixels, ordered hitting/other shoulder, elbow, wrist."""
    uv: np.ndarray
    point_sd_px: float
    height_estimate_m: float | None = None
    height_sd_m: float = .09


@lru_cache(maxsize=1)
def _particles():
    return qmc.Sobol(14, scramble=True, seed=33107).random_base2(12)


def _hand(camera, feet, packet):
    """Integrate uncertain standing scale, jump, shoulder depth and both limb depth signs."""
    sample = _particles()
    height = (packet.height_estimate_m or 1.76) + (
        packet.height_sd_m if packet.height_estimate_m is not None else .10)*ndtri(sample[:, 0])
    jump = np.maximum(0.,(sample[:,1]-.65)/.35)*.36
    foot = feet + jump[:,None]*(camera.center[:2]-feet)/camera.center[2]
    pixels = packet.uv[None,:,:] + packet.point_sd_px*ndtri(sample[:, 2:10]).reshape(-1,4,2)
    center, rays = camera.rays(pixels)
    shoulder_guess = np.c_[foot,.82*height+jump]
    nominal = np.einsum("ij,ij->i", shoulder_guess-center,rays[:,0])
    depth = nominal+2.4*(sample[:,10]-.5)
    shoulder = center+depth[:,None]*rays[:,0]
    # Human shoulders may roll during a reach; avoid inferring exact metric
    # range from a fixed image shoulder width or a prescribed horizontal torso.
    other_z = shoulder[:,2]+.055*ndtri(sample[:,11])
    if np.any(abs(rays[:,1,2])<1e-5):
        raise ValueError("Shoulder height intersects a near-horizontal camera ray")
    other = center+((other_z-center[2])/rays[:,1,2])[:,None]*rays[:,1]
    elbow_depth = depth+.88*(sample[:,12]-.5)
    wrist_depth = elbow_depth+.84*(sample[:,13]-.5)
    elbow = center+elbow_depth[:,None]*rays[:,2]
    wrist = center+wrist_depth[:,None]*rays[:,3]
    upper = np.linalg.norm(elbow-shoulder,axis=1)
    fore = np.linalg.norm(wrist-elbow,axis=1)
    errors = np.c_[(.5*(shoulder+other)[:,:2]-foot)/.24,
                   (shoulder[:,2]-.82*height-jump)/.09,
                   (np.linalg.norm(shoulder-other,axis=1)-.22*height)/.065,
                   (upper-.185*height)/.055, (fore-.17*height)/.055]
    logw = -.5*np.sum(errors**2,axis=1)
    weights = np.exp(logw-logsumexp(logw))
    ess = 1./np.sum(weights**2)
    # Stratify along wrist range when compressing the joint posterior.
    order = np.argsort(wrist_depth)
    cumulative = np.cumsum(weights[order])
    selected = order[np.searchsorted(cumulative,(np.arange(192)+.5)/192)]
    ids, frequency = np.unique(selected,return_counts=True)
    arm = (wrist[ids]-elbow[ids])/np.maximum(fore[ids,None],1e-9)
    return wrist[ids], arm, frequency/192, ess


class BodyReach:
    """A metric racket-length shell mixed over joint ranges and a gross-error foot fallback."""
    def __init__(self,camera,feet_xy,packets,*,directional=False,moment=False,wrist_only=False,
                 viewing_sign=None,vector_residual=False):
        self.groups = {}
        self.directional = directional
        self.moment = moment
        self.vector_residual=vector_residual
        if vector_residual and not moment:
            raise ValueError("Coordinate-vector curvature requires a moment-matched body distribution")
        self.diagnostics = {}
        self.gaussian = {}
        for j,(foot,packet) in enumerate(zip(feet_xy,packets)):
            if packet is None or not np.isfinite(foot).all():
                continue
            if wrist_only:
                center,ray=camera.rays(packet.uv[3])
                reference=np.r_[foot,1.7]
                ranges=np.dot(reference-center,ray)+np.linspace(-2.5,2.5,241)
                wrist=center+ranges[:,None]*ray
                prior=-.5*np.sum(((wrist[:,:2]-foot)/.58)**2,axis=1)-.5*((wrist[:,2]-1.65)/.60)**2
                weight=np.exp(prior-logsumexp(prior))
                fore=np.zeros_like(wrist)
                ess=1./(weight@weight)
            else:
                wrist,fore,weight,ess = _hand(camera, foot, packet)
            self.groups[j] = wrist,fore,weight,foot
            self.diagnostics[j] = {"effective_articulated_samples":float(ess)}
            if self.moment:
                # A racket of unknown 3-D orientation has zero mean offset
                # and isotropic covariance E[L²]/3. Moment matching retains
                # both signed depth branches instead of putting all mass on a mode.
                centroid=weight@wrist
                covariance=(wrist-centroid).T@(weight[:,None]*(wrist-centroid))
                covariance+=np.eye(3)*(.61**2+.06**2)/3
                if viewing_sign and j in viewing_sign:
                    sign,accuracy=viewing_sign[j]
                    if sign not in (-1,1) or not .5<=accuracy<=1:
                        raise ValueError("A racket depth sign needs a binary label and a reliability")
                    ray=centroid-camera.center
                    ray/=np.linalg.norm(ray)
                    # Conditional mean for a uniform hemisphere, accounting
                    # for the declared probability that the binary sign is wrong.
                    offset=ray*(sign*(2*accuracy-1)*.61/2)
                    centroid=centroid+offset
                    covariance-=np.outer(offset,offset)
                self.gaussian[j]=centroid,np.linalg.inv(covariance),np.linalg.inv(np.linalg.cholesky(covariance))

    def __call__(self,positions):
        ids, values, gradients = [],[],[]
        for j,(wrists,fore,weights,foot) in self.groups.items():
            if self.moment:
                center,precision,whitener=self.gaussian[j]
                delta=positions[j]-center
                derivative=-(precision@delta)
                mass=.92*np.exp(.5*(delta@derivative))
                slope=mass*derivative
            else:
                diff = positions[j]-wrists
                length = np.maximum(np.linalg.norm(diff,axis=1),1e-9)
                unit = diff/length[:,None]
                error = (length-.61)/.12
                log_density = -.5*error**2
                score = -error[:,None]*unit/.12
                if self.directional:
                    alignment = np.einsum("ij,ij->i",fore,unit)
                    log_density += .8*(alignment-1.)
                    score += .8*(fore-alignment[:,None]*unit)/length[:,None]
                likelihood = .92*weights*np.exp(log_density)
                mass=likelihood.sum()
                slope=likelihood@score
            foot_delta = np.r_[positions[j,:2]-foot,0.]
            # A bad hand association returns to a broad horizontal reach factor.
            backup = .08*np.exp(-.5*(foot_delta@foot_delta)/.95**2)
            p = max(float(mass+backup),1e-200)
            value = np.sqrt(max(-2*np.log(p),1e-12))
            grad = -(slope-backup*foot_delta/.95**2)/(p*value)
            if self.vector_residual:
                # Keep identical scalar likelihood while retaining the
                # orientation of its three coordinate discrepancies in J'J.
                reference=np.r_[whitener@delta,.35]
                length=np.linalg.norm(reference)
                direction=reference/length
                jac=np.vstack([whitener,np.zeros(3)])
                direction_j=(jac-direction[:,None]*(direction@jac))/length
                ids.extend([j]*len(direction))
                values.extend(value*direction)
                gradients.extend(direction[:,None]*grad+value*direction_j)
            else:
                ids.append(j)
                values.append(value)
                gradients.append(grad)
        return np.asarray(ids,int),np.asarray(values),np.asarray(gradients).reshape(-1,3)
