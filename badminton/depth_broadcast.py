"""Metric reach envelopes from a calibrated court, detector feet and image wrists."""
import numpy as np


def upright_plane(camera, floor_xy, pixels):
    """Lift image joints onto a vertical plane through the foot, normal to the horizontal view."""
    centre, direction = camera.rays(pixels)
    normal = np.r_[np.asarray(floor_xy)-centre[:2], 0.]
    normal /= np.linalg.norm(normal)
    distance = normal @ (np.r_[floor_xy, 0.]-centre) / (direction @ normal)
    return centre + distance[..., None]*direction


class WristReach:
    """One union of ellipsoids per contact; never forces equality at a visible wrist."""
    def __init__(self, camera, rows, cfg):
        self.groups = []
        self.slack = cfg["outer_slack_fraction"]
        for j, row in enumerate(rows):
            wrists = np.array([w["xyz"] for w in row["wrists"]])
            if len(wrists):
                axis = np.r_[np.array(row["foot_xy"])-camera.center[:2], 0.]
                axis /= np.linalg.norm(axis)
                transform = np.eye(3)/cfg["axis_transverse_m"] + np.outer(axis, axis)*(
                    1/cfg["axis_depth_m"]-1/cfg["axis_transverse_m"])
                self.groups.append((j, wrists, transform))

    def __call__(self, positions):
        indices, residuals, gradients = [], [], []
        for j, wrists, transform in self.groups:
            diffs = (positions[j]-wrists) @ transform
            lengths = np.linalg.norm(diffs, axis=1)
            i = np.argmin(lengths)
            r = lengths[i]
            indices.append(j)
            residuals.append(max(0., r-1.)/self.slack)
            gradients.append(diffs[i] @ transform/(r*self.slack) if r > 1 else np.zeros(3))
        return np.asarray(indices, int), np.asarray(residuals), np.asarray(gradients).reshape(-1,3)

    def ray_widths(self, camera, rows):
        """Length of the intersection along one training ray; these are geometric support sets."""
        groups = {j:(wrists, transform) for j, wrists, transform in self.groups}
        depth = np.arange(.005, 80., .01)
        result = []
        for j, row in enumerate(rows):
            if row["ball_proxy_uv"] is None or row["foot_xy"] is None or j not in groups:
                result.append(None)
                continue
            centre, ray = camera.rays(row["ball_proxy_uv"])
            line = centre+depth[:,None]*ray
            # Fixed working 2 m horizontal envelope (two Stage 7 foot scales).
            prior = np.linalg.norm(line[:,:2]-row["foot_xy"],axis=1) <= 2.
            wrists, transform = groups[j]
            radius = np.linalg.norm((line[:,None,:]-wrists) @ transform, axis=2).min(axis=1)
            result.append(dict(foot_m=.01*int(prior.sum()), foot_and_wrist_m=.01*int((prior & (radius <= 1)).sum())))
        return result
