"""Preserve cleaned evidence while exposing a separately encoded trajectory."""

import numpy as np
import torch
from torch import nn

from . import hit_trajectory_fusion as fusion


VERSION = "parallel-trajectory-v1"
INPUTS = ("clean", "raw")
INPUT_WIDTH = fusion.INPUT_WIDTH + fusion.KINEMATIC_WIDTH


def combine_inputs(features, parallel_trajectory):
    x = np.asarray(features, dtype=np.float32)
    extra = np.asarray(parallel_trajectory, dtype=np.float32)
    if (x.ndim != 2 or x.shape[1] != fusion.INPUT_WIDTH
            or extra.shape != (len(x), fusion.KINEMATIC_WIDTH)
            or not np.isfinite(x).all() or not np.isfinite(extra).all()):
        raise ValueError("Expected aligned finite clean and parallel trajectory features")
    return np.column_stack((x, extra))


class ParallelTrajectoryFusion(fusion.TrajectoryFusion):
    """Add zero-initialized input projections before the existing nonlinearities.

    The original weights and computation remain directly identifiable. Copying
    an existing fusion into this network gives exactly its initial corrections;
    training can subsequently use either the raw track or duplicated clean track.
    """

    input_width = INPUT_WIDTH

    def __init__(self, mode="trajectory_arm", parallel_input="raw"):
        if parallel_input not in INPUTS:
            raise ValueError("Unknown parallel trajectory input")
        super().__init__(mode)
        self.parallel_input = parallel_input
        self.parallel_trajectory = nn.Linear(fusion.KINEMATIC_WIDTH, 96, bias=False)
        nn.init.zeros_(self.parallel_trajectory.weight)
        if mode != "trajectory":
            self.parallel_arm = nn.Linear(fusion.KINEMATIC_WIDTH, 64, bias=False)
            nn.init.zeros_(self.parallel_arm.weight)

    @classmethod
    def from_fusion(cls, original, parallel_input="raw"):
        if type(original) is not fusion.TrajectoryFusion:
            raise ValueError("Expected an original trajectory fusion network")
        net = cls(original.mode, parallel_input)
        parameter = next(original.parameters())
        net = net.to(device=parameter.device, dtype=parameter.dtype)
        result = net.load_state_dict(original.state_dict(), strict=False)
        expected = {"parallel_trajectory.weight"}
        if original.mode != "trajectory":
            expected.add("parallel_arm.weight")
        if set(result.missing_keys) != expected or result.unexpected_keys:
            raise ValueError("Incompatible original trajectory fusion state")
        return net.train(original.training)

    def forward(self, x, pose, gate):
        clean = x[:, :fusion.INPUT_WIDTH].contiguous()
        parallel = x[:, fusion.INPUT_WIDTH:].contiguous()
        hidden = self.trajectory[0](clean) + self.parallel_trajectory(parallel)
        delta = self.trajectory[1:](hidden).squeeze(-1)
        if self.mode != "trajectory" and gate.any():
            inputs = torch.cat((clean[gate], pose[gate]), dim=1) if self.mode == "trajectory_arm" else clean[gate]
            hidden = self.arm[0](inputs) + self.parallel_arm(parallel[gate])
            extra = torch.zeros_like(delta)
            extra[gate] = self.arm[1:](hidden).squeeze(-1)
            delta = delta + extra
        return delta
