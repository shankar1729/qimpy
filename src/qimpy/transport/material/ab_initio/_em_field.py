from __future__ import annotations
from collections.abc import Sequence

import numpy as np
import torch

from qimpy import rc, TreeNode
from qimpy.io import CheckpointPath, TensorCompatible, cast_tensor
from qimpy.profiler import stopwatch
from qimpy.transport import material
from qimpy.transport.advect import Advect


class EMField(TreeNode):
    """Magnetic field pulse to rotate spins by specific angles."""

    ab_initio: material.ab_initio.AbInitio

    constant_params: dict[str, torch.Tensor]  #: constant values of parameters
    grad_phi: torch.Tensor  #: Electric field strength

    def __init__(
        self,
        *,
        ab_initio: material.ab_initio.AbInitio,
        grad_phi: TensorCompatible = (0.0, 0.0, 0.0),
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """
        Initialize EM field interaction.

        Parameters
        ----------
        grad_phi
            :yaml:`Scalar potential.`
        """
        super().__init__()
        self.ab_initio = ab_initio
        self.constant_params = dict(grad_phi=cast_tensor(grad_phi))

        # Initialize v*drho/dx calculator:
        self.advect = rc.compile(
            Advect(cent_diff_deriv=False), domain="transport", reps="high"
        )
        assert self.ab_initio.k_adj is not None

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["grad_phi"] = self.constant_params["grad_phi"].to(rc.cpu)

    def initialize_fields(self, params: dict[str, torch.Tensor]) -> None:
        self._initialize_fields(**params)

    def _initialize_fields(self, *, grad_phi: torch.Tensor) -> None:
        # Spatial gradient of scalar potential
        self.grad_phi = grad_phi @ np.linalg.inv(self.ab_initio.R)
        print(self.grad_phi)

    @stopwatch
    def rho_dot(self, rho: torch.Tensor, t: float) -> torch.Tensor:
        # Rho dot shape: x1, x2, k, b1, b2
        # Expand rho to include dimensions for adjacent k-points along each component
        result = torch.zeros_like(rho)
        F = self.grad_phi
        # For each component, copy data for adjacent k-points (along axis 5)
        for comp, k_adj in enumerate(self.ab_initio.k_adj.swapaxes(0, 1)):
            rho_intermediate = rho[:, :, k_adj].real.swapaxes(3, -1)
            result += self.advect(rho_intermediate, F[comp], axis=-1).squeeze(dim=3)
        return result
