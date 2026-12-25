from __future__ import annotations

import torch

from qimpy import rc, dft
from . import DensityFields


class Hartree:
    """Hartree electrostatic energy term of total electron density."""

    need_n: bool = False
    need_sigma: bool = False
    need_lap: bool = False
    need_tau: bool = False

    def update(
        self,
        system: dft.System,
        fields: DensityFields,
        *,
        requires_grad: bool,
    ) -> None:
        rho_tilde = fields.n_tilde[0]
        VH_tilde = system.coulomb.kernel(rho_tilde)
        system.energy["Ehartree"] = 0.5 * (rho_tilde ^ VH_tilde).detach()
        if requires_grad:
            fields.n_tilde.grad[0] += VH_tilde

    def accumulate_geometry_grad(
        self,
        system: dft.System,
        fields: DensityFields,
    ) -> None:
        if system.lattice.requires_grad:
            rho_tilde = fields.n_tilde[0]
            eye3 = torch.eye(3, device=rc.device)
            system.lattice.grad += (
                0.5 * system.coulomb.kernel.stress(rho_tilde, rho_tilde)
                + eye3 * system.energy["Ehartree"]
            )
