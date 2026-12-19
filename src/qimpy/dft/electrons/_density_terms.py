from __future__ import annotations

import torch

from qimpy import rc, dft
from qimpy.grid import FieldH


class Hartree:
    """Hartree electrostatic energy term of total electron density."""

    need_tau: bool = False

    def update(
        self,
        system: dft.System,
        n_tilde: FieldH,
        tau_tilde: FieldH,
        n_with_core_tilde: FieldH,
        *,
        requires_grad: bool,
    ) -> None:
        rho_tilde = n_tilde[0]
        VH_tilde = system.coulomb.kernel(rho_tilde)
        system.energy["Ehartree"] = 0.5 * (rho_tilde ^ VH_tilde).detach()
        if requires_grad:
            n_tilde.grad[0] += VH_tilde

    def accumulate_geometry_grad(
        self,
        system: dft.System,
        n_tilde: FieldH,
        tau_tilde: FieldH,
        n_with_core_tilde: FieldH,
    ) -> None:
        if system.lattice.requires_grad:
            rho_tilde = n_tilde[0]
            eye3 = torch.eye(3, device=rc.device)
            system.lattice.grad += (
                0.5 * system.coulomb.kernel.stress(rho_tilde, rho_tilde)
                + eye3 * system.energy["Ehartree"]
            )
