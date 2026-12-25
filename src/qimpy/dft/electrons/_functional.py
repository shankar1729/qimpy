from __future__ import annotations
from typing import Protocol

import torch
import torch.distributed as dist

from qimpy import dft, rc
from qimpy.math import abs_squared
from qimpy.mpi import globalreduce
from . import Wavefunction


class Functional(Protocol):
    """Electronic energy functional of wavefunctions `(C, fillings)`."""

    def update_density(self, system: dft.System) -> None:
        """Update internal density/moments from `system.electrons` `(C, fillings)`."""
        ...

    def update_potential(self, system: dft.System, requires_grad: bool = True) -> None:
        """Update energy and potential from current internal density/moments."""
        ...

    def update_energy(self, system: dft.System) -> None:
        """Update energy terms evaluated directly from `(C, fillings)`."""
        ...

    def add_hamiltonian(self, C: Wavefunction, HC: Wavefunction) -> None:
        """Apply Hamiltonian contribution to `C`, accumulating into `HC`."""
        ...

    def accumulate_geometry_grad(
        self, system: dft.System, C_occ: Wavefunction, wf: torch.Tensor
    ) -> None:
        """Accumulate forces, stresses, and ionic-field gradients."""
        ...

    def load_fixed_hamiltonian(self, system: dft.System, system_H: dft.System) -> None:
        """Load converged state from `system_H` needed for fixed-H calculations."""
        ...


class Kinetic:
    """Electronic kinetic energy functional and wavefunction orthonormality stress."""

    def update_density(self, system: dft.System) -> None:
        pass

    def update_potential(self, system: dft.System, requires_grad: bool = True) -> None:
        pass

    def update_energy(self, system: dft.System) -> None:
        el = system.electrons
        f = el.fillings.f
        system.energy["KE"] = globalreduce.sum(
            el.C.band_ke()[:, :, : f.shape[2]] * el.basis.w_sk * f,
            el.kpoints.group,
        ).detach()

    def add_hamiltonian(self, C: Wavefunction, HC: Wavefunction) -> None:
        HC += C.basis.apply_ke(C)

    def accumulate_geometry_grad(
        self, system: dft.System, C_occ: Wavefunction, wf: torch.Tensor
    ) -> None:
        if not system.lattice.requires_grad:
            return
        el = system.electrons
        # Wavefunction squared, with fillings and weights:
        wf_coeff_sq = abs_squared(C_occ.coeff).sum(dim=3)  # sum over spinors
        wf_coeff_sq *= wf.unsqueeze(3)
        if C_occ.basis.real_wavefunctions:
            wf_coeff_sq *= C_occ.basis.real.Gweight_mine.view(1, 1, 1, -1)

        # Kinetic:
        lattice_grad_mine = (
            wf_coeff_sq.sum(dim=(0, 2))[:, :, None, None]
            * C_occ.basis.get_ke_stress(C_occ.basis.mine)
        ).sum(dim=(0, 1))

        # Orthonormality constraint:
        eig = el.eig[..., : el.fillings.n_bands]
        eye3 = torch.eye(3, device=rc.device)
        lattice_grad_mine -= (wf_coeff_sq.sum(dim=-1) * eig).sum() * eye3

        dist.all_reduce(lattice_grad_mine, group=el.group)
        system.lattice.grad += lattice_grad_mine + eye3 * system.energy["KE"]

    def load_fixed_hamiltonian(self, system: dft.System, system_H: dft.System) -> None:
        pass


class Nonlocal:
    """Nonlocal pseudopotential and ultrasoft augmentation projector functional.

    Coupled with :class:`Density` for ultrasoft pseudopotentials:
    `Density.update_density` adds augmentation charge to `n_tilde`,
    `Density.update_potential` / `Density.set_potential` propagate
    `n_tilde.grad` (`V_ks`) to `ions.D_eff`, and `accumulate_geometry_grad`
    here reads `el.density.n_tilde.grad` for `augmentation.geometry_grad`.
    (`update_energy` uses `ions.D_all`, as the augmentation charge energy
    is already included in density terms.)
    """

    def update_density(self, system: dft.System) -> None:
        pass

    def update_potential(self, system: dft.System, requires_grad: bool = True) -> None:
        pass

    def update_energy(self, system: dft.System) -> None:
        el = system.electrons
        f = el.fillings.f
        beta_C = el.C.proj[..., : el.fillings.n_bands]
        system.energy["Enl"] = globalreduce.sum(
            (
                (beta_C.conj() * (system.ions.D_all @ beta_C)).sum(dim=-2)
                * el.basis.w_sk
                * f
            ).real,
            el.kpoints.group,
        ).detach()

    def add_hamiltonian(self, C: Wavefunction, HC: Wavefunction) -> None:
        HC += C.beta @ (C.basis.ions.D_eff @ C.proj)

    def accumulate_geometry_grad(
        self, system: dft.System, C_occ: Wavefunction, wf: torch.Tensor
    ) -> None:
        el = system.electrons
        ions = system.ions
        augmentation = ions.augmentation
        if ions.beta.requires_grad:
            beta_C = C_occ.proj
            beta_C_grad = (ions.D_eff @ beta_C) * wf[:, :, None]
            if augmentation is not None:
                # Contribution from overlap augmentation:
                eig = el.eig[..., : el.fillings.n_bands]
                beta_C_grad -= (augmentation.q_all @ beta_C) * (wf * eig)[:, :, None]
            if el.n_spinor == 2:
                beta_C_grad = (
                    beta_C_grad.unflatten(2, (-1, 2)).swapaxes(-2, -1).flatten(-2, -1)
                )
            beta_grad = C_occ.non_spinor @ beta_C_grad.transpose(-2, -1).conj()
            if getattr(ions.beta, "grad", None) is not None:
                ions.beta.grad += beta_grad
            else:
                ions.beta.grad = beta_grad

        if augmentation is not None:
            # Couples to Density: assumes el.density.n_aug_grad holds augmentation pot.
            augmentation.geometry_grad(el.density.n_aug_grad)

    def load_fixed_hamiltonian(self, system: dft.System, system_H: dft.System) -> None:
        pass
