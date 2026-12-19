from __future__ import annotations
from typing import Protocol

import numpy as np
import torch
import torch.distributed as dist

from qimpy import dft, log, rc
from qimpy.io import CheckpointPath
from qimpy.grid import FieldH, FieldR
from . import Wavefunction


class DensityTerm(Protocol):
    """Energy functional term depending on electron density `n_tilde` (and `tau_tilde`)."""

    need_tau: bool

    def update(
        self,
        system: dft.System,
        n_tilde: FieldH,
        tau_tilde: FieldH,
        n_with_core_tilde: FieldH,
        *,
        requires_grad: bool,
    ) -> None:
        """Update term energy in `system.energy` and accumulate potentials."""
        ...

    def accumulate_geometry_grad(
        self,
        system: dft.System,
        n_tilde: FieldH,
        tau_tilde: FieldH,
        n_with_core_tilde: FieldH,
    ) -> None:
        """Accumulate term contributions to lattice and ionic-field gradients."""
        ...


class Density:
    """Electron density (`n_tilde`, optional `tau_tilde`) and registered `DensityTerm`s.

    Coupled with :class:`Nonlocal` for ultrasoft pseudopotentials:
    `update_density` includes `augmentation.density(...)` in `n_tilde`, and
    `update_potential` / `set_potential` propagate `n_tilde.grad` (`V_ks`) to
    `augmentation.density_grad(...)` (updating `ions.D_eff`).
    `accumulate_geometry_grad` preserves `n_tilde.grad` so `Nonlocal` can use
    it in `augmentation.geometry_grad(el.density.n_tilde.grad)`.
    """

    electrons: dft.electrons.Electrons
    terms: list[DensityTerm]
    n_tilde: FieldH
    tau_tilde: FieldH

    def __init__(self, electrons: dft.electrons.Electrons) -> None:
        self.electrons = electrons
        self.terms = []

    def register(self, term: DensityTerm) -> None:
        """Register a grid-density energy term."""
        if term not in self.terms:
            self.terms.append(term)

    @property
    def need_tau(self) -> bool:
        """Whether any registered density term requires kinetic energy density `tau`."""
        return any(term.need_tau for term in self.terms)

    def update_density(self, system: dft.System) -> None:
        """Collect `n_tilde` (and `tau_tilde` if needed) from `system.electrons`."""
        el = self.electrons
        C_occ = el.C[:, :, : el.fillings.n_bands]
        f = el.fillings.f
        need_Mvec = el.need_Mvec
        self.n_tilde = (~(el.basis.collect_density(C_occ, f, need_Mvec))).to(
            system.grid
        )
        if (augmentation := system.ions.augmentation) is not None:
            self.n_tilde += augmentation.density(C_occ, f, need_Mvec)
        self.n_tilde.symmetrize(spin_vector=need_Mvec)
        if self.need_tau:
            self.tau_tilde = self.n_tilde.zeros_like()
            for i_dir in range(3):
                C_grad = el.basis.apply_gradient(C_occ, i_dir)
                self.tau_tilde.add_(
                    ~(el.basis.collect_density(C_grad, f, need_Mvec)).to(system.grid),
                    alpha=0.5,
                )
            self.tau_tilde.symmetrize(spin_vector=need_Mvec)
        else:
            self.tau_tilde = FieldH(system.grid, shape_batch=(0,))

    def initialize_atomic(self, system: dft.System) -> None:
        """Initialize `n_tilde` (and Thomas-Fermi `tau_tilde`) from atomic densities."""
        el = self.electrons
        self.n_tilde = system.ions.get_atomic_density(
            system.grid, el.fillings.n_electrons, el.fillings.M
        )
        if self.need_tau:
            prefactor = 0.3 * ((3 * (np.pi**2)) ** (2.0 / 3.0))
            self.tau_tilde = ~FieldR(
                system.grid, data=(prefactor * ((~self.n_tilde).data ** (5 / 3)))
            )
        else:
            self.tau_tilde = FieldH(system.grid, shape_batch=(0,))

    def _propagate_potential_grad(self, system: dft.System) -> None:
        """Symmetrize potentials and propagate `n_tilde.grad` to augmentation."""
        need_Mvec = self.electrons.need_Mvec
        self.n_tilde.grad.symmetrize(spin_vector=need_Mvec)
        if self.need_tau:
            self.tau_tilde.grad.symmetrize(spin_vector=need_Mvec)
        if (augmentation := system.ions.augmentation) is not None:
            augmentation.density_grad(self.n_tilde.grad)

    def update_potential(self, system: dft.System, requires_grad: bool = True) -> None:
        """Update density-dependent energy terms and electron potentials."""
        self.n_tilde.requires_grad_(requires_grad, clear=True)
        self.tau_tilde.requires_grad_(requires_grad, clear=True)
        n_with_core_tilde = self.n_tilde + system.ions.n_core_tilde
        n_with_core_tilde.requires_grad_(requires_grad, clear=True)

        for term in self.terms:
            term.update(
                system,
                self.n_tilde,
                self.tau_tilde,
                n_with_core_tilde,
                requires_grad=requires_grad,
            )

        if requires_grad:
            self.n_tilde.grad += n_with_core_tilde.grad
            self._propagate_potential_grad(system)

    def update_energy(self, system: dft.System) -> None:
        pass

    def set_potential(
        self, system: dft.System, V_n: FieldH, V_tau: FieldH | None = None
    ) -> None:
        """Set density potential(s) directly (e.g., potential mixing or fixed-H)."""
        self.n_tilde.grad = V_n
        if (augmentation := system.ions.augmentation) is not None:
            augmentation.density_grad(self.n_tilde.grad)
        if V_tau is not None:
            self.tau_tilde.grad = V_tau

    def add_hamiltonian(self, C: Wavefunction, HC: Wavefunction) -> None:
        """Apply local and optional kinetic potentials to `C`, accumulating into `HC`."""
        basis = C.basis
        HC += basis.apply_potential(self.n_tilde.grad, C)
        if self.need_tau:
            for i_dir in range(3):
                HC -= basis.apply_gradient(
                    basis.apply_potential(
                        0.5 * self.tau_tilde.grad, basis.apply_gradient(C, i_dir)
                    ),
                    i_dir,
                )

    def accumulate_geometry_grad(
        self, system: dft.System, C_occ: Wavefunction, wf: torch.Tensor
    ) -> None:
        """Accumulate geometry gradients from density terms and `tau_tilde`."""
        n_with_core_tilde = self.n_tilde + system.ions.n_core_tilde
        n_with_core_tilde.requires_grad_(True, clear=True)
        tau_xc = self.tau_tilde.clone()
        tau_xc.requires_grad_(True, clear=True)

        for term in self.terms:
            term.accumulate_geometry_grad(
                system, self.n_tilde, tau_xc, n_with_core_tilde
            )

        if system.ions.n_core_tilde.requires_grad:
            system.ions.n_core_tilde.grad += n_with_core_tilde.grad

        if system.lattice.requires_grad and self.need_tau:
            lattice_grad_mine = torch.zeros((3, 3), device=rc.device)
            for i_dir in range(3):
                HC = C_occ.basis.apply_potential(
                    tau_xc.grad, C_occ.basis.apply_gradient(C_occ, i_dir)
                )
                for j_dir in range(i_dir, 3):
                    C_grad = C_occ.basis.apply_gradient(C_occ, j_dir)
                    result = -torch.einsum(
                        "ijk,ijklm->", wf, (HC.coeff * C_grad.coeff.conj()).real
                    )
                    lattice_grad_mine[i_dir, j_dir] += result
                    if i_dir != j_dir:
                        lattice_grad_mine[j_dir, i_dir] += result
            dist.all_reduce(lattice_grad_mine, group=self.electrons.group)
            system.lattice.grad += lattice_grad_mine

    def load_fixed_hamiltonian(self, system: dft.System, cp_H: CheckpointPath) -> None:
        """Load density and potentials from checkpoint for fixed-H calculations."""
        n_densities = self.electrons.n_densities
        n = FieldR(system.grid, shape_batch=(n_densities,))
        V_ks = FieldR(system.grid, shape_batch=(n_densities,))
        n.read(cp_H.relative("n"))
        V_ks.read(cp_H.relative("V_ks"))
        self.n_tilde = ~n
        if self.need_tau:
            tau = FieldR(system.grid, shape_batch=(n_densities,))
            V_tau = FieldR(system.grid, shape_batch=(n_densities,))
            tau.read(cp_H.relative("tau"))
            V_tau.read(cp_H.relative("V_tau"))
            self.tau_tilde = ~tau
            V_tau_tilde: FieldH | None = ~V_tau
            log.info("  Read tau and V_tau.")
        else:
            self.tau_tilde = FieldH(system.grid, shape_batch=(0,))
            V_tau_tilde = None
        self.set_potential(system, ~V_ks, V_tau_tilde)
        log.info("  Read n and V_ks.")

    def save_checkpoint(self, cp_path: CheckpointPath) -> list[str]:
        """Write density and potentials to checkpoint, returning written field names."""
        (~self.n_tilde).write(cp_path.relative("n"))
        (~self.n_tilde.grad).write(cp_path.relative("V_ks"))
        saved_list = ["n", "V_ks"]
        if self.need_tau:
            (~self.tau_tilde).write(cp_path.relative("tau"))
            (~self.tau_tilde.grad).write(cp_path.relative("V_tau"))
            saved_list.extend(["tau", "V_tau"])
        return saved_list
