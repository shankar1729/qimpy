from __future__ import annotations
from collections.abc import Sequence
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
    n_aug_tilde: FieldH | None
    _V_aug_offset: FieldH | None

    def __init__(
        self,
        system: dft.System,
        terms: Sequence[DensityTerm] = (),
        cp_el: CheckpointPath = CheckpointPath(),
    ) -> None:
        self.electrons = system.electrons
        self.terms = []
        self.n_aug_tilde = None
        self._V_aug_offset = None
        for term in terms:
            self.register(term)
        if cp_el:
            self._load_checkpoint(system, cp_el)

    def register(self, term: DensityTerm) -> None:
        """Register a grid-density energy term."""
        if term not in self.terms:
            self.terms.append(term)

    @property
    def need_tau(self) -> bool:
        """Whether any registered density term requires kinetic energy density `tau`."""
        return any(term.need_tau for term in self.terms)

    @property
    def n_aug_grad(self) -> FieldH:
        """Potential conjugate to ultrasoft augmentation charge `n_aug_tilde`."""
        if self._V_aug_offset is None:
            return self.n_tilde.grad
        return self.n_tilde.grad + self._V_aug_offset

    def update_density(self, system: dft.System) -> None:
        """Collect `n_tilde` (and `tau_tilde` if needed) from `system.electrons`."""
        el = self.electrons
        C_occ = el.C[:, :, : el.fillings.n_bands]
        f = el.fillings.f
        need_Mvec = el.need_Mvec
        collected = (
            ~(el.basis.collect_density(C_occ, f, need_Mvec, need_tau=self.need_tau))
        ).to(system.grid)
        collected.symmetrize(spin_vector=need_Mvec)
        if (augmentation := system.ions.augmentation) is not None:
            n_aug_tilde = augmentation.density(C_occ, f, need_Mvec)
            n_aug_tilde.symmetrize(spin_vector=need_Mvec)
            collected[0] += n_aug_tilde
            self.n_aug_tilde = n_aug_tilde if self.need_tau else None
        else:
            self.n_aug_tilde = None
        self.n_tilde = collected[0]
        self.tau_tilde = (
            collected[1] if self.need_tau else FieldH(system.grid, shape_batch=(0,))
        )

    def initialize_atomic(self, system: dft.System) -> None:
        """Initialize `n_tilde` (and Thomas-Fermi `tau_tilde`) from atomic densities."""
        el = self.electrons
        self.n_aug_tilde = None
        self._V_aug_offset = None
        self.n_tilde = system.ions.get_atomic_density(
            system.grid, el.fillings.n_electrons, el.fillings.M
        )
        if self.need_tau:
            prefactor = 0.3 * ((3 * (np.pi**2)) ** (2.0 / 3.0))
            n_r = (~self.n_tilde).data.clamp(min=0.0)
            self.tau_tilde = ~FieldR(system.grid, data=(prefactor * (n_r ** (5 / 3))))
        else:
            self.tau_tilde = FieldH(system.grid, shape_batch=(0,))

    def _propagate_potential_grad(self, system: dft.System) -> None:
        """Symmetrize potentials and propagate `n_tilde.grad` to augmentation."""
        need_Mvec = self.electrons.need_Mvec
        if self.need_tau:
            V = FieldH(
                self.n_tilde.grid,
                data=torch.stack((self.n_tilde.grad.data, self.tau_tilde.grad.data)),
            )
            V.symmetrize(spin_vector=need_Mvec)
            self.n_tilde.grad.data.copy_(V.data[0])
            self.tau_tilde.grad.data.copy_(V.data[1])
        else:
            self.n_tilde.grad.symmetrize(spin_vector=need_Mvec)
        if (augmentation := system.ions.augmentation) is not None:
            augmentation.density_grad(self.n_aug_grad)

    def update_potential(self, system: dft.System, requires_grad: bool = True) -> None:
        """Update density-dependent energy terms and electron potentials."""
        self.n_tilde.requires_grad_(requires_grad, clear=True)
        self.tau_tilde.requires_grad_(requires_grad, clear=True)
        self._V_aug_offset = None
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
            augmentation.density_grad(self.n_aug_grad)
        if V_tau is not None:
            self.tau_tilde.grad = V_tau

    def add_hamiltonian(self, C: Wavefunction, HC: Wavefunction) -> None:
        """Apply local and optional kinetic potentials to `C`, accumulating into `HC`."""
        V = (
            FieldH(
                self.n_tilde.grid,
                data=torch.stack((self.n_tilde.grad.data, self.tau_tilde.grad.data)),
            )
            if self.need_tau
            else self.n_tilde.grad
        )
        HC += C.basis.apply_potential(V, C)

    def accumulate_geometry_grad(
        self, system: dft.System, C_occ: Wavefunction, wf: torch.Tensor
    ) -> None:
        """Accumulate geometry gradients from density terms and `tau_tilde`."""
        n_xc = self.n_tilde.clone()
        n_xc.requires_grad_(True, clear=True)
        n_with_core_tilde = self.n_tilde + system.ions.n_core_tilde
        n_with_core_tilde.requires_grad_(True, clear=True)
        tau_xc = self.tau_tilde.clone()
        tau_xc.requires_grad_(True, clear=True)

        for term in self.terms:
            term.accumulate_geometry_grad(system, n_xc, tau_xc, n_with_core_tilde)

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

    def _load_checkpoint(self, system: dft.System, cp_el: CheckpointPath) -> None:
        """Load saved density and potential fields from checkpoint if present."""
        if not (cp_el.member("n") and cp_el.member("V_ks")):
            return
        n_densities = self.electrons.n_densities
        n = FieldR(system.grid, shape_batch=(n_densities,))
        V_ks = FieldR(system.grid, shape_batch=(n_densities,))
        n.read(cp_el.relative("n"))
        V_ks.read(cp_el.relative("V_ks"))
        self.n_tilde = ~n
        if self.need_tau and cp_el.member("tau") and cp_el.member("V_tau"):
            tau = FieldR(system.grid, shape_batch=(n_densities,))
            V_tau = FieldR(system.grid, shape_batch=(n_densities,))
            tau.read(cp_el.relative("tau"))
            V_tau.read(cp_el.relative("V_tau"))
            self.tau_tilde = ~tau
            V_tau_tilde: FieldH | None = ~V_tau
            log.info("  Read tau and V_tau.")
            if cp_el.member("n_aug"):
                n_aug = FieldR(system.grid, shape_batch=(n_densities,))
                n_aug.read(cp_el.relative("n_aug"))
                self.n_aug_tilde = ~n_aug
            if cp_el.member("V_aug_offset"):
                V_aug_offset = FieldR(system.grid, shape_batch=(n_densities,))
                V_aug_offset.read(cp_el.relative("V_aug_offset"))
                self._V_aug_offset = ~V_aug_offset
        else:
            self.tau_tilde = FieldH(system.grid, shape_batch=(0,))
            V_tau_tilde = None
        self.set_potential(system, ~V_ks, V_tau_tilde)
        log.info("  Read n and V_ks.")

    def load_fixed_hamiltonian(self, system: dft.System, system_H: dft.System) -> None:
        """Load density and potentials from `system_H` for fixed-H calculations."""
        el_H = system_H.electrons
        if (not hasattr(el_H.density, "n_tilde")) or (
            el_H.density.n_tilde.grad is None
        ):
            raise ValueError(
                "Density fixed_H calculation requires converged 'n' and 'V_ks' "
                "(from a checkpoint or converged System)."
            )
        n_tilde = el_H.density.n_tilde.to(system.grid)
        V_ks = el_H.density.n_tilde.grad.to(system.grid)
        self.n_tilde = FieldH(system.grid, data=n_tilde.data.detach())
        V_n = FieldH(system.grid, data=V_ks.data.detach())
        self.n_aug_tilde = (
            None
            if (el_H.density.n_aug_tilde is None)
            else FieldH(
                system.grid, data=el_H.density.n_aug_tilde.to(system.grid).data.detach()
            )
        )
        self._V_aug_offset = (
            None
            if (el_H.density._V_aug_offset is None)
            else FieldH(
                system.grid,
                data=el_H.density._V_aug_offset.to(system.grid).data.detach(),
            )
        )
        if self.need_tau:
            if (not el_H.density.need_tau) or (el_H.density.tau_tilde.grad is None):
                raise ValueError(
                    "Meta-GGA fixed_H calculation requires 'tau' and 'V_tau' "
                    "in reference system."
                )
            tau_tilde = el_H.density.tau_tilde.to(system.grid)
            V_tau = el_H.density.tau_tilde.grad.to(system.grid)
            self.tau_tilde = FieldH(system.grid, data=tau_tilde.data.detach())
            V_tau_tilde: FieldH | None = FieldH(system.grid, data=V_tau.data.detach())
        else:
            self.tau_tilde = FieldH(system.grid, shape_batch=(0,))
            V_tau_tilde = None
        self.set_potential(system, V_n, V_tau_tilde)

    def save_checkpoint(self, cp_path: CheckpointPath) -> list[str]:
        """Write density and potentials to checkpoint, returning written field names."""
        (~self.n_tilde).write(cp_path.relative("n"))
        (~self.n_tilde.grad).write(cp_path.relative("V_ks"))
        saved_list = ["n", "V_ks"]
        if self.need_tau:
            (~self.tau_tilde).write(cp_path.relative("tau"))
            (~self.tau_tilde.grad).write(cp_path.relative("V_tau"))
            saved_list.extend(["tau", "V_tau"])
            if self.n_aug_tilde is not None:
                (~self.n_aug_tilde).write(cp_path.relative("n_aug"))
                saved_list.append("n_aug")
            if self._V_aug_offset is not None:
                (~self._V_aug_offset).write(cp_path.relative("V_aug_offset"))
                saved_list.append("V_aug_offset")
        return saved_list
