from __future__ import annotations

import numpy as np
import torch

import qimpy
from qimpy import rc, dft
from qimpy.profiler import stopwatch
from qimpy.grid import FieldH
from qimpy.dft import ions
from qimpy.math import RadialFunction
from qimpy.math.quintic_spline import Interpolator
from ._augmentation import Augmentation


def update(self: ions.Ions, system: dft.System) -> None:
    """Update ionic potentials, projectors and energy components.
    The grids used for the potentials are derived from `system`,
    and the energy components are stored within `system.E`.
    """
    grid = system.grid
    n_densities = system.electrons.n_densities
    self.rho_tilde = FieldH(grid)  # initialize zero ionic charge
    self.Vloc_tilde = FieldH(grid)  # initialize zero local potential
    self.n_core_tilde = FieldH(
        grid, shape_batch=(n_densities,)  # initialize zero core density
    )
    if not self.n_ions:
        nk_mine = system.electrons.kpoints.division.n_mine
        n_basis_mine = system.electrons.basis.division.n_mine
        self.beta = dft.electrons.Wavefunction(
            system.electrons.basis,
            coeff=torch.empty(
                (1, nk_mine, 0, 1, n_basis_mine),
                dtype=torch.complex128,
                device=rc.device,
            ),
        )
        self.D_all = torch.empty((0, 0), dtype=torch.complex128, device=rc.device)
        self.augmentation = None
        if system.electrons.need_full_projectors:
            n_basis_tot = system.electrons.basis.n_tot
            self.beta_full = dft.electrons.Wavefunction(
                system.electrons.basis,
                coeff=torch.empty(
                    (1, nk_mine, 0, 1, n_basis_tot),
                    dtype=torch.complex128,
                    device=rc.device,
                ),
            )
        return  # no contributions below if no ions!
    system.energy["Eewald"] = system.coulomb.ewald(self.positions, self.Z[self.types])
    system.energy["Epulay"] = _update_pulay(self, system.electrons.basis)
    if self.vdw.enabled:
        system.energy["EvdW"] = self.vdw(system)

    # Update ionic densities and potentials:
    _LocalTerms(self, system).update()

    # Update pseudopotential matrix, augmentation and projectors:
    self._collect_ps_matrix(system.electrons.n_spinor)
    self.augmentation = Augmentation(system) if self.has_ultrasoft else None
    if system.electrons.need_full_projectors:
        beta_full = self._get_projectors(system.electrons.basis, full_basis=True)
        self.beta_full = beta_full
        self.beta = beta_full[..., system.electrons.basis.mine]
    else:
        self.beta = self._get_projectors(system.electrons.basis)
        self.beta_full = None
    self.beta_version += 1  # will auto-invalidate cached projections


def accumulate_geometry_grad(self: ions.Ions, system: dft.System) -> None:
    """Accumulate geometry gradient contributions of total energy.
    Each contribution is accumulated to a `grad` attribute,
    only if the corresponding `requires_grad` is enabled.
    Force contributions are collected in `self.positions.grad`.
    Stress contributions are collected in `system.lattice.grad`.
    Assumes Hellman-Feynman theorem, i.e., electronic system must be converged.
    Note that this invokes `system.electrons.accumulate_geometry_grad`
    as a dependency and therefore includes electronic force / stress contributions.
    """
    # Electronic contributions (direct and through ion-dependent scalar fields, beta):
    self.beta.requires_grad_(True)  # don't zero-initialize to save memory
    self.rho_tilde.requires_grad_(True, clear=True)
    self.Vloc_tilde.requires_grad_(True, clear=True)
    self.n_core_tilde.requires_grad_(True, clear=True)
    system.electrons.accumulate_geometry_grad(system)

    # Ionic contributions:
    if self.n_ions:
        self._projectors_grad(self.beta)
        _LocalTerms(self, system).update_grad()
        system.coulomb.ewald(self.positions, self.Z[self.types])
        if self.vdw.enabled:
            self.vdw(system)
        if system.lattice.requires_grad and self.dEtot_drho_basis:
            # Pulay stress:
            eye3 = torch.eye(3, device=rc.device)
            system.lattice.grad += (
                self.dEtot_drho_basis
                * system.electrons.basis.n_avg_weighted
                / system.lattice.volume
            ) * eye3

    # Clean up intermediate gradients:
    self.beta.requires_grad_(False, clear=True)
    self.rho_tilde.requires_grad_(False, clear=True)
    self.Vloc_tilde.requires_grad_(False, clear=True)
    self.n_core_tilde.requires_grad_(False, clear=True)

    # Symmetrize:
    assert self.positions.grad is not None
    self.positions.grad = system.symmetries.symmetrize_forces(self.positions.grad)
    if system.lattice.requires_grad:
        system.lattice.grad = system.symmetries.symmetrize_matrix(
            0.5 * (system.lattice.grad + system.lattice.grad.transpose(-2, -1))
        )


class _LocalTerms:
    """
    Handle generation and gradient propagation of ionic scalar fields (local terms).
    """

    @stopwatch(name="Ions.LocalTerms.init")
    def __init__(self, ions: ions.Ions, system: dft.System):
        self.ions = ions
        self.system = system

        # Prepare interpolator for grid:
        grid = system.grid
        self.iG = grid.get_mesh("H").to(torch.double)  # half-space
        G = self.iG @ grid.lattice.Gbasis.T
        Gsq = G.square().sum(dim=-1)
        Gmag = Gsq.sqrt()
        self.Ginterp = Interpolator(Gmag, RadialFunction.DG)

        # Collect structure factor and radial coefficients:
        Vloc_coeff = []
        n_core_coeff = []
        Gmax = grid.get_Gmax()
        ion_width = system.coulomb.ion_width
        for i_type, ps in enumerate(ions.pseudopotentials):
            ps.update(Gmax, ion_width, system.electrons.group)
            Vloc_coeff.append(ps.Vloc.f_tilde_coeff)
            n_core_coeff.append(ps.n_core.f_tilde_coeff)
        self.Vloc_coeff = torch.hstack(Vloc_coeff)
        self.n_core_coeff = torch.hstack(n_core_coeff)
        self.rho_kernel = -ions.Z.view(-1, 1, 1, 1) * torch.exp(
            (-0.5 * (ion_width**2)) * Gsq
        )

        # Extra requirements for lattice gradient:
        if ions.lattice.requires_grad:
            self.Ginterp_prime = Interpolator(Gmag, RadialFunction.DG, deriv=1)
            self.rho_kernel_prime = self.rho_kernel * (-(ion_width**2)) * Gmag
            G = G.permute(3, 0, 1, 2)  # bring gradient direction to front
            self.stress_kernel = FieldH(
                grid,
                data=(
                    torch.where(Gmag == 0.0, 0.0, -1.0 / Gmag) * G[None] * G[:, None]
                ).to(dtype=torch.cdouble),
            )

    @stopwatch(name="Ions.LocalTerms.update")
    def update(self) -> None:
        """Update ionic densities and potentials."""
        ions = self.ions
        SF = self.get_structure_factor()
        ions.Vloc_tilde.data = (SF * self.Ginterp(self.Vloc_coeff)).sum(dim=0)
        ions.n_core_tilde.data[0] = (SF * self.Ginterp(self.n_core_coeff)).sum(dim=0)
        ions.rho_tilde.data = (SF * self.rho_kernel).sum(dim=0)
        # Add long-range part of local potential from ionic charge:
        coulomb_kernel = self.system.coulomb.kernel
        lattice = self.system.lattice
        ions.phi_o_offset = (
            -ions.Z_tot / lattice.volume
        ) * coulomb_kernel.G0_correction
        ions.Vloc_tilde += coulomb_kernel(ions.rho_tilde)
        ions.Vloc_tilde.o += ions.phi_o_offset

    @stopwatch(name="Ions.LocalTerms.update_grad")
    def update_grad(self) -> None:
        """Accumulate local-pseudopotential force / stress contributions."""
        # Propagate long-range local-potential gradient to ionic charge gradient:
        ions = self.ions
        coulomb_kernel = self.system.coulomb.kernel
        ions.rho_tilde.grad += coulomb_kernel(ions.Vloc_tilde.grad)
        ions.rho_tilde.grad.o += ions.Vloc_tilde.grad.o * coulomb_kernel.G0_correction
        if ions.lattice.requires_grad:
            ions.lattice.grad += self.system.coulomb.kernel.stress(
                ions.Vloc_tilde.grad, ions.rho_tilde
            )

        # Propagate to structure factor gradient:
        SF_grad = (
            self.Ginterp(self.Vloc_coeff) * ions.Vloc_tilde.grad.data
            + self.Ginterp(self.n_core_coeff) * ions.n_core_tilde.grad.data[0]
            + self.rho_kernel * ions.rho_tilde.grad.data
        )
        # Propagate to ionic gradient:
        self.accumulate_structure_factor_forces(SF_grad)

        if ions.lattice.requires_grad:
            # Propagate to radial function gradient:
            SF = self.get_structure_factor()
            radial_part = (
                self.Ginterp_prime(self.Vloc_coeff) * ions.Vloc_tilde.grad.data
                + self.Ginterp_prime(self.n_core_coeff) * ions.n_core_tilde.grad.data[0]
                + self.rho_kernel_prime * ions.rho_tilde.grad.data
            )
            radial_grad = FieldH(
                self.system.grid, data=(radial_part * SF.conj()).sum(dim=0)
            )
            # Propagate to lattice gradient:
            ions.lattice.grad += radial_grad ^ self.stress_kernel
            # Extra volume stress for n_core (not multiplied by n unlike Vloc and rho):
            n_core_volume_term = (ions.n_core_tilde.grad ^ ions.n_core_tilde).sum()
            ions.lattice.grad -= n_core_volume_term * torch.eye(3, device=rc.device)

    def get_structure_factor(self) -> torch.Tensor:
        """Compute structure factor."""
        inv_volume = 1.0 / self.system.lattice.volume
        return torch.stack(
            [
                self.ions.translation_phase(self.iG, slice_i).sum(dim=-1) * inv_volume
                for slice_i in self.ions.slices
            ]
        )

    def accumulate_structure_factor_forces(self, SF_grad: torch.Tensor) -> None:
        """Propagate structure factor gradient to forces."""
        grid = self.system.grid
        pos_grad = self.ions.positions.grad
        assert pos_grad is not None
        inv_volume = 1.0 / grid.lattice.volume
        d_by_dpos = self.iG.permute(3, 0, 1, 2)[None] * (-2j * np.pi * inv_volume)
        for slice_i, SF_grad_i in zip(self.ions.slices, SF_grad):
            phase = self.ions.translation_phase(self.iG, slice_i)
            phase = phase.permute(3, 0, 1, 2)[:, None]  # bring atom dim to front
            dphase_by_dpos = FieldH(grid, data=d_by_dpos * phase)
            pos_grad[slice_i] += FieldH(grid, data=SF_grad_i) ^ dphase_by_dpos


def collect_ps_matrix(self: ions.Ions, n_spinor: int) -> None:
    """Collect pseudopotential matrix `D_all` across species and atoms."""
    n_proj = self.n_projectors * n_spinor
    self.D_all = torch.zeros((n_proj, n_proj), device=rc.device, dtype=torch.complex128)
    i_proj_start = 0
    for i_ps, ps in enumerate(self.pseudopotentials):
        D_nlms = ps.pqn_beta.expand_m_s(ps.D, n_spinor, "D")
        n_proj_atom = D_nlms.shape[0]
        n_atoms = self.n_ions_type[i_ps]
        proj_slice = slice(i_proj_start, i_proj_start + n_atoms * n_proj_atom)
        i_proj_start = proj_slice.stop
        # Set diagonal block for each atom:
        shape = (n_atoms, n_proj_atom, n_atoms, n_proj_atom)
        block = self.D_all[proj_slice, proj_slice].view(shape)
        block.diagonal(dim1=0, dim2=2).copy_(D_nlms[..., None])


def _update_pulay(ions: ions.Ions, basis: dft.electrons.Basis) -> torch.Tensor:
    "Update `ions.dEtot_drho_basis` and return Pulay correction."
    ions.dEtot_drho_basis = sum(
        n_ions_i * ps.dE_drho_basis(basis.ke_cutoff)
        for n_ions_i, ps in zip(ions.n_ions_type, ions.pseudopotentials)
    )
    return torch.tensor(
        ions.dEtot_drho_basis
        * (basis.n_ideal - basis.n_avg_weighted)
        / basis.lattice.volume,
        device=rc.device,
    )


class LocalPS:
    """Local pseudopotential energy term of total electron density."""

    need_n: bool = False
    need_sigma: bool = False
    need_lap: bool = False
    need_tau: bool = False

    def update(
        self,
        system: qimpy.dft.System,
        fields: dft.electrons.DensityFields,
        *,
        requires_grad: bool,
    ) -> None:
        rho_tilde = fields.n_tilde[0]
        system.energy["Eloc"] = (rho_tilde ^ system.ions.Vloc_tilde).detach()
        if requires_grad:
            fields.n_tilde.grad[0] += system.ions.Vloc_tilde

    def accumulate_geometry_grad(
        self,
        system: qimpy.dft.System,
        fields: dft.electrons.DensityFields,
    ) -> None:
        if system.ions.Vloc_tilde.requires_grad:
            system.ions.Vloc_tilde.grad += fields.n_tilde[0]
