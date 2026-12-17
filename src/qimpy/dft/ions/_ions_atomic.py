from __future__ import annotations

import torch

from qimpy import rc, dft
from qimpy.math import RadialFunction
from qimpy.math.quintic_spline import Interpolator
from qimpy.grid import Grid, FieldH
from qimpy.dft import ions


def get_atomic_orbital_index(self: ions.Ions, n_spinor: int) -> torch.Tensor:
    """Get ion index and quantum numbers of atomic orbitals for `n_spinor` components.
    The result is an n_orbitals x 5 integer tensor, with ion index as the first column.
    For non-spinorial pseudopotentials, the remaining columns are (n, l, m, 0)
    in non-spinorial calculations, and (n, l, m, 2m_s) in spinorial calculations.
    For spinorial pseudopotentials, the remaining columns are (n, l, 2j, 2m_j)."""
    n_psi_tot = self.n_atomic_orbitals(n_spinor)
    result = torch.empty((n_psi_tot, 5), dtype=torch.long, device=rc.device)
    i_psi_start = 0
    i_ion_start = 0
    for n_ions_i, ps in zip(self.n_ions_type, self.pseudopotentials):
        # Quantum numbers for a single ion (as integers):
        index_atom = ps.pqn_psi.get_index(n_spinor)
        # Repeat quantum numbers for all ions:
        n_psi_each = index_atom.shape[0]
        i_psi_stop = i_psi_start + n_ions_i * n_psi_each
        result_i = result[i_psi_start:i_psi_stop].view(n_ions_i, n_psi_each, 5)
        result_i[..., 1:] = index_atom[None]
        # Add ion indices:
        i_ion_stop = i_ion_start + n_ions_i
        result_i[..., 0] = torch.arange(
            i_ion_start, i_ion_stop, dtype=torch.long, device=rc.device
        )[:, None]
        # Update for next species:
        i_psi_start = i_psi_stop
        i_ion_start = i_ion_stop
    return result


def get_atomic_orbitals(
    self: ions.Ions,
    basis: dft.electrons.Basis,
    full_basis: bool = False,
    with_overlap: bool = False,
) -> dft.electrons.Wavefunction:
    """Get atomic orbitals (across all species) for specified `basis`.
    If `full_basis` is True, return orbitals on the full basis rather than the
    process-local basis slice (matching `get_projectors(..., full_basis=True)`).
    If `with_overlap` is True, return overlap-applied atomic orbitals `Opsi`."""
    psi = self._get_projectors(
        basis, get_psi=True, full_basis=full_basis, with_overlap=with_overlap
    )
    n_spinor = basis.n_spinor
    if n_spinor == 2:
        # Convert projectors to orbitals with spinor components:
        proj = psi.coeff
        n_spins, nk_mine, _, _, n_basis_each = proj.shape
        n_psi_tot = self.n_atomic_orbitals(n_spinor)
        psi_s = torch.empty(
            (n_spins, nk_mine, n_psi_tot, n_spinor, n_basis_each),
            dtype=torch.complex128,
            device=rc.device,
        )
        i_proj_start = 0
        i_psi_start = 0
        for n_ions_i, ps in zip(self.n_ions_type, self.pseudopotentials):
            # Slices of input projectors and output orbitals:
            n_proj_each = ps.n_orbital_projectors
            n_psi_each = ps.n_atomic_orbitals(n_spinor)
            i_proj_stop = i_proj_start + n_ions_i * n_proj_each
            i_psi_stop = i_psi_start + n_ions_i * n_psi_each
            proj_cur = proj[:, :, i_proj_start:i_proj_stop, 0]  # no spinor
            psi_cur = psi_s[:, :, i_psi_start:i_psi_stop]  # spinorial
            # Convert projectors to orbitals for this species:
            if ps.is_relativistic:
                proj_cur = proj_cur.view((nk_mine, n_ions_i, n_proj_each, n_basis_each))
                Ylm_to_spin_angle = ps.pqn_psi.get_spin_angle_transform()
                psi_cur[0] = torch.einsum(
                    "kipg, psb -> kibsg", proj_cur, Ylm_to_spin_angle
                ).flatten(1, 2)
            else:
                # Repeat twice as pure up and down spinorial orbitals:
                psi_cur.zero_()
                for i_spinor in range(n_spinor):
                    psi_cur[:, :, i_spinor::n_spinor, i_spinor] = proj_cur
            # Move to next species:
            i_proj_start = i_proj_stop
            i_psi_start = i_psi_stop
        return dft.electrons.Wavefunction(basis, coeff=psi_s)
    else:
        if basis.n_spins == 1:
            return psi  # no modifications needed compared to projectors
        else:  # basis.n_spins == 2:
            coeff_spin = psi.coeff.tile(2, 1, 1, 1, 1)  # repeat for spin
            return dft.electrons.Wavefunction(basis, coeff=coeff_spin)


def get_atomic_orbitals_grad(
    self: ions.Ions,
    orb_grad: dft.electrons.Wavefunction,
    with_overlap: bool = False,
) -> None:
    """Propagate gradient `orb_grad` w.r.t. atomic orbitals (from `get_atomic_orbitals`)
    to ionic forces (`positions.grad`) and lattice stress (`lattice.grad`).
    If `with_overlap` is True, `orb_grad` is w.r.t. overlap-applied orbitals `Opsi`."""
    if not (self.positions.requires_grad or self.lattice.requires_grad):
        return
    assert not orb_grad.band_division
    basis = orb_grad.basis
    n_spinor = basis.n_spinor
    _, nk_mine, _, _, n_basis_mine = orb_grad.coeff.shape
    if n_spinor == 2:
        proj_grad = torch.empty(
            (1, nk_mine, self.n_orbital_projectors, 1, n_basis_mine),
            dtype=torch.cdouble,
            device=rc.device,
        )
        i_proj_start = 0
        i_psi_start = 0
        for n_ions_i, ps in zip(self.n_ions_type, self.pseudopotentials):
            n_proj_each = ps.n_orbital_projectors
            n_psi_each = ps.n_atomic_orbitals(n_spinor)
            i_proj_stop = i_proj_start + n_ions_i * n_proj_each
            i_psi_stop = i_psi_start + n_ions_i * n_psi_each
            orb_cur = orb_grad.coeff[0, :, i_psi_start:i_psi_stop]
            if ps.is_relativistic:
                orb_cur = orb_cur.unflatten(1, (n_ions_i, n_psi_each))
                Ylm_to_spin_angle = ps.pqn_psi.get_spin_angle_transform()
                proj_cur = torch.einsum(
                    "kibsg, psb -> kipg", orb_cur, Ylm_to_spin_angle.conj()
                ).flatten(1, 2)
            else:
                proj_cur = orb_cur[:, 0::2, 0] + orb_cur[:, 1::2, 1]
            proj_grad[0, :, i_proj_start:i_proj_stop, 0] = proj_cur
            i_proj_start = i_proj_stop
            i_psi_start = i_psi_stop
    else:
        proj_grad = orb_grad.coeff.sum(dim=0, keepdim=True)

    psi = self._get_projectors(basis, get_psi=True, with_overlap=with_overlap)
    psi.grad = dft.electrons.Wavefunction(basis, coeff=proj_grad)
    self._projectors_grad(psi, is_psi=True, with_overlap=with_overlap)


def get_atomic_density(
    self: ions.Ions, grid: Grid, n_electrons: float, M_tot: torch.Tensor
) -> FieldH:
    """Get atomic reference density (for LCAO) on `grid`.
    The overall norm / charge of the generated density is set by `n_electrons`.
    The magnetization mode and overall magnitude is set by `M_tot`."""

    # Compute fractional electron number on each atom:
    Z = self.Z[self.types].to(torch.complex128)  # number of electrons on each atom
    N_frac = (
        torch.ones(self.n_ions, dtype=torch.complex128, device=rc.device)
        if (self.Q is None)
        else (1.0 - self.Q / Z)
    )
    N_frac += (n_electrons - N_frac @ Z) / self.Z_tot  # match overall electron count

    # Compute magnetization on each atom if needed:
    n_mag = M_tot.shape[0]
    if n_mag:
        if self.M is not None:
            if n_mag == 1:
                if len(self.M.shape) != 1:
                    raise ValueError(
                        "Per-ion magnetization must be a scalar in non-spinorial mode"
                    )
            else:  # n_mag == 3:
                if (len(self.M.shape) != 2) or (self.M.shape[1] != 3):
                    raise ValueError(
                        "Per-ion magnetization must be a 3-vector in spinorial mode"
                    )
            M = self.M.view((self.n_ions, n_mag))
        else:
            M = torch.zeros((self.n_ions, n_mag), device=M_tot.device)
        # Get fractional magnetization of each atom:
        M_frac = M / Z[:, None]
        if M_tot.norm().item():
            # Correct to match overall magnetization, if specified:
            M_frac += ((M_tot - M.sum(dim=0)) / self.Z_tot)[None, :]
        # Make sure fractional magnetization in range:
        M_frac_max = 0.9  # need some minority spin for numerical stability
        M_frac *= (M_frac_max / M_frac.norm(dim=1).clamp(min=M_frac_max))[:, None]

    # Collect density from each atom:
    n_densities = 1 + n_mag
    n = FieldH(grid, shape_batch=(n_densities,))
    iG = grid.get_mesh("H").to(torch.double)  # half-space
    G = ((iG @ grid.lattice.Gbasis.T) ** 2).sum(dim=-1).sqrt()
    Ginterp = Interpolator(G, RadialFunction.DG)
    for slice_i, ps in zip(self.slices, self.pseudopotentials):
        rho_i = Ginterp(ps.rho_atom.f_tilde_coeff / grid.lattice.volume)
        SF = self.translation_phase(iG, slice_i)
        n.data[0] += rho_i[0] * (SF @ N_frac[slice_i])
        if n_mag:
            n.data[1:] += rho_i * (SF @ M_frac[slice_i]).permute(3, 0, 1, 2)
    return n
