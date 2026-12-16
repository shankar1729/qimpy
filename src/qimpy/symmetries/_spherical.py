from __future__ import annotations
from functools import cache

import numpy as np
import torch

from qimpy import rc, symmetries
from qimpy.math import cis, spherical_harmonics as sh


def _spinor_rotations(rot_cart: torch.Tensor) -> torch.Tensor:
    """Compute SU(2) spinor rotation matrices (n_sym x 2 x 2) from `rot_cart`."""
    det = torch.linalg.det(rot_cart).view(-1, 1, 1)
    rot_proper = rot_cart * det  # spin is axial; inversion acts as identity on spinors

    # ZYZ Euler angles for each rotation:
    is_gimbal = rot_proper[:, 2, 2].abs() > (1.0 - 1e-7)
    alpha = torch.where(
        is_gimbal, 0.0, torch.atan2(rot_proper[:, 1, 2], -rot_proper[:, 0, 2])
    )
    beta = torch.where(
        is_gimbal,
        torch.where(rot_proper[:, 2, 2] > 0.0, 0.0, np.pi),
        torch.acos(torch.clamp(rot_proper[:, 2, 2], -1.0, 1.0)),
    )
    gamma = torch.where(
        is_gimbal,
        torch.atan2(-rot_proper[:, 1, 0], rot_proper[:, 1, 1]),
        torch.atan2(rot_proper[:, 2, 1], rot_proper[:, 2, 0]),
    )

    # Construct net spinor rotation = R_z(alpha) R_y(beta) R_z(gamma)
    cis_alpha = cis(0.5 * alpha)
    half_beta = 0.5 * beta
    cos_beta = torch.cos(half_beta)
    sin_beta = torch.sin(half_beta)
    cis_gamma = cis(0.5 * gamma)

    rot_spinor = torch.empty(
        (rot_cart.shape[0], 2, 2), dtype=torch.cdouble, device=rot_cart.device
    )
    rot_spinor[:, 0, 0] = cis_alpha * cos_beta * cis_gamma
    rot_spinor[:, 0, 1] = cis_alpha * sin_beta * cis_gamma.conj()
    rot_spinor[:, 1, 0] = -cis_alpha.conj() * sin_beta * cis_gamma
    rot_spinor[:, 1, 1] = cis_alpha.conj() * cos_beta * cis_gamma.conj()
    return rot_spinor


@cache
def get_spherical_matrices(
    self: symmetries.Symmetries,
    l: int,
    spinor: bool = False,
    relativistic: bool = False,
) -> torch.Tensor:
    """Get symmetry transformation matrices for angular momentum `l`.
    Returns an `(n_sym x dim x dim)` tensor where `dim` is `2*l + 1` when
    `spinor` is False (real `Ylm` basis) and `2 * (2*l + 1)` when `spinor` is True
    (`(m, s)` basis if `relativistic` is False, or `(j, m_j)` spin-angle basis
    in `(l - 1/2, l + 1/2)` order if `relativistic` is True).
    """
    if relativistic and not spinor:
        raise ValueError("Relativistic spin-angle basis requires spinor=True")
    if not (0 <= l <= sh.L_MAX):
        raise ValueError(f"Angular momentum l={l} outside supported [0, {sh.L_MAX}]")

    rot_cart = self.rot_cart
    if spinor:
        rot_l = self.get_spherical_matrices(l, spinor=False, relativistic=False)
        rot_spinor = self.rot_spinor
        # Kronecker product of l and spin rotations in combined (m, s) index order:
        result = torch.einsum(
            "smn, sST -> smSnT", rot_l.to(torch.cdouble), rot_spinor
        ).reshape(self.n_sym, 2 * (2 * l + 1), 2 * (2 * l + 1))
        if relativistic:
            C = rc.from_np(sh.get_Ylm_to_spin_angle(l))
            result = C.adjoint() @ result @ C
    elif l == 0:
        result = torch.ones((self.n_sym, 1, 1), dtype=torch.double, device=rc.device)
    else:
        # Linearly independent unit vectors chosen to keep B0 well-conditioned:
        m = np.arange(1, l + 1, dtype=float)
        phi = 2.0 / l
        theta = m * (2.0 / l)
        n_hat = np.zeros((2 * l + 1, 3), dtype=float)
        n_hat[0] = (0.0, 0.0, 1.0)
        n_hat[1::2, 0] = np.sin(theta)
        n_hat[1::2, 2] = np.cos(theta)
        n_hat[2::2, 0] = np.sin(theta) * np.cos(phi)
        n_hat[2::2, 1] = np.sin(theta) * np.sin(phi)
        n_hat[2::2, 2] = np.cos(theta)
        n_hat_t = rc.from_np(n_hat)

        lm_slice = slice(l**2, (l + 1) ** 2)
        B0 = sh.get_harmonics(l, n_hat_t)[lm_slice]  # (2l+1) x (2l+1)
        n_hat_rot = n_hat_t @ rot_cart.transpose(-2, -1)  # n_sym x (2l+1) x 3
        B_rot = sh.get_harmonics(l, n_hat_rot)[lm_slice].transpose(0, 1)
        # Solve B_rot = result @ B0:
        result = torch.linalg.solve(B0.T, B_rot.transpose(-2, -1)).transpose(-2, -1)

    return result


def symmetrize_spherical(
    self: symmetries.Symmetries,
    rho: torch.Tensor,
    atom_slice: slice,
    l: int,
    spinor: bool = False,
    relativistic: bool = False,
    use_k_inversion: bool = False,
) -> torch.Tensor:
    """Symmetrize per-atom density matrices `rho` of shape `(*batch, n_atoms, dim, dim)`
    for atoms selected by `atom_slice` and angular momentum `l`.
    If `use_k_inversion` is True, also enforce k-inversion symmetry (complex
    conjugation in non-spinorial mode, or spinor time-reversal in spinorial mode).
    """
    n_atoms = rho.shape[-3]
    if n_atoms == 0:
        return rho
    if use_k_inversion:
        if spinor:
            U_T = _time_reversal_spinor(l, relativistic).to(rho.dtype)
            rho = 0.5 * (rho + U_T.adjoint() @ rho.conj() @ U_T)
        else:
            rho = 0.5 * (rho + rho.conj())
    if self.n_sym == 1:
        return rho
    local_map = self.position_map[:, atom_slice] - (atom_slice.start or 0)
    assert (local_map >= 0).all() and (local_map < n_atoms).all()
    sym_l = self.get_spherical_matrices(l, spinor=spinor, relativistic=relativistic).to(
        rho.dtype
    )
    assert rho.shape[-2:] == sym_l.shape[-2:]
    rho_mapped = rho[..., local_map, :, :]  # (*batch, n_sym, n_atoms, dim, dim)
    sym_s = sym_l.unsqueeze(-3)  # (n_sym, 1, dim, dim)
    return (sym_s.adjoint() @ rho_mapped @ sym_s).mean(dim=-4)


@cache
def _time_reversal_spinor(l: int, relativistic: bool) -> torch.Tensor:
    """Spinorial time-reversal unitary matrix U_T for T(|psi>) = U_T |psi>*."""
    i_sigma_y = torch.tensor(
        [[0.0, 1.0], [-1.0, 0.0]], dtype=torch.cdouble, device=rc.device
    )
    U_T = torch.kron(
        torch.eye(2 * l + 1, dtype=torch.cdouble, device=rc.device), i_sigma_y
    )
    if relativistic:
        C = rc.from_np(sh.get_Ylm_to_spin_angle(l))
        U_T = C.adjoint() @ U_T @ C.conj()
    return U_T
