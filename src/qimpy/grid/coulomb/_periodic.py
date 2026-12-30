from __future__ import annotations

import numpy as np
import torch

from qimpy import log, rc
from qimpy.math import abs_squared
from qimpy.math.special import TWO_BY_SQRT_PI
from qimpy.lattice import Lattice
from qimpy.grid import Grid, coulomb
from ._cached import KernelCached, screened_periodic_kernel


class KernelPeriodic(KernelCached):
    """Coulomb interactions between fields in a periodic geometry."""

    def __init__(
        self, grid: Grid, ion_width: float = 0.0, *, verbose: bool = True
    ) -> None:
        super().__init__(grid, G0_correction=4 * np.pi * (-0.5 * (ion_width**2)))
        if verbose:
            log.info("  Coulomb kernel: 3D periodic")

    def _compute(
        self,
        *,
        is_complex: bool,
        dk_tensor: torch.Tensor | None,
        omega: float,
        need_stress: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        q_vec = self._get_q_vectors(dk_tensor, is_complex)
        if omega:
            return screened_periodic_kernel(q_vec, omega, need_stress)

        q_sq = q_vec.square().sum(dim=-1)
        q_sq_inv = torch.where(q_sq == 0.0, 0.0, 1.0 / q_sq)
        kernel = (4 * np.pi) * q_sq_inv
        if not need_stress:
            return kernel, None
        stress_prefac = (8 * np.pi) * q_sq_inv.square()
        stress_kernel = torch.einsum(
            "..., ...a, ...b -> ab...", stress_prefac, q_vec, q_vec
        )
        return kernel, stress_kernel


class EwaldPeriodic:
    """Coulomb interactions between point charges in a periodic geometry."""

    lattice: Lattice  #: Lattice associated with point charges
    sigma: float  #: Ewald range-separation parameter
    iR: torch.Tensor  #: Ewald real-space mesh points
    iG: torch.Tensor  #: Ewald reciprocal-space mesh points

    def __init__(self, lattice: Lattice, n_ions: int, *, verbose: bool = True) -> None:
        self.lattice = lattice

        # Determine optimum gaussian width for Ewald sums:
        # Uses fact that number of reciprocal cells is proportional to lattice
        # volume and number of real space cells inversely proportional to it.
        # Also accounts for real space cost ~ Natoms^2/cell,
        # while reciprocal space cost ~ Natoms/cell.
        self.sigma = (lattice.volume**2 / ((2 * np.pi) ** 3 * max(1, n_ions))) ** (
            1.0 / 6
        )

        # Create 3D-periodic real and reciprocal space meshes (even when used via EwaldEmbed):
        periodic_all = (True, True, True)
        self.iR = get_mesh(
            self.sigma,
            lattice.Rbasis,
            lattice.Gbasis,
            periodic_all,
            include_margin=True,
            exclude_zero=False,
        )
        self.iG = get_mesh(
            1.0 / self.sigma,  # flip sigma <-> 1/sigma for reciprocal
            lattice.Gbasis,  # flip R <-> G for reciprocal
            lattice.Rbasis,  # flip R <-> G for reciprocal
            periodic_all,
            include_margin=False,
            exclude_zero=True,
        )
        if verbose:
            log.info(
                f"  Ewald:  sigma: {self.sigma:f}"
                f"  nR: {self.iR.shape[0]}  nG: {self.iG.shape[0]}"
            )

    def __call__(self, positions: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        if (not len(positions)) or (not Z.any()):
            return torch.tensor(0.0, dtype=Z.dtype, device=Z.device)
        sigma = self.sigma
        sigma_sq = sigma**2
        lattice = self.lattice

        # Position independent G=0 term:
        E_Gzero = (
            0.5 * (4 * np.pi) * (-0.5 * sigma_sq * Z.sum().square()) / lattice.volume
        )
        E = E_Gzero
        if lattice.requires_grad:
            lattice.grad -= E_Gzero * torch.eye(3, device=Z.device)

        # Wrap positions and add self + real-space Ewald energy:
        pos = positions.detach()
        pos = pos - torch.floor(0.5 + pos)  # in [-0.5,0.5)
        E += ewald_real_space(lattice, self.iR, pos, positions, Z, sigma)

        # Reciprocal-space energy:
        Sf = torch.exp((-2j * np.pi) * (self.iG @ pos.T))  # Translation phases
        SfZ = (Sf * Z[None, :]).sum(dim=-1)  # Charge structure factor
        G = self.iG @ lattice.Gbasis.T
        Gsq = G.square().sum(dim=-1)
        Eterm = (4 * np.pi / lattice.volume) * torch.exp((-0.5 * sigma_sq) * Gsq) / Gsq
        Erecip = 0.5 * (Eterm @ abs_squared(SfZ))
        E += Erecip

        # Reciprocal-space derivatives:
        if positions.requires_grad:
            Sf_grad = (((Eterm * SfZ).conj()[:, None] * Sf).imag * Z[None, :]).T
            positions.grad += (2 * np.pi) * Sf_grad @ self.iG
        if lattice.requires_grad:
            stress_term = abs_squared(SfZ) * Eterm * (sigma_sq + 2.0 / Gsq)
            lattice.grad += 0.5 * torch.einsum("g, ga, gb -> ab", stress_term, G, G)
            lattice.grad -= Erecip * torch.eye(3, device=Z.device)
        return E


def ewald_real_space(
    lattice: Lattice,
    iR: torch.Tensor,
    pos: torch.Tensor,
    positions: torch.Tensor,
    Z: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Compute self-energy and real-space Ewald sum, accumulating gradients."""
    eta = np.sqrt(0.5) / sigma
    Zprod = Z[:, None] * Z[None, :]
    E = -0.5 * Z.square().sum() * eta * TWO_BY_SQRT_PI

    r_cut = 1e-6  # cutoff to detect self-term
    x = iR[None, None, :, :] + (pos[:, None, None, :] - pos[None, :, None, :])
    r_vec = x @ lattice.Rbasis.T  # Cartesian separations for all pairs
    r = r_vec.norm(dim=-1)
    r[r < r_cut] = coulomb.N_SIGMAS_PER_WIDTH * sigma
    Eterm = Zprod[..., None] * torch.erfc(eta * r) / r
    E += 0.5 * Eterm.sum()

    if positions.requires_grad or lattice.requires_grad:
        r_sq = r.square()
        gauss_term = (
            eta * TWO_BY_SQRT_PI * Zprod[..., None] * torch.exp((-(eta**2)) * r_sq)
        )
        E_r_by_r = -(Eterm + gauss_term) / r_sq  # (dE/dr)/r
        if positions.requires_grad:
            positions.grad += torch.einsum(
                "ijr, ijra -> ia", E_r_by_r, r_vec @ lattice.Rbasis
            )
        if lattice.requires_grad:
            lattice.grad += 0.5 * torch.einsum(
                "ijr, ijra, ijrb -> ab", E_r_by_r, r_vec, r_vec
            )
    return E


# Compute Ewald real and reciprocal meshes:
def get_mesh(
    sigma: float,
    Rbasis: torch.Tensor,
    Gbasis: torch.Tensor,
    periodic: tuple[bool, bool, bool],
    include_margin: bool,
    exclude_zero: bool,
) -> torch.Tensor:
    """Create mesh to cover non-negligible terms of Gaussian with width `sigma`.
    The mesh is integral in the coordinates specified by `Rbasis`,
    with `Gbasis` being the corresponding reciprocal basis.
    Mesh only spans directions that have `periodic` set to True.
    Negligible is defined at double precision using `N_SIGMAS_PER_WIDTH`.
    Optionally, include a margin of 1 in grid units if `include_margin`.
    Optionally, exclude the zero (origin) point if `exclude_zero`."""
    Rcut = coulomb.N_SIGMAS_PER_WIDTH * sigma

    # Create parallelopiped mesh:
    R_length_inv = rc.to_np(Gbasis.norm(dim=0)) / (2 * np.pi)
    Ncut = np.where(periodic, 1 + np.ceil(Rcut * R_length_inv).astype(int), 0)
    iR_grids = tuple(
        torch.arange(-N, N + 1, device=Rbasis.device, dtype=torch.double) for N in Ncut
    )
    iR = torch.stack(torch.meshgrid(*iR_grids, indexing="ij")).flatten(1).T
    if exclude_zero:
        iR = iR[torch.where(iR.abs().sum(dim=-1))[0]]

    # Add margin mesh:
    margin_grids = [
        torch.tensor(
            [-1, 0, +1] if (include_margin and periodic_i) else [0],
            device=Rbasis.device,
        )
        for periodic_i in periodic
    ]
    i_margin = torch.stack(torch.meshgrid(*margin_grids, indexing="ij")).flatten(1).T
    iR_margin = iR[None, ...] + i_margin[:, None, :]

    # Select points within Rcut (including margin):
    RmagMin = (iR_margin @ Rbasis.T).norm(dim=-1).min(dim=0)[0]
    return iR[torch.where(RmagMin <= Rcut)[0]]
