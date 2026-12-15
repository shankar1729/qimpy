from __future__ import annotations

import numpy as np
import torch

from qimpy import log, rc
from qimpy.math import abs_squared
from qimpy.math.special import TWO_BY_SQRT_PI
from qimpy.lattice import Lattice
from qimpy.grid import Grid, FieldH, coulomb


class KernelPeriodic:
    """Coulomb interactions between fields in a periodic geometry."""

    grid: Grid  #: Grid associated with fields for coulomb interaction
    _kernel: torch.Tensor  #: Cached coulomb kernel
    G0_correction: float  #: G=0 correction to kernel for ion width

    def __init__(self, grid: Grid, ion_width: float) -> None:
        self.grid = grid
        G = self.grid.get_mesh("H").to(torch.double) @ self.grid.lattice.Gbasis.T
        Gsq = G.square().sum(dim=-1)
        self._kernel = torch.where(Gsq == 0.0, 0.0, (4 * np.pi) / Gsq)
        self.G0_correction = 4 * np.pi * (-0.5 * (ion_width**2))

    def __call__(self, rho: FieldH) -> FieldH:
        """Apply coulomb operator on charge density `rho`."""
        assert self.grid is rho.grid
        return rho.convolve(self._kernel)

    def stress(self, rho1: FieldH, rho2: FieldH) -> torch.Tensor:
        """Return stress due to Coulomb interaction between `rho1` and `rho2`.
        The result has dimensions of energy, appropriate for adding to `lattice.grad`.
        """
        G = self.grid.get_mesh("H").to(torch.double) @ self.grid.lattice.Gbasis.T
        Gsq = G.square().sum(dim=-1)
        stress_prefac = torch.where(Gsq == 0.0, 0.0, (8 * np.pi) / Gsq.square())
        stress_kernel = torch.einsum("..., ...a, ...b -> ab...", stress_prefac, G, G)
        return rho1 ^ rho2.convolve(stress_kernel)


class EwaldPeriodic:
    """Coulomb interactions between point charges in a periodic geometry."""

    lattice: Lattice  #: Lattice associated with point charges
    sigma: float  #: Ewald range-separation parameter
    iR: torch.Tensor  #: Ewald real-space mesh points
    iG: torch.Tensor  #: Ewald reciprocal-space mesh points

    def __init__(self, lattice: Lattice, n_ions: int) -> None:
        self.lattice = lattice

        # Determine optimum gaussian width for Ewald sums:
        # Uses fact that number of reciprocal cells is proportional to lattice
        # volume and number of real space cells inversely proportional to it.
        # Also accounts for real space cost ~ Natoms^2/cell,
        # while reciprocal space cost ~ Natoms/cell.
        self.sigma = (lattice.volume**2 / ((2 * np.pi) ** 3 * max(1, n_ions))) ** (
            1.0 / 6
        )

        # Create real and reciprocal space meshes:
        self.iR = get_mesh(
            self.sigma,
            lattice.Rbasis,
            lattice.Gbasis,
            lattice.periodic,
            include_margin=True,
            exclude_zero=False,
        )
        self.iG = get_mesh(
            1.0 / self.sigma,  # flip sigma <-> 1/sigma for reciprocal
            lattice.Gbasis,  # flip R <-> G for reciprocal
            lattice.Rbasis,  # flip R <-> G for reciprocal
            lattice.periodic,
            include_margin=False,
            exclude_zero=True,
        )
        log.info(
            f"Ewald:  sigma: {self.sigma:f}"
            f"  nR: {self.iR.shape[0]}  nG: {self.iG.shape[0]}"
        )

    def __call__(self, positions: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        if (not len(positions)) or (not Z.any()):
            return torch.tensor(0.0, dtype=Z.dtype, device=Z.device)
        sigma = self.sigma
        sigma_sq = sigma**2
        eta = np.sqrt(0.5) / sigma
        lattice = self.lattice

        # Position independent terms:
        Ztot_sq = Z.sum().square()
        Zsq_tot = Z.square().sum()
        E_Gzero = 0.5 * ((4 * np.pi) * (-0.5 * sigma_sq * Ztot_sq) / lattice.volume)
        E_self = 0.5 * (-Zsq_tot * eta * TWO_BY_SQRT_PI)
        E = E_Gzero + E_self
        if lattice.requires_grad:
            lattice.grad -= E_Gzero * torch.eye(3, device=Z.device)

        # Real-space energy:
        r_cut = 1e-6  # cutoff to detect self-term
        pos = positions.detach()
        pos = pos - torch.floor(0.5 + pos)  # in [-0.5,0.5)
        x = self.iR.view(1, 1, -1, 3) + (pos.view(-1, 1, 1, 3) - pos.view(1, -1, 1, 3))
        r_vec = x @ lattice.Rbasis.T  # Cartesian separations for all pairs
        r = r_vec.norm(dim=-1)
        r[r < r_cut] = coulomb.N_SIGMAS_PER_WIDTH * sigma
        Zprod = Z.view(-1, 1, 1) * Z.view(1, -1, 1)
        Eterm = Zprod * torch.erfc(eta * r) / r
        E += 0.5 * Eterm.sum()

        # Real-space derivatives:
        if positions.requires_grad or lattice.requires_grad:
            r_sq = r.square()
            gauss_term = eta * TWO_BY_SQRT_PI * Zprod * torch.exp((-(eta**2)) * r_sq)
            E_r_by_r = -(Eterm + gauss_term) / r_sq  # (dE/dr)/r
            if positions.requires_grad:
                positions.grad += torch.einsum(
                    "ijr, ijra -> ia", E_r_by_r, r_vec @ lattice.Rbasis
                )
            if lattice.requires_grad:
                lattice.grad += 0.5 * torch.einsum(
                    "ijr, ijra, ijrb -> ab", E_r_by_r, r_vec, r_vec
                )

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
