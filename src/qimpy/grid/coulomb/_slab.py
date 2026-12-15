from __future__ import annotations

import numpy as np
import torch

from qimpy import log
from qimpy.math.special import TWO_BY_SQRT_PI
from qimpy.lattice import Lattice
from qimpy.grid import Grid, FieldH, coulomb
from ._periodic import get_mesh


class KernelSlab:
    """Coulomb interactions between fields in a truncated Slab geometry."""

    grid: Grid
    i_dir: int  # Truncated direction (zero-based indexing)
    radius: float  # Range of truncation (always = half the truncated direction)
    _kernel: torch.Tensor  # Coulomb kernel
    G0_correction: float  #: G=0 correction to kernel for ion width

    def __init__(self, grid: Grid, i_dir: int) -> None:
        """Initialize truncated coulomb calculation"""
        self.grid = grid
        self.i_dir = i_dir
        self.radius = grid.lattice.Rbasis[:, i_dir].norm().item() * 0.5
        Gsq, iG_perp, iG_plane = self._get_G_components(i_dir)
        G_plane = (iG_plane @ grid.lattice.Gbasis.T).norm(dim=-1)
        aniso = 1 - torch.exp(-G_plane * self.radius) * torch.cos(np.pi * iG_perp)
        self._kernel = (4 * np.pi) * aniso / Gsq
        self._kernel[Gsq == 0.0] = -2 * np.pi * self.radius**2  # regularization
        self.G0_correction = 0.0

    def __call__(self, rho: FieldH) -> FieldH:
        """Apply coulomb operator on charge density `rho`."""
        assert self.grid is rho.grid
        return rho.convolve(self._kernel)

    def stress(self, rho1: FieldH, rho2: FieldH) -> torch.Tensor:
        radius = self.radius
        Gbasis = self.grid.lattice.Gbasis
        Gsq, iG_perp, iG_plane = self._get_G_components(self.i_dir)
        Gsq_inv = torch.where(Gsq == 0.0, 0.0, 1 / Gsq)
        G_plane = (iG_plane @ Gbasis.T).norm(dim=-1)
        G_plane_inv = torch.where(G_plane == 0.0, 0.0, 1 / G_plane)

        # Compute planar part of stress kernel in fractional coordinates:
        exp_cos = torch.exp(-G_plane * radius) * torch.cos(np.pi * iG_perp)
        combo = 2 * (1 - exp_cos) * Gsq_inv
        prefac = (4 * np.pi) * Gsq_inv * (combo - exp_cos * radius * G_plane_inv)
        kernel = torch.einsum("..., ...a, ...b -> ab...", prefac, iG_plane, iG_plane)

        # Set normal component:
        R_by_Gi_sq = radius / Gbasis[..., self.i_dir].square().sum().item()
        prefac = Gsq_inv * (combo * iG_perp.square() + R_by_Gi_sq * exp_cos * G_plane)
        prefac[Gsq == 0.0] = -(radius * R_by_Gi_sq)
        kernel[self.i_dir, self.i_dir] = (4 * np.pi) * prefac

        # Convert to Cartesian:
        stress_kernel = torch.einsum("ab..., ca, db -> cd...", kernel, Gbasis, Gbasis)
        return rho1 ^ rho2.convolve(stress_kernel)

    def _get_G_components(
        self, i_dir: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate Gsq, iG_perp and iG_plane."""
        iG = self.grid.get_mesh("H").to(torch.double)
        Gsq = (iG @ self.grid.lattice.Gbasis.T).square().sum(dim=-1)
        iG_perp = iG[..., i_dir].clone()  # separate out slab normal direction
        iG[..., i_dir] = 0.0  # now project it out, so that iG = iG_plane
        return Gsq, iG_perp, iG


class EwaldSlab:
    """Coulomb interactions between point charges in a truncated Slab geometry."""

    lattice: Lattice
    i_dir: int  # Truncated direction (zero-based indexing)
    area: float  #: Area of periodic dimensions
    sigma: float  #: Ewald range-separation parameter
    iR: torch.Tensor  #: Ewald real-space mesh points
    iG: torch.Tensor  #: Ewald reciprocal-space mesh points

    def __init__(self, lattice: Lattice, i_dir: int) -> None:
        self.lattice = lattice
        self.i_dir = i_dir
        self.area = lattice.volume / lattice.Rbasis[:, i_dir].norm().item()

        # Determine optimum gaussian width for 2D Ewald sums:
        # The number of reciprocal cells scales with area and real space ones as 1/area.
        # Also accounts for the reciprocal sum having 5 times as many special function
        # calls per term as the real space sum.
        self.sigma = (5 * (self.area / (2 * np.pi)) ** 2) ** (1.0 / 4)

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
        lattice = self.lattice
        L_i = lattice.volume / self.area  # length along truncated direction
        sigma = self.sigma
        sigma_sq = sigma**2
        eta = np.sqrt(0.5) / sigma
        eta_sq = eta**2
        eta_by_sqrt_pi = 1 / (eta * np.sqrt(np.pi))

        # Position independent self-energy term:
        E = 0.5 * (-Z.square().sum() * eta * TWO_BY_SQRT_PI)

        # Wrap positions around lattice center (matters only in truncated direction):
        pos = positions - (positions - lattice.center).round()

        # Real-space energy:
        r_cut = 1e-6  # cutoff to detect self-term
        x = self.iR.view(1, 1, -1, 3) + (pos.view(-1, 1, 1, 3) - pos.view(1, -1, 1, 3))
        r_vec = x @ lattice.Rbasis.T  # Cartesian separations for all pairs
        r = r_vec.norm(dim=-1)
        r[torch.where(r < r_cut)] = coulomb.N_SIGMAS_PER_WIDTH * sigma
        Zprod = Z.view(-1, 1, 1) * Z.view(1, -1, 1)
        Eterm = Zprod * torch.erfc(eta * r) / r
        E += 0.5 * Eterm.sum()

        # Real-space derivatives:
        if positions.requires_grad or lattice.requires_grad:
            r_sq = r.square()
            gauss_term = (eta * TWO_BY_SQRT_PI) * torch.exp(-eta_sq * r_sq) * Zprod
            E_r_by_r = -(Eterm + gauss_term) / r_sq
            if positions.requires_grad:
                positions.grad += torch.einsum(
                    "ijr, ijra -> ia", E_r_by_r, r_vec @ lattice.Rbasis
                )
            if lattice.requires_grad:
                lattice.grad += 0.5 * torch.einsum(
                    "ijr, ijra, ijrb -> ab", E_r_by_r, r_vec, r_vec
                )

        # Reciprocal-space energy:
        prefac = Zprod[..., 0] * np.pi / self.area
        r12 = pos.view(-1, 1, 3) - pos.view(1, -1, 3)
        z12 = L_i * r12[..., self.i_dir]
        if z12.abs().max().item() >= 0.5 * L_i:
            raise ValueError(
                "Inter-atomic separation along slab normal exceeds half the cell length."
            )
        G = ((self.iG @ lattice.Gbasis.T).square().sum(dim=-1)).sqrt()

        Gz = z12[..., None] * G[None, None, :]
        exp_gauss = torch.exp(
            -0.5 * sigma_sq * G.square()[None, None, :]
            - eta_sq * z12.square()[..., None]
        )
        u_plus = eta * (sigma_sq * G[None, None, :] + z12[..., None])
        exp_erfc_plus = torch.where(
            u_plus >= 0.0,
            exp_gauss * torch.special.erfcx(u_plus.clamp(min=0.0)),
            torch.exp(Gz.clamp(max=0.0)) * torch.erfc(u_plus),
        )
        exp_erfc_minus = exp_erfc_plus.swapaxes(0, 1)

        c = torch.cos(2 * np.pi * torch.einsum("ijl, gl -> ijg", r12, self.iG))
        s = torch.sin(2 * np.pi * torch.einsum("ijl, gl -> ijg", r12, self.iG))

        zTerm = exp_erfc_plus / G
        zTermG0 = -z12 * torch.erf(z12 * eta) - eta_by_sqrt_pi * torch.exp(
            -eta_sq * z12 * z12
        )
        zTerm_force = (exp_erfc_plus + exp_erfc_minus) / G
        zTerm_prime = exp_erfc_plus - exp_erfc_minus

        E12 = torch.einsum("ij, ijl, ijl-> ", prefac, c, zTerm)
        E12 += (prefac * zTermG0).sum()
        E += E12

        # Reciprocal-space derivatives:
        E12_r12 = (
            2
            * np.pi
            * torch.einsum("ij, ijl, ijl, lm -> im ", prefac, -s, zTerm_force, self.iG)
        )
        E12_r12[:, self.i_dir] += L_i * torch.einsum(
            "ij, ijl, ijl -> i", prefac, c, zTerm_prime
        )
        E12_r12[:, self.i_dir] += L_i * torch.einsum(
            "ij, ij -> i", prefac, -2 * torch.erf(z12 * eta)
        )

        if positions.requires_grad:
            positions.grad += E12_r12
        if lattice.requires_grad:
            E_RRTzz = (
                E12
                + 0.5
                * torch.einsum("ij, ijl, ijl, ij -> ", prefac, c, zTerm_prime, z12)
                - torch.einsum("ij, ij, ij -> ", prefac, torch.erf(z12 * eta), z12)
            )
            z_hat = lattice.Rbasis[:, self.i_dir] / L_i
            minus_zTerm_G_by_G_1 = torch.einsum("ijl, l -> ijl", zTerm, 1 / G**2)
            minus_zTerm_G_by_G_2 = -torch.einsum(
                "ij, ijl, l -> ijl", z12, zTerm_prime / 2, 1 / G**2
            )
            minus_zTerm_G_by_G_3 = sigma * np.sqrt(2 / np.pi) / G.square() * exp_gauss
            minus_zTerm_G_by_G = (
                minus_zTerm_G_by_G_1 + minus_zTerm_G_by_G_2 + minus_zTerm_G_by_G_3
            )
            reciprocal_sum_stress_nonvol = torch.einsum(
                "ij, ijl, ijl, la, lb -> ab",
                prefac,
                c,
                minus_zTerm_G_by_G,
                self.iG @ lattice.Gbasis.T,
                self.iG @ lattice.Gbasis.T,
            )
            reciprocal_sum_stress_nonvol += E_RRTzz * torch.outer(z_hat, z_hat)

            reciprocal_sum_stress_vol = -E12 * torch.eye(
                3, dtype=Z.dtype, device=Z.device
            )
            lattice.grad += reciprocal_sum_stress_vol
            lattice.grad += reciprocal_sum_stress_nonvol
        return E
