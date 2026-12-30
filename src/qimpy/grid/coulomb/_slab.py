from __future__ import annotations

import numpy as np
import torch

from qimpy import log
from qimpy.lattice import Lattice
from qimpy.grid import Grid
from ._cached import KernelCached, screened_periodic_kernel
from ._periodic import ewald_real_space, get_mesh


class KernelSlab(KernelCached):
    """Coulomb interactions between fields in a truncated Slab geometry."""

    i_dir: int  #: Truncated direction (zero-based indexing)

    def __init__(self, grid: Grid, i_dir: int, *, verbose: bool = True) -> None:
        """Initialize truncated coulomb calculation."""
        self.i_dir = i_dir
        super().__init__(grid)
        self._sync_cache()
        if verbose:
            log.info(
                f"  Coulomb kernel: 2D slab-truncated along axis {i_dir}"
                f" (half-thickness {self.radius:g} a0)"
            )

    @property
    def radius(self) -> float:
        """Truncation half-thickness along the slab normal."""
        return self.grid.lattice.Rbasis[:, self.i_dir].norm().item() * 0.5

    def _compute(
        self,
        *,
        is_complex: bool,
        dk_tensor: torch.Tensor | None,
        omega: float,
        need_stress: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        lattice = self.grid.lattice
        Gbasis = lattice.Gbasis
        half_L = self.radius
        z_hat = lattice.Rbasis[:, self.i_dir] / (2.0 * half_L)

        # Prepare fractional and Cartesian q, separating in-plane / perp components:
        iG = self.grid.get_mesh("G" if is_complex else "H").to(torch.double)
        iG_perp = iG[..., self.i_dir]
        q_in = (iG + dk_tensor) if (dk_tensor is not None) else iG
        if dk_tensor is not None:
            assert abs(float(dk_tensor[self.i_dir].item())) < 1.0e-8
        iG_plane = q_in.clone()
        iG_plane[..., self.i_dir] = 0.0
        q_vec = q_in @ Gbasis.T
        q_plane_vec = iG_plane @ Gbasis.T
        q_plane = q_plane_vec.norm(dim=-1)
        q_sq = q_vec.square().sum(dim=-1)

        if omega and (omega * half_L > 8.0):
            # Range-separated erfc(omega * r) negligible at slab boundary -> periodic
            return screened_periodic_kernel(q_vec, omega, need_stress)

        if omega:
            # Calculate screened kernel using Gauss-Legendre integration:
            max_iz = int(iG_perp.abs().max().item()) if iG_perp.numel() else 0
            n_quadrature = max(96, 2 * max_iz + 16, int(12 * omega * half_L) + 16)
            q_plane_var = q_plane.detach().requires_grad_(need_stress)
            half_L_var = torch.full_like(q_plane, half_L).requires_grad_(need_stress)
            with torch.enable_grad():
                kernel_var = _slab_screened_kernel(
                    q_plane_var, iG_perp, half_L_var, omega, n_quadrature
                )
                if not need_stress:
                    return kernel_var.detach(), None

                # Corresponding stress from autograd derivative of above:
                dK_dq_plane, dK_dhalf_L = torch.autograd.grad(
                    kernel_var.sum(), (q_plane_var, half_L_var)
                )
            kernel = kernel_var.detach()
            prefac_plane = torch.where(
                q_plane > 1.0e-12, -dK_dq_plane / q_plane.clamp(min=1.0e-12), 0.0
            )
            prefac_perp = half_L * dK_dhalf_L
            stress_kernel = torch.einsum(
                "..., ...a, ...b -> ab...", prefac_plane, q_plane_vec, q_plane_vec
            ) + torch.einsum("..., a, b -> ab...", prefac_perp, z_hat, z_hat)
            return kernel, stress_kernel

        # Unscreened analytic slab kernel:
        exp_cos = torch.exp(-q_plane * half_L) * torch.cos(np.pi * iG_perp)
        q_sq_inv = torch.where(q_sq == 0.0, 0.0, 1.0 / q_sq)
        kernel = (4 * np.pi) * (1.0 - exp_cos) * q_sq_inv
        kernel[q_sq == 0.0] = -2 * np.pi * (half_L**2)
        if not need_stress:
            return kernel, None

        # Corresponding stress kernel when needed:
        q_plane_inv = torch.where(q_plane == 0.0, 0.0, 1.0 / q_plane)
        q_perp_sq = (q_sq - q_plane.square()).clamp(min=0.0)
        combo = 2.0 * (1.0 - exp_cos) * q_sq_inv
        prefac_plane = (4 * np.pi) * q_sq_inv * (combo - exp_cos * half_L * q_plane_inv)
        prefac_perp = (
            (4 * np.pi) * q_sq_inv * (combo * q_perp_sq + half_L * exp_cos * q_plane)
        )
        prefac_perp = torch.where(q_sq == 0.0, -4 * np.pi * (half_L**2), prefac_perp)
        stress_kernel = torch.einsum(
            "..., ...a, ...b -> ab...", prefac_plane, q_plane_vec, q_plane_vec
        ) + torch.einsum("..., a, b -> ab...", prefac_perp, z_hat, z_hat)
        return kernel, stress_kernel


def _slab_screened_kernel(
    q_plane: torch.Tensor,
    i_perp: torch.Tensor,
    half_L: torch.Tensor,
    omega: float,
    n_quadrature: int,
) -> torch.Tensor:
    """Evaluate erfc-screened 2D slab kernel on `q_plane >= 0` and integer `i_perp`."""
    # Setup 1D Gauss-Legendre quadrature over z in [0, half_L]:
    u_np, w_np = np.polynomial.legendre.leggauss(n_quadrature)
    u = torch.from_numpy(0.5 * (u_np + 1.0)).to(
        dtype=torch.double, device=q_plane.device
    )
    w = torch.from_numpy(0.5 * w_np).to(dtype=torch.double, device=q_plane.device)
    z = half_L[..., None] * u
    cos_kz = torch.cos(np.pi * i_perp[..., None] * u)

    # Unscreened slab kernel (1/r part):
    qz = (np.pi / half_L) * i_perp
    q_sq = q_plane.square() + qz.square()
    v_unscreened = torch.where(
        q_sq > 0.0,
        (4 * np.pi)
        * (1.0 - torch.exp(-q_plane * half_L) * torch.cos(np.pi * i_perp))
        / q_sq.clamp(min=1.0e-300),
        -2 * np.pi * half_L.square(),
    )

    # Smooth screening correction (-erf(omega * r)/r part) for q_plane > 0:
    q_plane_safe = q_plane.clamp(min=1.0e-12)[..., None]
    u_plus = (0.5 / omega) * q_plane_safe + omega * z
    u_minus = (0.5 / omega) * q_plane_safe - omega * z
    gauss = torch.exp(
        (-0.25 / (omega * omega)) * q_plane_safe.square() - (omega * omega) * z.square()
    )
    term_p = gauss * torch.special.erfcx(u_plus)
    term_m = torch.where(
        u_minus >= 0.0,
        gauss * torch.special.erfcx(u_minus.clamp(min=0.0)),
        2.0 * torch.exp(-q_plane_safe * z)
        - gauss * torch.special.erfcx((-u_minus).clamp(min=0.0)),
    )
    delta_f_pos = (-np.pi / q_plane_safe) * (term_p + term_m)
    v_pos = v_unscreened + (2.0 * half_L) * (delta_f_pos * cos_kz * w).sum(dim=-1)

    # Direct integral for q_plane = 0:
    f_0 = (2 * np.pi) * (
        torch.exp(-(omega * omega) * z.square()) / (omega * np.sqrt(np.pi))
        - z * torch.erfc(omega * z)
    )
    v_qp0 = (2.0 * half_L) * (f_0 * cos_kz * w).sum(dim=-1)
    return torch.where(q_plane > 1.0e-12, v_pos, v_qp0)


class EwaldSlab:
    """Coulomb interactions between point charges in a truncated Slab geometry."""

    lattice: Lattice  #: Lattice associated with point charges
    i_dir: int  #: Truncated direction (zero-based indexing)
    area: float  #: Area of periodic dimensions
    sigma: float  #: Ewald range-separation parameter
    iR: torch.Tensor  #: Ewald real-space mesh points
    iG: torch.Tensor  #: Ewald reciprocal-space mesh points

    def __init__(self, lattice: Lattice, i_dir: int, *, verbose: bool = True) -> None:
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
        if verbose:
            log.info(
                f"  Ewald:  sigma: {self.sigma:f}"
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

        # Wrap positions around lattice center (matters only in truncated direction):
        pos = positions.detach()
        pos = pos - (pos - lattice.center).round()
        E = ewald_real_space(lattice, self.iR, pos, positions, Z, sigma)

        # Reciprocal-space energy:
        prefac = (np.pi / self.area) * Z[:, None] * Z[None, :]
        r12 = pos.view(-1, 1, 3) - pos.view(1, -1, 3)
        z12 = L_i * r12[..., self.i_dir]
        if z12.abs().max().item() >= 0.5 * L_i:
            raise ValueError(
                "Inter-atomic separation along slab normal exceeds half the cell length."
            )
        G_cart = self.iG @ lattice.Gbasis.T
        G = G_cart.norm(dim=-1)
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

        phase = (2 * np.pi) * torch.einsum("ijl, gl -> ijg", r12, self.iG)
        c = torch.cos(phase)

        z_term = exp_erfc_plus / G
        z_term_g0 = -z12 * torch.erf(z12 * eta) - eta_by_sqrt_pi * torch.exp(
            -eta_sq * z12.square()
        )
        E12 = torch.einsum("ij, ijl, ijl -> ", prefac, c, z_term)
        E12 += (prefac * z_term_g0).sum()
        E += E12

        # Reciprocal-space derivatives:
        if positions.requires_grad or lattice.requires_grad:
            exp_erfc_minus = exp_erfc_plus.swapaxes(0, 1)
            z_term_prime = exp_erfc_plus - exp_erfc_minus
            if positions.requires_grad:
                z_term_force = (exp_erfc_plus + exp_erfc_minus) / G
                s = torch.sin(phase)
                positions.grad += (2 * np.pi) * torch.einsum(
                    "ij, ijl, ijl, lm -> im", prefac, -s, z_term_force, self.iG
                )
                positions.grad[:, self.i_dir] += L_i * (
                    torch.einsum("ij, ijl, ijl -> i", prefac, c, z_term_prime)
                    - 2.0 * (prefac * torch.erf(z12 * eta)).sum(dim=1)
                )
            if lattice.requires_grad:
                E_RRT_zz = (
                    E12
                    + 0.5
                    * torch.einsum("ij, ijl, ijl, ij -> ", prefac, c, z_term_prime, z12)
                    - (prefac * torch.erf(z12 * eta) * z12).sum()
                )
                z_hat = lattice.Rbasis[:, self.i_dir] / L_i
                minus_z_term_G_by_G = (
                    z_term
                    - 0.5 * z12[..., None] * z_term_prime
                    + sigma * np.sqrt(2 / np.pi) * exp_gauss
                ) / G.square()
                lattice.grad += torch.einsum(
                    "ij, ijl, ijl, la, lb -> ab",
                    prefac,
                    c,
                    minus_z_term_G_by_G,
                    G_cart,
                    G_cart,
                )
                lattice.grad += E_RRT_zz * torch.outer(z_hat, z_hat)
                lattice.grad -= E12 * torch.eye(3, dtype=Z.dtype, device=Z.device)
        return E
