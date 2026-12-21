from __future__ import annotations
from collections.abc import Sequence
import math

import numpy as np
import torch

from qimpy import log, rc
from qimpy.math import special
from qimpy.lattice import Lattice
from qimpy.grid import Grid, FieldH, FieldR


class KernelIsolated:
    """Coulomb interactions between fields with no periodicity: Wigner-Seitz version."""

    grid: Grid  #: Grid associated with fields for coulomb interaction
    _kernel: torch.Tensor  # Coulomb kernel
    _stress_kernel: torch.Tensor  # Lattice derivative kernel (only if compute_stress)
    G0_correction: float  #: G=0 correction to kernel for ion width

    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        self.G0_correction = 0.0

        # Determine optimal range separation for kernel calculation:
        lattice = grid.lattice
        ws = lattice.wigner_seitz_cell
        grid_shape_t = torch.tensor(grid.shape, device=rc.device)
        Gnyq = np.pi * (grid_shape_t / lattice.Rbasis.norm(dim=0)).min().item()
        sigma = np.sqrt(ws.in_radius() / Gnyq)
        log.info(f"Constructing isolated kernel with range separation width {sigma:.6}")

        # Construct real space part of kernel:
        r_vec = ws.wrap((grid.get_mesh("R") / grid_shape_t) @ lattice.Rbasis.T)
        r = r_vec.norm(dim=-1)
        eta = np.sqrt(0.5) / sigma
        kernel_real = special.erf_by_x(eta * r) * (eta * lattice.volume)
        self._kernel = (~FieldR(grid, data=kernel_real)).data.real
        if lattice.compute_stress:
            prime = special.erf_by_x_prime_by_x(eta * r) * ((eta**3) * lattice.volume)
            kernel_real = torch.einsum("..., ...a, ...b -> ab...", prime, r_vec, r_vec)
            self._stress_kernel = (~FieldR(grid, data=kernel_real)).data.real
            # Add volume derivative contribution to diagonal:
            self._stress_kernel.diagonal(dim1=0, dim2=1).add_(self._kernel[..., None])

        # Add reciprocal space part of kernel:
        G = grid.get_mesh("H").to(torch.double) @ grid.lattice.Gbasis.T
        minus_sigmaG_sq = (-0.5 * sigma**2) * G.square().sum(dim=-1)
        kernel_recip = (2 * np.pi * sigma**2) * special.expm1_by_x(minus_sigmaG_sq)
        self._kernel += kernel_recip
        if lattice.compute_stress:
            prime = (2 * np.pi * sigma**4) * special.expm1_by_x_prime(minus_sigmaG_sq)
            self._stress_kernel += torch.einsum("..., ...a, ...b -> ab...", prime, G, G)

    def __call__(self, rho: FieldH) -> FieldH:
        """Apply coulomb operator on charge density `rho`."""
        assert self.grid is rho.grid
        return rho.convolve(self._kernel)

    def stress(self, rho1: FieldH, rho2: FieldH) -> torch.Tensor:
        """Return stress due to Coulomb interaction between `rho1` and `rho2`."""
        return rho1 ^ rho2.convolve(self._stress_kernel)


class KernelSpherical:
    """Coulomb interactions with spherical truncation."""

    grid: Grid  #: Grid associated with fields for coulomb interaction
    k_size: tuple[int, int, int]  #: Supercell k-mesh dimensions
    match_volume: bool  #: Whether default radius matches supercell volume
    _radius_override: float  #: Explicit radius if non-zero
    _kernels: dict[tuple[bool, tuple[float, float, float] | None, float], torch.Tensor]
    _cached_Gbasis: torch.Tensor | None
    G0_correction: float  #: G=0 correction to kernel for ion width

    def __init__(
        self,
        grid: Grid,
        radius: float = 0.0,
        *,
        k_size: Sequence[int] = (1, 1, 1),
        match_volume: bool = False,
    ) -> None:
        """Initialize truncated spherical Coulomb kernel."""
        self.grid = grid
        self._radius_override = float(radius)
        self.k_size = (int(k_size[0]), int(k_size[1]), int(k_size[2]))
        self.match_volume = match_volume
        self.G0_correction = 0.0
        self._kernels = {}
        self._cached_Gbasis = None

        if self._radius_override and (not match_volume):
            Rc_max = grid.lattice.wigner_seitz_cell.in_radius()
            if not (0.0 < self._radius_override <= Rc_max):
                raise ValueError(
                    f"Spherical truncation radius {self._radius_override:g} must be in "
                    f"(0, {Rc_max:g}] bohrs (Wigner-Seitz cell in-radius)."
                )
            method = "specified"
        elif match_volume:
            method = "from supercell volume"
        else:
            method = "from Wigner-Seitz cell"
        log.info(f"Spherical truncated kernel with radius {self.radius:.5} ({method})")

    @property
    def radius(self) -> float:
        """Effective spherical truncation radius for current lattice."""
        if self._radius_override:
            return self._radius_override
        lattice = self.grid.lattice
        if self.match_volume:
            supercell_volume = lattice.volume * math.prod(self.k_size)
            return (3.0 * supercell_volume / (4.0 * np.pi)) ** (1.0 / 3)
        return lattice.wigner_seitz_cell.in_radius()

    def _sync_cache(self) -> None:
        if self.grid.lattice.Gbasis is not self._cached_Gbasis:
            self._kernels.clear()
            self._cached_Gbasis = self.grid.lattice.Gbasis

    def _get_q_vectors(
        self,
        delta_k: Sequence[float] | torch.Tensor | None,
        is_complex: bool,
    ) -> torch.Tensor:
        iG = self.grid.get_mesh("G" if is_complex else "H").to(torch.double)
        if delta_k is not None:
            dk = (
                delta_k
                if isinstance(delta_k, torch.Tensor)
                else torch.tensor(delta_k, dtype=torch.double, device=iG.device)
            )
            iG = iG + dk
        return iG @ self.grid.lattice.Gbasis.T

    def get_kernel(
        self,
        *,
        is_complex: bool = False,
        delta_k: Sequence[float] | torch.Tensor | None = None,
        omega: float = 0.0,
    ) -> torch.Tensor:
        """Return reciprocal-space kernel at optional `delta_k` and screening `omega`."""
        if omega:
            raise NotImplementedError("Screened spherical exchange kernel")
        self._sync_cache()
        dk_key = (
            None
            if delta_k is None
            else (
                float(delta_k[0]),
                float(delta_k[1]),
                float(delta_k[2]),
            )
        )
        key = (is_complex, dk_key, float(omega))
        if (kernel := self._kernels.get(key)) is None:
            radius = self.radius
            q = self._get_q_vectors(delta_k, is_complex).norm(dim=-1)
            j0 = special.jl_by_xl(0, 0.5 * radius * q)[0]
            kernel = (2 * np.pi * (radius**2)) * j0.square()
            self._kernels[key] = kernel
        return kernel

    def get_stress_kernel(
        self,
        *,
        is_complex: bool = False,
        delta_k: Sequence[float] | torch.Tensor | None = None,
        omega: float = 0.0,
    ) -> torch.Tensor:
        """Return reciprocal-space stress kernel at optional `delta_k` and `omega`."""
        if omega:
            raise NotImplementedError("Screened spherical exchange stress kernel")
        radius = self.radius
        q_vec = self._get_q_vectors(delta_k, is_complex)
        q = q_vec.norm(dim=-1)
        j0, j1_by_x = special.jl_by_xl(1, 0.5 * radius * q)
        stress_prefac = (np.pi * (radius**4)) * j0 * j1_by_x
        return torch.einsum("..., ...a, ...b -> ab...", stress_prefac, q_vec, q_vec)

    def __call__(self, rho: FieldH) -> FieldH:
        """Apply coulomb operator on charge density `rho`."""
        assert self.grid is rho.grid
        return rho.convolve(self.get_kernel(is_complex=False))

    def stress(self, rho1: FieldH, rho2: FieldH) -> torch.Tensor:
        """Return stress due to Coulomb interaction between `rho1` and `rho2`."""
        return rho1 ^ rho2.convolve(self.get_stress_kernel(is_complex=False))


class EwaldIsolated:
    """Coulomb interactions between point charges with no periodicity."""

    lattice: Lattice  #: Lattice associated with point charges

    def __init__(self, lattice: Lattice) -> None:
        self.lattice = lattice

    def __call__(self, positions: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        if (not len(positions)) or (not Z.any()):
            return torch.tensor(0.0, dtype=Z.dtype, device=Z.device)
        lattice = self.lattice
        Rbasis = lattice.Rbasis
        ws = lattice.wigner_seitz_cell
        r_pos = ws.wrap((positions.detach() - lattice.center) @ Rbasis.T)
        r_vec = r_pos[:, None, :] - r_pos[None, :, :]  # Cartesian pair separations
        if ws.boundary_distance(r_vec).max().item() >= 0.0:
            raise ValueError("Inter-atomic separation exceeds Wigner-Seitz cell.")
        r = r_vec.norm(dim=-1)
        r_inv = torch.where(r == 0, 0, 1 / r)
        ZZ_by_r = Z[:, None] * r_inv * Z
        E = 0.5 * ZZ_by_r.sum()

        # Optional derivatives:
        ZZ_by_r3 = ZZ_by_r * r_inv.square()
        if positions.requires_grad:
            positions.grad += -torch.einsum("ij, ija -> ia", ZZ_by_r3, r_vec @ Rbasis)
        if lattice.requires_grad:
            stress = 0.5 * torch.einsum("ij, ija, ijb -> ab", ZZ_by_r3, r_vec, r_vec)
            lattice.grad -= stress
        return E
