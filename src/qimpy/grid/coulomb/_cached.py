from __future__ import annotations
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch

from qimpy import rc
from qimpy.grid import FieldH, Grid
from qimpy.math import special


def screened_periodic_kernel(
    q_vec: torch.Tensor, omega: float, need_stress: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Evaluate closed-form erfc-screened Coulomb kernel `4*pi*(1 - exp(-q^2/(4*omega^2)))/q^2`."""
    q_sq = q_vec.square().sum(dim=-1)
    a = 0.25 / (omega * omega)
    minus_a_qsq = (-a) * q_sq
    kernel = (4.0 * np.pi * a) * special.expm1_by_x(minus_a_qsq)
    if not need_stress:
        return kernel, None
    stress_prefac = (8.0 * np.pi * (a * a)) * special.expm1_by_x_prime(minus_a_qsq)
    stress_kernel = torch.einsum(
        "..., ...a, ...b -> ab...", stress_prefac, q_vec, q_vec
    )
    return kernel, stress_kernel


class KernelCacheKey(NamedTuple):
    """Cache key for reciprocal-space Coulomb and stress kernels."""

    is_complex: bool
    delta_k: tuple[float, float, float] | None
    omega: float


class KernelCached:
    """Base class providing lazy caching and `Coulomb.Kernel` adapter."""

    grid: Grid
    G0_correction: float
    _kernels: dict[KernelCacheKey, torch.Tensor]
    _stress_kernels: dict[KernelCacheKey, torch.Tensor]
    _cached_Gbasis: torch.Tensor | None

    def __init__(self, grid: Grid, *, G0_correction: float = 0.0) -> None:
        self.grid = grid
        self.G0_correction = float(G0_correction)
        self._kernels = {}
        self._stress_kernels = {}
        self._cached_Gbasis = None

    def _on_lattice_update(self) -> None:
        """Hook called when `grid.lattice.Gbasis` changes."""

    def _sync_cache(self) -> None:
        if self.grid.lattice.Gbasis is not self._cached_Gbasis:
            self._kernels.clear()
            self._stress_kernels.clear()
            self._cached_Gbasis = self.grid.lattice.Gbasis
            self._on_lattice_update()

    @staticmethod
    def _normalize_dk(
        delta_k: Sequence[float] | torch.Tensor | None,
    ) -> tuple[tuple[float, float, float] | None, torch.Tensor | None]:
        if delta_k is None:
            return None, None
        dk_key = (float(delta_k[0]), float(delta_k[1]), float(delta_k[2]))
        if dk_key == (0.0, 0.0, 0.0):
            return None, None
        dk_tensor = (
            delta_k.to(dtype=torch.double, device=rc.device)
            if isinstance(delta_k, torch.Tensor)
            else torch.tensor(dk_key, dtype=torch.double, device=rc.device)
        )
        return dk_key, dk_tensor

    def _get_q_vectors(
        self, dk_tensor: torch.Tensor | None, is_complex: bool
    ) -> torch.Tensor:
        iG = self.grid.get_mesh("G" if is_complex else "H").to(torch.double)
        if dk_tensor is not None:
            iG = iG + dk_tensor
        return iG @ self.grid.lattice.Gbasis.T

    def _get_q0_mask(
        self, dk_tensor: torch.Tensor | None, is_complex: bool
    ) -> torch.Tensor | None:
        """Return local mask locating `iG + delta_k == 0`, or `None` if absent."""
        if dk_tensor is None:
            iG_target = torch.zeros(3, dtype=torch.int64, device=rc.device)
        else:
            iG_target_f = -dk_tensor.round()
            if (dk_tensor + iG_target_f).abs().max().item() >= 1.0e-8:
                return None
            iG_target = iG_target_f.to(torch.int64)
        iG = self.grid.get_mesh("G" if is_complex else "H")
        mask = (iG == iG_target).all(dim=-1)
        return mask if bool(mask.any()) else None

    def get_kernel(
        self,
        *,
        is_complex: bool = False,
        delta_k: Sequence[float] | torch.Tensor | None = None,
        omega: float = 0.0,
    ) -> torch.Tensor:
        """Return cached reciprocal-space kernel at `delta_k` and screening `omega`."""
        self._sync_cache()
        dk_key, dk_tensor = self._normalize_dk(delta_k)
        omega_val = float(omega)
        key = KernelCacheKey(is_complex, dk_key, omega_val)
        if (kernel := self._kernels.get(key)) is None:
            kernel, _ = self._compute(
                is_complex=is_complex,
                dk_tensor=dk_tensor,
                omega=omega_val,
                need_stress=False,
            )
            self._kernels[key] = kernel
        return kernel

    def get_stress_kernel(
        self,
        *,
        is_complex: bool = False,
        delta_k: Sequence[float] | torch.Tensor | None = None,
        omega: float = 0.0,
    ) -> torch.Tensor:
        """Return cached stress kernel at `delta_k` and screening `omega`."""
        self._sync_cache()
        dk_key, dk_tensor = self._normalize_dk(delta_k)
        omega_val = float(omega)
        key = KernelCacheKey(is_complex, dk_key, omega_val)
        if (stress_kernel := self._stress_kernels.get(key)) is None:
            kernel, stress_kernel = self._compute(
                is_complex=is_complex,
                dk_tensor=dk_tensor,
                omega=omega_val,
                need_stress=True,
            )
            assert stress_kernel is not None
            self._kernels.setdefault(key, kernel)
            self._stress_kernels[key] = stress_kernel
        return stress_kernel

    def _compute(
        self,
        *,
        is_complex: bool,
        dk_tensor: torch.Tensor | None,
        omega: float,
        need_stress: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError

    def __call__(self, rho: FieldH) -> FieldH:
        """Apply coulomb operator on charge density `rho`."""
        assert self.grid is rho.grid
        return rho.convolve(self.get_kernel(is_complex=False))

    def stress(self, rho1: FieldH, rho2: FieldH) -> torch.Tensor:
        """Return stress due to Coulomb interaction between `rho1` and `rho2`."""
        return rho1 ^ rho2.convolve(self.get_stress_kernel(is_complex=False))
