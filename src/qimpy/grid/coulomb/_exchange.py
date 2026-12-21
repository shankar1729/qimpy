from __future__ import annotations
from collections.abc import Sequence
from typing import Literal, get_args

import torch

from qimpy.grid import Embedder, FieldC, FieldR, Grid
from ._cached import KernelCached
from ._isolated import KernelIsolated, KernelSpherical

Regularization = Literal[
    "spherical-truncated",
    "wigner-seitz-truncated",
    "auxiliary-function",
    "probe-charge-ewald",
    "none",
]


class ExchangeKernel:
    """Regularized Coulomb kernel for exact-exchange pair densities."""

    grid: Grid  #: Wavefunction grid (before any embedding)
    k_size: tuple[int, int, int]  #: Full k-mesh dimensions
    regularization: Regularization  #: Regularization or truncation scheme
    omega: float  #: Range-separation parameter (0 for unscreened)
    embed: bool  #: Whether to embed non-periodic directions
    analytic: bool  #: Whether Coulomb uses analytic truncation
    radius: float  #: Explicit truncation radius if non-zero
    embedder: Embedder | None  #: Optional embedding to expanded grid
    kernel: KernelCached  #: Underlying reciprocal-space kernel
    _cached_Gbasis: torch.Tensor | None

    def __init__(
        self,
        *,
        grid: Grid,
        k_size: Sequence[int] = (1, 1, 1),
        regularization: Regularization = "spherical-truncated",
        omega: float = 0.0,
        embed: bool = False,
        analytic: bool = False,
        radius: float = 0.0,
    ) -> None:
        """Initialize regularized exchange kernel for `grid` and `k_size`."""
        valid = get_args(Regularization)
        if regularization not in valid:
            raise ValueError(
                f"Invalid exchange regularization {regularization!r}; expected one of {valid}"
            )
        self.grid = grid
        self.k_size = (int(k_size[0]), int(k_size[1]), int(k_size[2]))
        self.regularization = regularization
        self.omega = float(omega)
        self.embed = bool(embed)
        self.analytic = bool(analytic)
        self.radius = float(radius)
        self.update_lattice_dependent()

    def update_lattice_dependent(self) -> None:
        """Rebuild embedding and kernel when lattice vectors change."""
        grid = self.grid
        lattice = grid.lattice
        n_periodic = sum(lattice.periodic)
        if self.embed and (n_periodic < 3):
            for periodic_d, nk_d in zip(lattice.periodic, self.k_size):
                if (not periodic_d) and (nk_d != 1):
                    raise ValueError(
                        "Cannot use k-mesh sampling (>1) along embedded non-periodic axis"
                    )
            self.embedder = Embedder(grid)
            grid_kernel = self.embedder.grid_large
        else:
            self.embedder = None
            grid_kernel = grid

        if self.regularization == "spherical-truncated":
            self.kernel = KernelSpherical(
                grid_kernel, k_size=self.k_size, match_volume=True
            )
        elif self.regularization == "wigner-seitz-truncated":
            self.kernel = KernelIsolated(grid_kernel, k_size=self.k_size)
        else:
            raise NotImplementedError(
                f"Exchange regularization {self.regularization!r} not yet implemented"
            )
        self._cached_Gbasis = lattice.Gbasis

    def __call__(
        self,
        n_pair: FieldR | FieldC,
        delta_k: Sequence[float] | torch.Tensor | None = None,
    ) -> FieldR | FieldC:
        """Apply regularized exchange kernel to `n_pair` at wavevector `delta_k`."""
        assert self.grid is n_pair.grid
        if self.grid.lattice.Gbasis is not self._cached_Gbasis:
            self.update_lattice_dependent()
        n_pair_kernel = (
            self.embedder.expand(n_pair) if (self.embedder is not None) else n_pair
        )
        kernel_tilde = self.kernel.get_kernel(
            is_complex=n_pair_kernel.is_complex,
            delta_k=delta_k,
            omega=self.omega,
        )
        V_pair_kernel = n_pair_kernel.convolve(kernel_tilde)
        if self.embedder is not None:
            return self.embedder.shrink(V_pair_kernel)
        return V_pair_kernel
