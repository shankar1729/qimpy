from __future__ import annotations

import numpy as np
import torch

from qimpy.lattice import Lattice
from qimpy.grid import Grid, FieldH, coulomb


class KernelIsolated:
    """Coulomb interactions between fields with no periodicity: Wigner-Seitz version."""

    grid: Grid
    _kernel: torch.Tensor  # Coulomb kernel
    G0_correction: float  #: G=0 correction to kernel for ion width

    def __init__(self, coul: coulomb.Coulomb, grid: Grid) -> None:
        self.grid = grid
        self.G0_correction = 0.0
        raise NotImplementedError

    def __call__(self, rho: FieldH) -> FieldH:
        assert self.grid is rho.grid
        raise NotImplementedError

    def stress(self, rho1: FieldH, rho2: FieldH) -> torch.Tensor:
        raise NotImplementedError


class KernelSpherical:
    """Coulomb interactions between fields with no periodicity: analytical version."""

    grid: Grid
    radius: float
    _kernel: torch.Tensor  # Coulomb kernel
    G0_correction: float  #: G=0 correction to kernel for ion width

    def __init__(self, coul: coulomb.Coulomb, grid: Grid) -> None:
        """Initialize truncated coulomb calculation"""
        self.grid = grid
        if coul.radius:
            self.radius = coul.radius
        else:
            raise NotImplementedError  # TODO: determine in-radius
        iG = grid.get_mesh("H").to(torch.double)
        Gsq = (iG @ grid.lattice.Gbasis.T).square().sum(dim=-1)
        self._kernel = torch.where(
            Gsq == 0.0,
            2 * np.pi * (self.radius**2),
            (4 * np.pi) * (1 - torch.cos(self.radius * torch.sqrt(Gsq))) / Gsq,
        )
        self.G0_correction = 0.0

    def __call__(self, rho: FieldH) -> FieldH:
        assert self.grid is rho.grid
        result = FieldH(self.grid, data=(self._kernel * rho.data))
        return result

    def stress(self, rho1: FieldH, rho2: FieldH) -> torch.Tensor:
        grid = self.grid
        lattice = grid.lattice
        iG = grid.get_mesh("H").to(torch.double)
        Gsq = (iG @ lattice.Gbasis.T).square().sum(dim=-1)
        Gradius = torch.sqrt(Gsq) * self.radius
        stress_prefac = torch.where(
            Gsq == 0,
            0,
            (4 * np.pi)
            * (2 * (1 - torch.cos(Gradius)) - Gradius * torch.sin(Gradius))
            / (Gsq * Gsq),
        )
        stress_kernel = torch.einsum(
            "ijk, ijka, ijkb -> abijk",
            stress_prefac,
            iG @ lattice.Gbasis.T,
            iG @ lattice.Gbasis.T,
        )
        stress_rho2 = FieldH(self.grid, data=(stress_kernel * rho2.data))
        return rho1 ^ stress_rho2


class EwaldIsolated:
    """Coulomb interactions between point charges with no periodicity."""

    lattice: Lattice

    def __init__(self, lattice: Lattice) -> None:
        self.lattice = lattice

    def __call__(self, positions: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        lattice = self.lattice
        Rbasis = lattice.Rbasis
        x = positions.view(-1, 1, 3) - positions.view(1, -1, 3)
        r_vec = x @ Rbasis.T  # Cartesian separations for all pairs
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
        return E.detach()
