"""Shared helpers and fixtures for `qimpy.fluid` tests."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from qimpy import rc
from qimpy.grid import FieldH, FieldR, Grid
from qimpy.io import Unit
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from . import Fluid

N_ION_1M = 1.0 * Unit.MAP["M"]
IONS_1M_NACL: dict[str, Any] = {"Na+": N_ION_1M, "Cl-": N_ION_1M}
IONS_MIX: dict[str, Any] = {
    "Na+": 0.6 * N_ION_1M,
    "K+": 0.4 * N_ION_1M,
    "Cl-": 0.5 * N_ION_1M,
    "ClO4-": 0.5 * N_ION_1M,
}


@dataclass
class MockCore:
    """Minimal partial-core radial table stub for fluid tests."""

    f: torch.Tensor
    wr: torch.Tensor


@dataclass
class MockPS:
    """Minimal pseudopotential stub for fluid tests."""

    atomic_number: int
    Z_nuc: float = 8.0
    Z: float = 6.0
    n_core: MockCore | None = None
    is_paw: bool = False


@dataclass
class MockIons:
    """Minimal `Ions` stub for fluid force, stress, and dispersion tests."""

    n_ions: int
    positions: torch.Tensor
    symbols: list[str]
    pseudopotentials: list[MockPS]
    slices: list[slice]
    n_types: int = 1
    Z: torch.Tensor | None = None


def make_test_grid(
    shape: tuple[int, int, int] = (16, 16, 16),
    periodic: tuple[bool, bool, bool] = (True, True, True),
) -> Grid:
    """Construct a triclinic or mixed-periodic test `Grid`."""
    mixed = any(periodic) and not all(periodic)
    lattice = Lattice(
        system=dict(
            name="triclinic",
            a=8.0,
            b=8.2,
            c=8.4,
            alpha=(90 if mixed else 82) * Unit.MAP["deg"],
            beta=(90 if mixed else 85) * Unit.MAP["deg"],
            gamma=88 * Unit.MAP["deg"],
        ),
        periodic=periodic,
    )
    symmetries = Symmetries(lattice=lattice)
    return Grid(
        lattice=lattice,
        symmetries=symmetries,
        shape=shape,
        group=(dist.group.WORLD if rc.n_procs > 1 else None),
    )


def make_gaussian_field(
    grid: Grid, *, peak: float = 0.05, width: float = 1.4, shift: float = 0.0
) -> FieldR:
    """Smooth Gaussian real-space density centered in the unit cell."""
    shape_t = torch.tensor(grid.shape, dtype=torch.double, device=rc.device)
    r = (grid.get_mesh("R") / shape_t) @ grid.lattice.Rbasis.T
    center = 0.5 * grid.lattice.Rbasis.sum(dim=1)
    r_sq = (r - center).square().sum(dim=-1)
    data = peak * torch.exp(-r_sq / (2.0 * width**2)) + shift
    return FieldR(grid, data=data[None])


def make_solute_fields(
    grid: Grid,
) -> tuple[FieldR, FieldH, FieldR, FieldH]:
    """Return `(n, rho_tilde, dn, drho_tilde)` for fluid FD gradient tests."""
    n = make_gaussian_field(grid, peak=0.04, width=1.3)
    rho_nuc = make_gaussian_field(grid, peak=0.04, width=0.9).data[0]
    rho_tilde = ~(FieldR(grid, data=n.data[0] - rho_nuc))
    dn = make_gaussian_field(grid, peak=1e-3, width=1.6)
    drho_tilde = ~(FieldR(grid, data=dn.data[0]))
    return n, rho_tilde, dn, drho_tilde


def check_fluid_gradients(
    fluid: Fluid,
    grid: Grid,
    *,
    extra_peak: float = 0.06,
    check_forces: bool = False,
) -> None:
    """Verify analytic `n`/`sigma`, `rho_tilde`, and optional atomic FD gradients."""
    n, rho_tilde, dn, drho_tilde = make_solute_fields(grid)
    rho_tilde = rho_tilde + ~(make_gaussian_field(grid, peak=extra_peak, width=0.9)[0])
    need_sigma = fluid.model.need_sigma
    sigma = (
        FieldR(
            grid,
            data=FieldR(grid, data=n.data[0])
            .gradient(zero_nyquist=True)
            .data.square()
            .sum(dim=0),
        )
        if need_sigma
        else None
    )
    dsigma = FieldR(grid, data=make_gaussian_field(grid, peak=1e-5, width=1.6).data[0])

    pos0 = torch.tensor([[0.48, 0.51, 0.49]], dtype=torch.double, device=rc.device)
    dpos = torch.tensor([[0.1, -0.08, 0.12]], dtype=torch.double, device=rc.device)
    ions = (
        MockIons(
            n_ions=1,
            positions=pos0.clone(),
            symbols=["O"],
            pseudopotentials=[MockPS(atomic_number=8, Z_nuc=8.0, Z=6.0)],
            slices=[slice(0, 1)],
            Z=torch.tensor([8.0], dtype=torch.double, device=rc.device),
        )
        if check_forces
        else None
    )

    def eval_fluid(
        cur_x: FieldR,
        cur_rho_tilde: FieldH,
        cur_pos: torch.Tensor | None = None,
        *,
        need_grad: bool = False,
    ) -> float:
        cur_n = n if need_sigma else cur_x
        cur_sigma = cur_x if need_sigma else None
        cur_n.requires_grad_(need_grad and (not need_sigma), clear=True)
        if cur_sigma is not None:
            cur_sigma.requires_grad_(need_grad, clear=True)
        cur_rho_tilde.requires_grad_(need_grad, clear=True)
        if ions is not None:
            assert cur_pos is not None
            ions.positions = cur_pos.clone()
            ions.positions.requires_grad_(need_grad)
            ions.positions.grad = (
                torch.zeros_like(ions.positions) if need_grad else None
            )
        fluid.update(cur_n, cur_rho_tilde, phi_o_offset=0.1, ions=ions, sigma=cur_sigma)
        return float(fluid.model.energy)

    x0 = sigma if need_sigma else n
    dx = dsigma if need_sigma else dn
    assert x0 is not None
    eval_fluid(x0, rho_tilde, pos0, need_grad=True)
    dE_analytic = ((x0.grad ^ dx) + (rho_tilde.grad ^ drho_tilde)).item()
    delta = 1e-6
    dE_fd = (
        eval_fluid(x0 + delta * dx, rho_tilde + delta * drho_tilde, pos0)
        - eval_fluid(x0 - delta * dx, rho_tilde - delta * drho_tilde, pos0)
    ) / (2.0 * delta)
    assert np.isclose(dE_analytic, dE_fd, rtol=1e-4, atol=1e-9)

    if check_forces:
        eval_fluid(x0, rho_tilde, pos0, need_grad=True)
        assert (ions is not None) and (ions.positions.grad is not None)
        dE_pos_analytic = float((ions.positions.grad * dpos).sum().item())
        dE_pos_fd = (
            eval_fluid(x0, rho_tilde, pos0 + delta * dpos)
            - eval_fluid(x0, rho_tilde, pos0 - delta * dpos)
        ) / (2.0 * delta)
        assert np.isclose(dE_pos_analytic, dE_pos_fd, rtol=1e-4, atol=1e-9)
