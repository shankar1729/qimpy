from __future__ import annotations
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist

from qimpy import rc
from qimpy.conftest import check_derivative
from qimpy.grid import FieldH, FieldR, Grid
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from . import Coulomb


def random_strain(lattice: Lattice, seed: int = 123) -> torch.Tensor:
    """Return a random symmetric strain tensor preserving truncated-axis orthogonality."""
    rng = torch.Generator(device=rc.device).manual_seed(seed)
    strain = torch.randn((3, 3), generator=rng, dtype=torch.double, device=rc.device)
    strain = 0.5 * (strain + strain.T)
    n_p = sum(lattice.periodic)
    if n_p in (1, 2):
        # Project onto the unique axis and its orthogonal complement so non-periodic
        # and periodic axes stay decoupled (even for rotated slab/wire cells):
        i_dir = lattice.periodic.index(n_p == 1)
        axis = lattice.Rbasis[:, i_dir]
        u = axis / axis.norm()
        u_proj = torch.outer(u, u)
        plane_proj = torch.eye(3, dtype=torch.double, device=rc.device) - u_proj
        strain = plane_proj @ strain @ plane_proj + u_proj @ strain @ u_proj
    return strain


def wrapped_gaussian(grid: Grid, pos: torch.Tensor, width: float) -> torch.Tensor:
    """Return a normalized Gaussian on `grid` wrapped in Wigner-Seitz coordinates."""
    lattice = grid.lattice
    x = grid.get_mesh("R") / torch.tensor(
        grid.shape, dtype=torch.double, device=rc.device
    )
    r = lattice.wigner_seitz_cell.wrap((x - pos) @ lattice.Rbasis.T)
    norm = (2 * np.pi * width**2) ** 1.5
    return torch.exp(-0.5 * r.square().sum(dim=-1) / width**2) / norm


def check_ewald(
    lattice: Lattice,
    pos: torch.Tensor,
    Z: torch.Tensor,
    make_ewald: Callable[[Lattice, Coulomb], Any],
    *,
    bad_axis: int | None = None,
    **coul_kwargs: Any,
) -> float:
    """Verify Ewald energy, forces, stress, center-wrapping, and WS bounds."""
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=(8, 8, 8),
        group=None,
    )
    coul = Coulomb(grid=grid, **coul_kwargs)

    # Analytic Ewald energy and position/lattice gradients:
    pos_grad = pos.detach().clone().requires_grad_(True)
    pos_grad.grad = torch.zeros_like(pos_grad)
    lattice.requires_grad_(True, clear=True)
    E = float(coul.ewald(pos_grad, Z))

    rng = torch.Generator(device=rc.device).manual_seed(42)
    dx = torch.empty_like(pos_grad).normal_(generator=rng)
    dE_force_a = float((pos_grad.grad.detach() * dx).sum())
    strain = random_strain(lattice, seed=42)
    dE_stress_a = float((lattice.grad.detach() * strain).sum())

    pos_d = pos_grad.detach()
    lattice.requires_grad_(False, clear=True)

    # Check forces against 4th-order finite differences:
    check_derivative(
        lambda delta: coul.ewald(pos_d + delta, Z),
        dx,
        1e-4,
        dE_force_a,
        rtol=1e-10,
        atol=1e-10,
    )

    # Check stress against 4th-order finite differences:
    dR = strain @ lattice.Rbasis
    check_derivative(
        lambda delta: make_ewald(
            Lattice(Rbasis=lattice.Rbasis + delta, periodic=lattice.periodic), coul
        )(pos_d, Z),
        dR,
        1e-5,
        dE_stress_a,
        rtol=1e-10,
        atol=1e-10,
    )

    # Check shifted lattice center and truncated-direction separation limit:
    if not all(lattice.periodic):
        lat_c = Lattice(
            Rbasis=lattice.Rbasis, periodic=lattice.periodic, center=(0.5, 0.5, 0.5)
        )
        assert abs(float(make_ewald(lat_c, coul)(pos_d + 0.5, Z)) - E) < 1e-13
    if bad_axis is not None:
        pos_bad = pos_d.clone()
        pos_bad[0, bad_axis] = -0.3
        pos_bad[1, bad_axis] = 0.3
        with pytest.raises(ValueError):
            coul.ewald(pos_bad, Z)

    return E


def check_kernel_stress(
    grid: Grid,
    stress: torch.Tensor,
    n1: Any,
    n2: Any,
    eval_pair: Callable[[Grid, Any, Any], float],
    *,
    step: float = 1e-5,
    rtol: float = 1e-8,
    sym_override: str | None = None,
) -> None:
    """Verify kernel stress against 4th-order finite differences under strain."""
    lattice = grid.lattice
    FieldType = type(n1)
    strain = random_strain(lattice, seed=123)
    dE_a = float((stress * strain).sum())
    dR = strain @ lattice.Rbasis

    def eval_stress(delta: torch.Tensor) -> float:
        lat_s = Lattice(Rbasis=lattice.Rbasis + delta, periodic=lattice.periodic)
        g_s = Grid(
            lattice=lat_s,
            symmetries=Symmetries(lattice=lat_s, override=sym_override),
            shape=grid.shape,
            group=None,
        )
        return (
            eval_pair(g_s, FieldType(g_s, data=n1.data), FieldType(g_s, data=n2.data))
            / lat_s.volume
            * lattice.volume
        )

    check_derivative(eval_stress, dR, step, dE_a, rtol=rtol, atol=0.0)


def check_coulomb_kernel_stress(
    lattice: Lattice,
    shape: tuple[int, int, int],
    *,
    step: float = 1e-5,
    rtol: float = 1e-8,
    **coul_kwargs: Any,
) -> None:
    """Verify `Coulomb.kernel.stress` on random `FieldH` densities."""
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=shape,
        group=None,
    )
    rho1 = FieldH(grid)
    rho2 = FieldH(grid)
    rho1.randomize(seed=1)
    rho2.randomize(seed=2)
    coul = Coulomb(grid=grid, **coul_kwargs)
    check_kernel_stress(
        grid,
        coul.kernel.stress(rho1, rho2),
        rho1,
        rho2,
        lambda g_s, f1, f2: float(f1 ^ Coulomb(grid=g_s, **coul_kwargs).kernel(f2)),
        step=step,
        rtol=rtol,
    )


def check_kernel_ewald_consistency(
    grid: Grid,
    p1: list[float],
    p2: list[float],
    width: float,
    couls: Sequence[Coulomb],
    *,
    check_single: bool = False,
    tol: float = 1e-8,
) -> None:
    """Verify Coulomb kernel energies match Ewald + Gaussian self-energy."""
    p1_t = torch.tensor(p1, dtype=torch.double, device=rc.device)
    p2_t = torch.tensor(p2, dtype=torch.double, device=rc.device)
    g1 = wrapped_gaussian(grid, p1_t, width)
    g2 = wrapped_gaussian(grid, p2_t, width)
    rho_neutral = ~(FieldR(grid, data=g1 - g2))

    # Neutral pair compares across kernels (free from net-charge shifts):
    pos2 = torch.stack((p1_t, p2_t))
    Z2 = torch.tensor([1.0, -1.0], dtype=torch.double, device=rc.device)
    E_ew = float(couls[0].ewald(pos2, Z2)) + 1.0 / (np.sqrt(np.pi) * width)
    E_kernels = [0.5 * float(rho_neutral ^ coul.kernel(rho_neutral)) for coul in couls]
    for E_k in E_kernels:
        assert abs(E_k - E_ew) < tol
        assert abs(E_k - E_kernels[0]) < 1e-10

    # Optional single-charge check verifies zero-mode/rho0 convention consistency:
    if check_single:
        rho_single = ~(FieldR(grid, data=g1))
        self_g = 0.5 / (np.sqrt(np.pi) * width)
        Z1 = torch.tensor([1.0], dtype=torch.double, device=rc.device)
        for coul in couls:
            E_s = 0.5 * float(rho_single ^ coul.kernel(rho_single))
            assert abs(E_s - (float(coul.ewald(p1_t[None], Z1)) + self_g)) < tol


def check_coulomb_mpi(
    lattice: Lattice,
    *,
    shape: tuple[int, int, int] = (16, 16, 16),
    **coul_kwargs: Any,
) -> None:
    """Verify MPI-distributed Coulomb kernel energy and stress match sequential."""
    sym = Symmetries(lattice=lattice)
    energies: list[float] = []
    stresses: list[torch.Tensor] = []
    for group in (None, dist.group.WORLD):
        grid = Grid(lattice=lattice, symmetries=sym, shape=shape, group=group)
        rho = FieldH(grid, shape_batch=(2,))
        rho.randomize(seed=1)
        rho1, rho2 = rho
        coul = Coulomb(grid=grid, **coul_kwargs)
        energies.append(float(rho1 ^ coul.kernel(rho2)))
        stresses.append(coul.kernel.stress(rho1, rho2))
    E_seq, E_par = energies
    S_seq, S_par = stresses
    assert abs(E_seq - E_par) < 1e-12 * abs(E_seq)
    assert float((S_seq - S_par).abs().max()) < 1e-12 * float(S_seq.abs().max())
