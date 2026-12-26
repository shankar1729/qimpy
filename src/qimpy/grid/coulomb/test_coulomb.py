import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from qimpy import rc
from qimpy.io import log_config
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid, FieldR
from qimpy.conftest import check_derivative
from . import Coulomb
from ._coulomb import KernelEmbed
from .conftest import (
    check_coulomb_mpi,
    check_kernel_ewald_consistency,
    check_kernel_stress,
    wrapped_gaussian,
)


def _embed_test_lattice(periodic: tuple[bool, bool, bool]) -> Lattice:
    """Return a non-orthogonal lattice matching `periodic` for embedding tests."""
    if periodic == (True, True, False):
        Rbasis = torch.tensor(
            [[8.0, -1.2, 0.0], [0.0, 8.5, 0.0], [0.0, 0.0, 10.0]],
            dtype=torch.double,
            device=rc.device,
        )
    elif periodic == (False, False, True):
        Rbasis = torch.tensor(
            [[10.0, -1.2, 0.0], [0.0, 10.5, 0.0], [0.0, 0.0, 8.0]],
            dtype=torch.double,
            device=rc.device,
        )
    else:
        Rbasis = torch.tensor(
            [[9.0, 1.2, 0.5], [-0.4, 9.5, -0.8], [0.6, -0.3, 10.0]],
            dtype=torch.double,
            device=rc.device,
        )
    return Lattice(Rbasis=Rbasis, periodic=periodic, compute_stress=True)


def _embed_gaussian(grid: Grid, pos: torch.Tensor, w: float = 0.35) -> torch.Tensor:
    """Return a localized normalized Gaussian on `grid` centered at fractional `pos`."""
    return wrapped_gaussian(grid, pos, w)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("fluid_mode", [False, True], ids=["truncated", "fluid"])
@pytest.mark.parametrize(
    "periodic",
    [(True, True, False), (False, False, True), (False, False, False)],
    ids=["slab", "wire", "isolated"],
)
def test_embed_kernel_ewald_consistency(
    periodic: tuple[bool, bool, bool], fluid_mode: bool
) -> None:
    """Verify KernelEmbed energy matches Ewald for localized Gaussians."""
    lattice = _embed_test_lattice(periodic)
    shape = tuple(32 if p else 40 for p in periodic)
    grid = Grid(
        lattice=lattice, symmetries=Symmetries(lattice=lattice), shape=shape, group=None
    )
    coul = Coulomb(grid=grid, embed=True, initialize=False)
    coul.initialize_kernels(fluid_mode=fluid_mode)
    assert isinstance(coul.kernel, KernelEmbed)
    if fluid_mode:
        assert coul.kernel.G0_correction < 0.0
    else:
        assert coul.kernel.G0_correction == 0.0
    check_kernel_ewald_consistency(
        grid, [-0.12, 0.02, -0.08], [0.14, -0.05, 0.10], 0.35, [coul], tol=1e-7
    )


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    "periodic",
    [(True, True, False), (False, False, True), (False, False, False)],
    ids=["slab", "wire", "isolated"],
)
def test_embed_fluid_ewald(periodic: tuple[bool, bool, bool]) -> None:
    """Verify EwaldEmbed forces and sigma-invariance in fluid mode."""
    lattice = _embed_test_lattice(periodic)
    shape = tuple(16 if p else 20 for p in periodic)
    grid = Grid(
        lattice=lattice, symmetries=Symmetries(lattice=lattice), shape=shape, group=None
    )
    coul = Coulomb(grid=grid, n_ions=2, embed=True, initialize=False)
    coul.initialize_kernels(fluid_mode=True)
    pos = torch.tensor(
        [[-0.12, 0.02, -0.08], [0.14, -0.05, 0.10]],
        dtype=torch.double,
        device=rc.device,
        requires_grad=True,
    )
    pos.grad = torch.zeros_like(pos)
    Z = torch.tensor([1.5, -0.8], dtype=torch.double, device=rc.device)
    E = float(coul.ewald(pos, Z))
    # Energy must be independent of Ewald width (controlled by n_ions):
    coul_alt = Coulomb(grid=grid, n_ions=20, embed=True, initialize=False)
    coul_alt.initialize_kernels(fluid_mode=True)
    assert abs(E - float(coul_alt.ewald(pos.detach(), Z))) < 1e-12
    # Check forces against 4th-order finite differences:
    rng = torch.Generator(device=rc.device).manual_seed(42)
    dx = torch.empty_like(pos).normal_(generator=rng)
    dE_a = float((pos.grad.detach() * dx).sum())
    check_derivative(
        lambda delta: coul.ewald(pos.detach() + delta, Z),
        dx,
        1e-4,
        dE_a,
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    "periodic",
    [(True, True, False), (False, False, True), (False, False, False)],
    ids=["slab", "wire", "isolated"],
)
def test_embed_kernel_stress(periodic: tuple[bool, bool, bool]) -> None:
    """Verify KernelEmbed stress against finite differences for localized fields."""
    lattice = _embed_test_lattice(periodic)
    shape = tuple(16 if p else 20 for p in periodic)
    grid = Grid(
        lattice=lattice, symmetries=Symmetries(lattice=lattice), shape=shape, group=None
    )
    p1 = torch.tensor([-0.04, 0.03, -0.02], dtype=torch.double, device=rc.device)
    p2 = torch.tensor([0.05, -0.04, 0.03], dtype=torch.double, device=rc.device)
    rho1 = ~(FieldR(grid, data=_embed_gaussian(grid, p1, w=0.5)))
    rho2 = ~(FieldR(grid, data=_embed_gaussian(grid, p2, w=0.5)))
    coul = Coulomb(grid=grid, embed=True)
    check_kernel_stress(
        grid,
        coul.kernel.stress(rho1, rho2),
        rho1,
        rho2,
        lambda g_s, f1, f2: float(f1 ^ Coulomb(grid=g_s, embed=True).kernel(f2)),
    )


@pytest.mark.mpi
@pytest.mark.parametrize(
    "periodic",
    [(True, True, False), (False, False, True), (False, False, False)],
    ids=["slab", "wire", "isolated"],
)
def test_embed_mpi(periodic: tuple[bool, bool, bool]) -> None:
    """Verify MPI-distributed KernelEmbed matches sequential version."""
    check_coulomb_mpi(_embed_test_lattice(periodic), shape=(12, 12, 12), embed=True)


def plot_nyquist():
    """Plot dependence of Nyquist frequency with broadening
    to inform heuristic for best ion width selection"""
    dx = 0.2  # Typical grid spacing at 100 Eh plane-wave spacing
    rTest = 3.0  # Worst-case ion-fluid spacing (H in H3O+, NonlinearPCM)
    N = 128
    x = dx * np.arange(N)
    L = dx * N
    G = (2 * np.pi / L) * np.concatenate((np.arange(N // 2), np.arange(N // 2 - N, 0)))
    sigma_by_dx = np.arange(1.0, 4.0, 0.1)
    sigma = dx * sigma_by_dx
    fTilde = np.exp(-0.5 * (sigma[:, None] * G[None, :]) ** 2) * (1.0 / L)
    f = np.fft.fft(fTilde, axis=-1).real

    # Visualize f near test radius:
    plt.figure()
    for i, f_i in enumerate(f):
        plt.plot(x, np.abs(f_i), label=r"$\sigma$/dx=" + f"{sigma_by_dx[i]:.1f}")
    plt.axvline(rTest, color="k", ls="dotted", lw=1)
    plt.xlim(0, 2 * rTest)
    plt.ylim(1e-14, 1.0)
    plt.yscale("log")
    plt.legend(bbox_to_anchor=(1, 1), loc="upper left")

    # MAE between rTest and 2*rTest vs sigma:
    sel = np.where(np.logical_and(x >= rTest, x <= 2 * rTest))
    mae = np.abs(f[:, sel]).mean(axis=-1)
    plt.figure()
    plt.plot(sigma_by_dx, mae)
    plt.yscale("log")
    plt.ylabel("MAE")
    plt.xlabel(r"$\sigma$/dx")
    plt.show()


def main():
    log_config()
    rc.init()
    if rc.is_head:
        plot_nyquist()


if __name__ == "__main__":
    main()
