import numpy as np
import pytest
import torch
from scipy.special import k0

from qimpy import rc
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid
from . import Coulomb
from ._wire import EwaldWire, KernelCylindrical, KernelWire
from .conftest import (
    check_coulomb_kernel_stress,
    check_coulomb_mpi,
    check_ewald,
    check_kernel_ewald_consistency,
)


def _wire_test_lattice(i_dir: int, hexagonal: bool = False) -> Lattice:
    """Return a 1D periodic lattice with axis `i_dir` and varying symmetries."""
    periodic = tuple(i == i_dir for i in range(3))
    if hexagonal and i_dir == 2:
        Rbasis = torch.tensor(
            [[14.0, -7.0, 0.0], [0.0, 14.0 * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 5.0]]
        )
    elif i_dir == 2:
        Rbasis = torch.tensor([[10.0, -2.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 4.5]])
    elif i_dir == 1:
        Rbasis = torch.tensor([[10.0, 0.0, 2.0], [0.0, 4.5, 0.0], [0.0, 0.0, 11.0]])
    else:
        Rbasis = torch.tensor([[4.5, 0.0, 0.0], [0.0, 10.0, 1.5], [0.0, 0.0, 11.0]])
    return Lattice(Rbasis=Rbasis, periodic=periodic, compute_stress=True)


_WIRE_CASES = [
    pytest.param(2, False, id="numeric-2"),
    pytest.param(2, True, id="analytic-2"),
    pytest.param(0, False, id="numeric-0"),
    pytest.param(1, True, id="analytic-1"),
]


@pytest.mark.mpi_skip
@pytest.mark.parametrize(("i_dir", "analytic"), _WIRE_CASES)
def test_wire_ewald(i_dir: int, analytic: bool) -> None:
    """Verify 1D Ewald energy, forces, and stress."""
    lattice = _wire_test_lattice(i_dir)
    pos = torch.tensor(
        [[0.1, 0.2, -0.2], [0.22, 0.15, 0.21], [-0.05, 0.08, 0.02]],
        dtype=torch.double,
        device=rc.device,
    )
    Z = torch.tensor([1.5, -0.7, -0.8], dtype=torch.double, device=rc.device)

    def make_ewald(lat_s: Lattice, coul: Coulomb) -> EwaldWire:
        assert isinstance(coul.kernel, KernelWire | KernelCylindrical)
        return EwaldWire(lat_s, i_dir, coul.kernel.rho0)

    check_ewald(
        lattice, pos, Z, make_ewald, bad_axis=(i_dir + 1) % 3, analytic=analytic
    )


@pytest.mark.mpi_skip
def test_wire_ewald_exact() -> None:
    """Compare EwaldWire dipole energy against analytical Bessel series."""
    L = 5.0
    Rbasis = torch.diag(torch.tensor([15.0, 15.0, L], device=rc.device))
    lattice = Lattice(Rbasis=Rbasis, periodic=(False, False, True))
    ew = EwaldWire(lattice, 2)
    rho12 = 1.7
    z12 = 0.37 * L
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [rho12 / 15.0, 0.0, 0.37]],
        dtype=torch.double,
        device=rc.device,
    )
    Z = torch.tensor([1.0, -1.0], dtype=torch.double, device=rc.device)
    E_ew = float(ew(pos, Z))
    m = np.arange(1, 200)
    E_bessel = (2.0 / L) * (np.log(rho12 / (2.0 * L)) + np.euler_gamma) - (
        4.0 / L
    ) * np.sum(k0(2 * np.pi * m * rho12 / L) * np.cos(2 * np.pi * m * z12 / L))
    assert abs(E_ew - E_bessel) < 1e-13


@pytest.mark.mpi_skip
@pytest.mark.parametrize(("i_dir", "analytic"), _WIRE_CASES)
def test_wire_kernel_stress(i_dir: int, analytic: bool) -> None:
    """Verify KernelWire and KernelCylindrical stress against finite differences."""
    shape = tuple(16 if i == i_dir else 35 for i in range(3))
    check_coulomb_kernel_stress(
        _wire_test_lattice(i_dir),
        shape,
        analytic=analytic,
        radius=4.0 if analytic else 0.0,
    )


@pytest.mark.mpi_skip
def test_wire_kernel_ewald_consistency() -> None:
    """Verify KernelWire, KernelCylindrical, and EwaldWire consistency on hexagonal cell."""
    lattice = _wire_test_lattice(2, hexagonal=True)
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=(64, 64, 32),
        group=None,
    )
    check_kernel_ewald_consistency(
        grid,
        [0.05, 0.02, 0.2],
        [-0.03, 0.04, 0.6],
        0.28,
        [Coulomb(grid=grid, analytic=False), Coulomb(grid=grid, analytic=True)],
        check_single=True,
    )


@pytest.mark.mpi
@pytest.mark.parametrize(("i_dir", "analytic"), _WIRE_CASES)
def test_wire_mpi(i_dir: int, analytic: bool) -> None:
    """Verify MPI-distributed wire kernels match sequential versions."""
    check_coulomb_mpi(_wire_test_lattice(i_dir), analytic=analytic)
