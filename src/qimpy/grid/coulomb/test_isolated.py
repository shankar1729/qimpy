import pytest
import torch

from qimpy import rc
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid
from . import Coulomb
from ._isolated import EwaldIsolated
from .conftest import (
    check_coulomb_kernel_stress,
    check_coulomb_mpi,
    check_ewald,
    check_kernel_ewald_consistency,
)


def _isolated_test_lattice() -> Lattice:
    """Return a 0D isolated triclinic lattice with stress enabled."""
    Rbasis = torch.tensor(
        [[12.0, 1.5, 0.7], [-0.4, 13.0, -1.0], [0.6, -0.5, 14.0]],
        dtype=torch.double,
        device=rc.device,
    )
    return Lattice(Rbasis=Rbasis, periodic=(False, False, False), compute_stress=True)


@pytest.mark.mpi_skip
def test_isolated_ewald() -> None:
    """Verify isolated point-charge energy, forces, and stress."""
    lattice = _isolated_test_lattice()
    pos = torch.tensor(
        [[0.05, 0.02, -0.03], [-0.11, 0.08, 0.09], [0.04, -0.10, 0.06]],
        dtype=torch.double,
        device=rc.device,
    )
    Z = torch.tensor([1.5, -0.7, 0.4], dtype=torch.double, device=rc.device)
    E = check_ewald(lattice, pos, Z, lambda lat_s, _: EwaldIsolated(lat_s), bad_axis=0)
    # Compare energy against direct pairwise sum:
    r_cart = pos @ lattice.Rbasis.T
    E_direct = sum(
        float(Z[i] * Z[j] / (r_cart[i] - r_cart[j]).norm())
        for i in range(len(Z))
        for j in range(i)
    )
    assert abs(E - E_direct) < 1e-13


@pytest.mark.mpi_skip
@pytest.mark.parametrize("analytic", [False, True], ids=["numeric", "analytic"])
def test_isolated_kernel_stress(analytic: bool) -> None:
    """Verify KernelIsolated and KernelSpherical stress against finite differences."""
    lattice = _isolated_test_lattice()
    shape = (24, 24, 24)
    radius = 4.0 if analytic else 0.0
    if analytic:
        grid = Grid(
            lattice=lattice,
            symmetries=Symmetries(lattice=lattice),
            shape=shape,
            group=None,
        )
        with pytest.raises(ValueError):
            Coulomb(grid=grid, analytic=True, radius=100.0)
    check_coulomb_kernel_stress(lattice, shape, analytic=analytic, radius=radius)


@pytest.mark.mpi_skip
def test_isolated_kernel_ewald_consistency() -> None:
    """Verify KernelIsolated, KernelSpherical, and EwaldIsolated consistency."""
    lattice = _isolated_test_lattice()
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=(64, 64, 64),
        group=None,
    )
    check_kernel_ewald_consistency(
        grid,
        [-0.08, 0.02, -0.04],
        [0.10, -0.04, 0.08],
        0.28,
        [Coulomb(grid=grid, analytic=False), Coulomb(grid=grid, analytic=True)],
        check_single=True,
    )


@pytest.mark.mpi
@pytest.mark.parametrize("analytic", [False, True], ids=["numeric", "analytic"])
def test_isolated_mpi(analytic: bool) -> None:
    """Verify MPI-distributed isolated kernels match sequential versions."""
    check_coulomb_mpi(_isolated_test_lattice(), analytic=analytic)
