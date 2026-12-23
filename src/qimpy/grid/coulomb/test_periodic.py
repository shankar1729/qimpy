import pytest
import torch

from qimpy import rc
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid
from . import Coulomb
from ._periodic import EwaldPeriodic
from .conftest import (
    check_coulomb_kernel_stress,
    check_coulomb_mpi,
    check_ewald,
    check_kernel_ewald_consistency,
)


def _periodic_test_lattice() -> Lattice:
    """Return a 3D periodic triclinic lattice with stress enabled."""
    Rbasis = torch.tensor(
        [[6.5, 1.2, 0.3], [0.0, 7.0, -0.8], [0.0, 0.5, 8.0]],
        dtype=torch.double,
        device=rc.device,
    )
    return Lattice(Rbasis=Rbasis, periodic=(True, True, True), compute_stress=True)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("net_charge", [0.0, 0.4])
def test_periodic_ewald(net_charge: float) -> None:
    """Verify 3D Ewald energy, forces, and stress (neutral and charged cells)."""
    lattice = _periodic_test_lattice()
    pos = torch.tensor(
        [[0.1, 0.2, 0.3], [0.22, 0.75, 0.71], [-0.05, 0.08, 0.52]],
        dtype=torch.double,
        device=rc.device,
    )
    Z = torch.tensor(
        [1.5, -0.7, -0.8 + net_charge], dtype=torch.double, device=rc.device
    )
    E = check_ewald(lattice, pos, Z, lambda lat_s, _: EwaldPeriodic(lat_s, 3), n_ions=3)
    # Energy must be independent of Ewald width (controlled by n_ions):
    assert abs(E - float(EwaldPeriodic(lattice, 20)(pos, Z))) < 1e-12


@pytest.mark.mpi_skip
def test_periodic_ewald_exact() -> None:
    """Compare EwaldPeriodic NaCl rocksalt energy against Madelung constant."""
    a = 5.0
    lattice = Lattice(
        Rbasis=torch.diag(
            torch.tensor([a, a, a], dtype=torch.double, device=rc.device)
        ),
        periodic=(True, True, True),
    )
    ew = EwaldPeriodic(lattice, 8)
    coords = []
    charges = []
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                coords.append([0.5 * ix, 0.5 * iy, 0.5 * iz])
                charges.append(1.0 if (ix + iy + iz) % 2 == 0 else -1.0)
    pos = torch.tensor(coords, dtype=torch.double, device=rc.device)
    Z = torch.tensor(charges, dtype=torch.double, device=rc.device)
    E_ew = float(ew(pos, Z))
    madelung_nacl = 1.7475645946331822
    E_exact = -4.0 * madelung_nacl / (0.5 * a)
    assert abs(E_ew - E_exact) < 1e-13


@pytest.mark.mpi_skip
def test_periodic_kernel_stress() -> None:
    """Verify KernelPeriodic stress against finite differences."""
    check_coulomb_kernel_stress(_periodic_test_lattice(), (16, 16, 16))


@pytest.mark.mpi_skip
def test_periodic_kernel_ewald_consistency() -> None:
    """Verify KernelPeriodic and EwaldPeriodic consistency for narrow Gaussians."""
    lattice = _periodic_test_lattice()
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=(48, 48, 48),
        group=None,
    )
    check_kernel_ewald_consistency(
        grid, [0.1, 0.2, 0.3], [0.45, 0.65, 0.72], 0.22, [Coulomb(grid=grid, n_ions=2)]
    )


@pytest.mark.mpi
def test_periodic_mpi() -> None:
    """Verify MPI-distributed periodic kernel matches sequential version."""
    check_coulomb_mpi(_periodic_test_lattice())
