import numpy as np
import pytest
import torch
from scipy.special import k0

from qimpy import rc
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid
from . import Coulomb
from ._slab import EwaldSlab
from .conftest import (
    check_coulomb_kernel_stress,
    check_coulomb_mpi,
    check_ewald,
    check_kernel_ewald_consistency,
)


def _slab_test_lattice(i_dir: int, hexagonal: bool = False) -> Lattice:
    """Return a 2D periodic lattice with truncated direction `i_dir`."""
    periodic = tuple(i != i_dir for i in range(3))
    if hexagonal and i_dir == 2:
        Rbasis = torch.tensor(
            [[6.0, -3.0, 0.0], [0.0, 6.0 * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 14.0]],
            dtype=torch.double,
            device=rc.device,
        )
    else:
        if i_dir == 2:
            Rbasis = torch.tensor(
                [[5.5, -1.2, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 14.0]],
                dtype=torch.double,
                device=rc.device,
            )
        elif i_dir == 1:
            Rbasis = torch.tensor(
                [[5.5, 0.0, -1.2], [0.0, 14.0, 0.0], [0.0, 0.0, 6.0]],
                dtype=torch.double,
                device=rc.device,
            )
        else:
            Rbasis = torch.tensor(
                [[14.0, 0.0, 0.0], [0.0, 5.5, -1.2], [0.0, 0.0, 6.0]],
                dtype=torch.double,
                device=rc.device,
            )
        # Apply a fixed 3D rotation so the slab normal is not Cartesian-axis-aligned:
        rng = torch.Generator(device=rc.device).manual_seed(7)
        rot = torch.linalg.qr(
            torch.randn((3, 3), generator=rng, dtype=torch.double, device=rc.device)
        )[0]
        Rbasis = rot @ Rbasis
    return Lattice(Rbasis=Rbasis, periodic=periodic, compute_stress=True)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("i_dir", [0, 1, 2])
def test_slab_ewald(i_dir: int) -> None:
    """Verify 2D slab Ewald energy, forces, and stress."""
    lattice = _slab_test_lattice(i_dir)
    # Keep positions centered around lattice.center=(0,0,0) along truncated axis:
    pos = torch.tensor(
        [[0.05, 0.12, -0.08], [-0.14, 0.04, 0.07], [0.11, -0.09, 0.02]],
        dtype=torch.double,
        device=rc.device,
    )
    Z = torch.tensor([1.5, -0.7, -0.8], dtype=torch.double, device=rc.device)
    check_ewald(
        lattice, pos, Z, lambda lat_s, _: EwaldSlab(lat_s, i_dir), bad_axis=i_dir
    )


@pytest.mark.mpi_skip
def test_slab_ewald_exact() -> None:
    """Compare EwaldSlab energy of a 2D NaCl checkerboard against Bessel series."""
    r0 = 2.5
    a = 2.0 * r0
    lattice = Lattice(
        Rbasis=torch.diag(
            torch.tensor([a, a, 12.0], dtype=torch.double, device=rc.device)
        ),
        periodic=(True, True, False),
    )
    ew = EwaldSlab(lattice, 2)
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]],
        dtype=torch.double,
        device=rc.device,
    )
    Z = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.double, device=rc.device)
    E_ew = float(ew(pos, Z))

    n = np.arange(1, 20)[:, None]
    m = np.arange(0, 20)[None, :]
    bessel_sum = np.sum(((-1.0) ** n) * k0((2 * m + 1) * np.pi * n))
    E_per_ion = 0.5 * (-2.0 * np.log(2.0) + 8.0 * bessel_sum) / r0
    E_exact = 4.0 * E_per_ion
    assert abs(E_ew - E_exact) < 1e-13


@pytest.mark.mpi_skip
@pytest.mark.parametrize("i_dir", [0, 1, 2])
def test_slab_kernel_stress(i_dir: int) -> None:
    """Verify KernelSlab stress against finite differences."""
    shape = tuple(32 if i == i_dir else 16 for i in range(3))
    check_coulomb_kernel_stress(_slab_test_lattice(i_dir), shape)


@pytest.mark.mpi_skip
def test_slab_kernel_ewald_consistency() -> None:
    """Verify KernelSlab and EwaldSlab consistency on a hexagonal slab cell."""
    lattice = _slab_test_lattice(2, hexagonal=True)
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=(32, 32, 64),
        group=None,
    )
    check_kernel_ewald_consistency(
        grid, [0.15, 0.25, 0.08], [-0.2, 0.35, -0.07], 0.38, [Coulomb(grid=grid)]
    )


@pytest.mark.mpi
@pytest.mark.parametrize("i_dir", [0, 1, 2])
def test_slab_mpi(i_dir: int) -> None:
    """Verify MPI-distributed slab kernel matches sequential version."""
    check_coulomb_mpi(_slab_test_lattice(i_dir))
