import numpy as np
import pytest
import torch
import torch.distributed as dist

from qimpy import rc
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid, FieldR, FieldH
from . import Coulomb
from ._periodic import EwaldPeriodic


def _periodic_test_lattice(cubic: bool = False) -> Lattice:
    """Return a 3D periodic lattice (triclinic by default) with stress enabled."""
    if cubic:
        Rbasis = torch.diag(torch.tensor([5.0, 5.0, 5.0], device=rc.device))
    else:
        Rbasis = torch.tensor(
            [[6.5, 1.2, 0.3], [0.0, 7.0, -0.8], [0.0, 0.5, 8.0]],
            dtype=torch.double,
            device=rc.device,
        )
    return Lattice(Rbasis=Rbasis, periodic=(True, True, True), compute_stress=True)


def _periodic_test_strain(rng: torch.Generator) -> torch.Tensor:
    """Return a random symmetric 3x3 strain tensor."""
    strain = torch.randn((3, 3), generator=rng, dtype=torch.double, device=rc.device)
    return 0.5 * (strain + strain.T)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("net_charge", [0.0, 0.4])
def test_periodic_ewald(net_charge: float) -> None:
    """Verify 3D Ewald energy, forces, and stress (neutral and charged cells)."""
    lattice = _periodic_test_lattice()
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=(8, 8, 8),
        group=None,
    )
    coul = Coulomb(grid=grid, n_ions=3)
    pos = torch.tensor(
        [[0.1, 0.2, 0.3], [0.22, 0.75, 0.71], [-0.05, 0.08, 0.52]],
        dtype=torch.double,
        device=rc.device,
    )
    Z = torch.tensor(
        [1.5, -0.7, -0.8 + net_charge], dtype=torch.double, device=rc.device
    )

    pos.requires_grad_(True)
    pos.grad = torch.zeros_like(pos)
    lattice.requires_grad_(True, clear=True)
    E = float(coul.ewald(pos, Z).detach())

    rng = torch.Generator(device=rc.device).manual_seed(42)
    dx = 1e-4 * torch.empty_like(pos).normal_(generator=rng)
    dE_force_a = float((pos.grad.detach() * dx).sum())
    strain = _periodic_test_strain(rng)
    eps = 1e-5
    dE_stress_a = float((lattice.grad.detach() * (eps * strain)).sum())

    pos_d = pos.detach()
    lattice.requires_grad_(False, clear=True)
    fd4 = ((-2, 1 / 12), (-1, -2 / 3), (+1, +2 / 3), (+2, -1 / 12))
    dE_force_fd = sum(
        weight * float(coul.ewald(pos_d + scale * dx, Z)) for scale, weight in fd4
    )
    assert abs(dE_force_a - dE_force_fd) < 1e-10 * max(abs(dE_force_fd), 1.0)

    dR = eps * (strain @ lattice.Rbasis)
    dE_stress_fd = 0.0
    for scale, weight in fd4:
        lat_s = Lattice(Rbasis=lattice.Rbasis + (scale * dR), periodic=lattice.periodic)
        dE_stress_fd += weight * float(EwaldPeriodic(lat_s, 3)(pos_d, Z))
    assert abs(dE_stress_a - dE_stress_fd) < 1e-10 * max(abs(dE_stress_fd), 1.0)

    # Energy must be independent of Ewald width (controlled by n_ions):
    assert abs(E - float(EwaldPeriodic(lattice, 20)(pos_d, Z))) < 1e-12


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
    lattice = _periodic_test_lattice()
    shape = (16, 16, 16)
    grid = Grid(
        lattice=lattice, symmetries=Symmetries(lattice=lattice), shape=shape, group=None
    )
    rho1 = FieldH(grid)
    rho2 = FieldH(grid)
    rho1.randomize(seed=1)
    rho2.randomize(seed=2)
    coul = Coulomb(grid=grid)
    stress = coul.kernel.stress(rho1, rho2)

    rng = torch.Generator(device=rc.device).manual_seed(123)
    strain = _periodic_test_strain(rng)
    eps = 1e-5
    dE_a = float((stress * (eps * strain)).sum())
    dR = eps * (strain @ lattice.Rbasis)
    dE_fd = 0.0
    for scale, weight in ((-2, 1 / 12), (-1, -2 / 3), (+1, +2 / 3), (+2, -1 / 12)):
        lat_s = Lattice(Rbasis=lattice.Rbasis + (scale * dR), periodic=lattice.periodic)
        g_s = Grid(
            lattice=lat_s,
            symmetries=Symmetries(lattice=lat_s),
            shape=shape,
            group=None,
        )
        c_s = Coulomb(grid=g_s)
        E_s = (
            float(FieldH(g_s, data=rho1.data) ^ c_s.kernel(FieldH(g_s, data=rho2.data)))
            / lat_s.volume
            * lattice.volume
        )
        dE_fd += weight * E_s
    assert abs(dE_a - dE_fd) < 1e-8 * abs(dE_fd)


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
    x = grid.get_mesh("R") / torch.tensor(
        grid.shape, dtype=torch.double, device=rc.device
    )
    p1 = torch.tensor([0.1, 0.2, 0.3], dtype=torch.double, device=rc.device)
    p2 = torch.tensor([0.45, 0.65, 0.72], dtype=torch.double, device=rc.device)
    r1 = lattice.wigner_seitz_cell.wrap((x - p1) @ lattice.Rbasis.T)
    r2 = lattice.wigner_seitz_cell.wrap((x - p2) @ lattice.Rbasis.T)
    w = 0.22
    norm = (2 * np.pi * w**2) ** 1.5
    g1 = torch.exp(-0.5 * r1.square().sum(dim=-1) / w**2) / norm
    g2 = torch.exp(-0.5 * r2.square().sum(dim=-1) / w**2) / norm
    rho_neutral = ~(FieldR(grid, data=g1 - g2))

    coul = Coulomb(grid=grid, n_ions=2)
    E_kernel = 0.5 * float(rho_neutral ^ coul.kernel(rho_neutral))
    pos2 = torch.stack((p1, p2))
    Z2 = torch.tensor([1.0, -1.0], dtype=torch.double, device=rc.device)
    E_ew = float(coul.ewald(pos2, Z2)) + 1.0 / (np.sqrt(np.pi) * w)
    assert abs(E_kernel - E_ew) < 1e-8


@pytest.mark.mpi
def test_periodic_mpi() -> None:
    """Verify MPI-distributed periodic kernel matches sequential version."""
    lattice = _periodic_test_lattice()
    sym = Symmetries(lattice=lattice)
    energies: list[float] = []
    stresses: list[torch.Tensor] = []
    for group in (None, dist.group.WORLD):
        grid = Grid(lattice=lattice, symmetries=sym, shape=(16, 16, 16), group=group)
        rho = FieldH(grid, shape_batch=(2,))
        rho.randomize(seed=1)
        rho1, rho2 = rho
        coulomb = Coulomb(grid=grid)
        energies.append(float(rho1 ^ coulomb.kernel(rho2)))
        stresses.append(coulomb.kernel.stress(rho1, rho2))
    E_seq, E_par = energies
    S_seq, S_par = stresses
    assert abs(E_seq - E_par) < 1e-12 * abs(E_seq)
    assert float((S_seq - S_par).abs().max()) < 1e-12 * float(S_seq.abs().max())
