import numpy as np
import pytest
import torch
import torch.distributed as dist
from scipy.special import k0

from qimpy import rc
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid, FieldR, FieldH
from . import Coulomb
from ._slab import EwaldSlab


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


def _slab_test_strain(
    lattice: Lattice, i_dir: int, rng: torch.Generator
) -> torch.Tensor:
    """Return a random, orthogonality-preserving strain tensor for a 2D slab."""
    strain = torch.randn((3, 3), generator=rng, dtype=torch.double, device=rc.device)
    strain = 0.5 * (strain + strain.T)
    z_hat = lattice.Rbasis[:, i_dir] / lattice.Rbasis[:, i_dir].norm()
    z_proj = torch.outer(z_hat, z_hat)
    plane_proj = torch.eye(3, dtype=torch.double, device=rc.device) - z_proj
    return plane_proj @ strain @ plane_proj + z_proj @ strain @ z_proj


@pytest.mark.mpi_skip
@pytest.mark.parametrize("i_dir", [0, 1, 2])
def test_slab_ewald(i_dir: int) -> None:
    """Verify 2D slab Ewald energy, forces, and stress."""
    lattice = _slab_test_lattice(i_dir)
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=(8, 8, 8),
        group=None,
    )
    coul = Coulomb(grid=grid)
    # Keep positions centered around lattice.center=(0,0,0) along truncated axis:
    pos = torch.tensor(
        [[0.05, 0.12, -0.08], [-0.14, 0.04, 0.07], [0.11, -0.09, 0.02]],
        dtype=torch.double,
        device=rc.device,
    )
    Z = torch.tensor([1.5, -0.7, -0.8], dtype=torch.double, device=rc.device)

    pos.requires_grad_(True)
    pos.grad = torch.zeros_like(pos)
    lattice.requires_grad_(True, clear=True)
    _ = coul.ewald(pos, Z)

    rng = torch.Generator(device=rc.device).manual_seed(42)
    dx = 1e-4 * torch.empty_like(pos).normal_(generator=rng)
    dE_force_a = float((pos.grad.detach() * dx).sum())
    strain = _slab_test_strain(lattice, i_dir, rng)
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
        dE_stress_fd += weight * float(EwaldSlab(lat_s, i_dir)(pos_d, Z))
    assert abs(dE_stress_a - dE_stress_fd) < 1e-10 * max(abs(dE_stress_fd), 1.0)

    # Verify wrapping around non-zero center and separation boundary check:
    E_ref = float(coul.ewald(pos_d, Z))
    lat_c = Lattice(
        Rbasis=lattice.Rbasis, periodic=lattice.periodic, center=(0.5, 0.5, 0.5)
    )
    assert abs(float(EwaldSlab(lat_c, i_dir)(pos_d + 0.5, Z)) - E_ref) < 1e-13
    pos_bad = pos_d.clone()
    pos_bad[0, i_dir] = -0.3
    pos_bad[1, i_dir] = 0.3
    with pytest.raises(ValueError):
        coul.ewald(pos_bad, Z)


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
    lattice = _slab_test_lattice(i_dir)
    shape = tuple(32 if i == i_dir else 16 for i in range(3))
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
    strain = _slab_test_strain(lattice, i_dir, rng)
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
def test_slab_kernel_ewald_consistency() -> None:
    """Verify KernelSlab and EwaldSlab consistency on a hexagonal slab cell."""
    lattice = _slab_test_lattice(2, hexagonal=True)
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=(32, 32, 64),
        group=None,
    )
    x = grid.get_mesh("R") / torch.tensor(
        grid.shape, dtype=torch.double, device=rc.device
    )
    p1 = torch.tensor([0.15, 0.25, 0.08], dtype=torch.double, device=rc.device)
    p2 = torch.tensor([-0.2, 0.35, -0.07], dtype=torch.double, device=rc.device)
    r1 = lattice.wigner_seitz_cell.wrap((x - p1) @ lattice.Rbasis.T)
    r2 = lattice.wigner_seitz_cell.wrap((x - p2) @ lattice.Rbasis.T)
    w = 0.38
    norm = (2 * np.pi * w**2) ** 1.5
    g1 = torch.exp(-0.5 * r1.square().sum(dim=-1) / w**2) / norm
    g2 = torch.exp(-0.5 * r2.square().sum(dim=-1) / w**2) / norm
    rho_neutral = ~(FieldR(grid, data=g1 - g2))

    coul = Coulomb(grid=grid)
    E_slab = 0.5 * float(rho_neutral ^ coul.kernel(rho_neutral))
    pos2 = torch.stack((p1, p2))
    Z2 = torch.tensor([1.0, -1.0], dtype=torch.double, device=rc.device)
    E_ew = float(coul.ewald(pos2, Z2)) + 1.0 / (np.sqrt(np.pi) * w)
    assert abs(E_slab - E_ew) < 1e-8


@pytest.mark.mpi
@pytest.mark.parametrize("i_dir", [0, 1, 2])
def test_slab_mpi(i_dir: int) -> None:
    """Verify MPI-distributed slab kernel matches sequential version."""
    lattice = _slab_test_lattice(i_dir)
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
