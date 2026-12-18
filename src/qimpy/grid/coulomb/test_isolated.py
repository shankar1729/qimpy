import numpy as np
import pytest
import torch
import torch.distributed as dist

from qimpy import rc
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid, FieldR, FieldH
from . import Coulomb
from ._isolated import EwaldIsolated


def _isolated_test_lattice() -> Lattice:
    """Return a 0D isolated triclinic lattice with stress enabled."""
    Rbasis = torch.tensor(
        [[12.0, 1.5, 0.7], [-0.4, 13.0, -1.0], [0.6, -0.5, 14.0]],
        dtype=torch.double,
        device=rc.device,
    )
    return Lattice(Rbasis=Rbasis, periodic=(False, False, False), compute_stress=True)


def _isolated_test_strain(rng: torch.Generator) -> torch.Tensor:
    """Return a random symmetric 3x3 strain tensor."""
    strain = torch.randn((3, 3), generator=rng, dtype=torch.double, device=rc.device)
    return 0.5 * (strain + strain.T)


@pytest.mark.mpi_skip
def test_isolated_ewald() -> None:
    """Verify isolated point-charge energy, forces, and stress."""
    lattice = _isolated_test_lattice()
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=(8, 8, 8),
        group=None,
    )
    coul = Coulomb(grid=grid)
    pos = torch.tensor(
        [[0.05, 0.02, -0.03], [-0.11, 0.08, 0.09], [0.04, -0.10, 0.06]],
        dtype=torch.double,
        device=rc.device,
    )
    Z = torch.tensor([1.5, -0.7, 0.4], dtype=torch.double, device=rc.device)

    pos.requires_grad_(True)
    pos.grad = torch.zeros_like(pos)
    lattice.requires_grad_(True, clear=True)
    E = float(coul.ewald(pos, Z))

    # Compare energy against direct pairwise sum:
    r_cart = pos.detach() @ lattice.Rbasis.T
    E_direct = sum(
        float(Z[i] * Z[j] / (r_cart[i] - r_cart[j]).norm())
        for i in range(len(Z))
        for j in range(i)
    )
    assert abs(E - E_direct) < 1e-13

    rng = torch.Generator(device=rc.device).manual_seed(42)
    dx = 1e-4 * torch.empty_like(pos).normal_(generator=rng)
    dE_force_a = float((pos.grad.detach() * dx).sum())
    strain = _isolated_test_strain(rng)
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
        dE_stress_fd += weight * float(EwaldIsolated(lat_s)(pos_d, Z))
    assert abs(dE_stress_a - dE_stress_fd) < 1e-10 * max(abs(dE_stress_fd), 1.0)

    # Verify wrapping around non-zero center and WS boundary check:
    lat_c = Lattice(
        Rbasis=lattice.Rbasis, periodic=lattice.periodic, center=(0.5, 0.5, 0.5)
    )
    assert abs(float(EwaldIsolated(lat_c)(pos_d + 0.5, Z)) - E) < 1e-13
    pos_bad = pos_d.clone()
    pos_bad[0, 0] = -0.3
    pos_bad[1, 0] = 0.3
    with pytest.raises(ValueError):
        coul.ewald(pos_bad, Z)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("analytic", [False, True], ids=["numeric", "analytic"])
def test_isolated_kernel_stress(analytic: bool) -> None:
    """Verify KernelIsolated and KernelSpherical stress against finite differences."""
    lattice = _isolated_test_lattice()
    shape = (24, 24, 24)
    grid = Grid(
        lattice=lattice, symmetries=Symmetries(lattice=lattice), shape=shape, group=None
    )
    rho1 = FieldH(grid)
    rho2 = FieldH(grid)
    rho1.randomize(seed=1)
    rho2.randomize(seed=2)
    radius = 4.0 if analytic else 0.0
    coul = Coulomb(grid=grid, analytic=analytic, radius=radius)
    if analytic:
        with pytest.raises(ValueError):
            Coulomb(grid=grid, analytic=True, radius=100.0)
    stress = coul.kernel.stress(rho1, rho2)

    rng = torch.Generator(device=rc.device).manual_seed(123)
    strain = _isolated_test_strain(rng)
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
        c_s = Coulomb(grid=g_s, analytic=analytic, radius=radius)
        E_s = (
            float(FieldH(g_s, data=rho1.data) ^ c_s.kernel(FieldH(g_s, data=rho2.data)))
            / lat_s.volume
            * lattice.volume
        )
        dE_fd += weight * E_s
    assert abs(dE_a - dE_fd) < 1e-8 * abs(dE_fd)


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
    x = grid.get_mesh("R") / torch.tensor(
        grid.shape, dtype=torch.double, device=rc.device
    )
    p1 = torch.tensor([-0.08, 0.02, -0.04], dtype=torch.double, device=rc.device)
    p2 = torch.tensor([0.10, -0.04, 0.08], dtype=torch.double, device=rc.device)
    r1 = lattice.wigner_seitz_cell.wrap((x - p1) @ lattice.Rbasis.T)
    r2 = lattice.wigner_seitz_cell.wrap((x - p2) @ lattice.Rbasis.T)
    w = 0.28
    norm = (2 * np.pi * w**2) ** 1.5
    g1 = torch.exp(-0.5 * r1.square().sum(dim=-1) / w**2) / norm
    g2 = torch.exp(-0.5 * r2.square().sum(dim=-1) / w**2) / norm
    rho_neutral = ~(FieldR(grid, data=g1 - g2))
    rho_single = ~(FieldR(grid, data=g1))

    c_iso = Coulomb(grid=grid, analytic=False)
    c_sph = Coulomb(grid=grid, analytic=True)

    # Neutral pair:
    E_iso = 0.5 * float(rho_neutral ^ c_iso.kernel(rho_neutral))
    E_sph = 0.5 * float(rho_neutral ^ c_sph.kernel(rho_neutral))
    pos2 = torch.stack((p1, p2))
    Z2 = torch.tensor([1.0, -1.0], dtype=torch.double, device=rc.device)
    E_ew = float(c_iso.ewald(pos2, Z2)) + 1.0 / (np.sqrt(np.pi) * w)
    assert abs(E_iso - E_sph) < 1e-10
    assert abs(E_iso - E_ew) < 1e-8

    # Single charge self-energy:
    self_g = 0.5 / (np.sqrt(np.pi) * w)
    Z1 = torch.tensor([1.0], dtype=torch.double, device=rc.device)
    assert (
        abs(
            0.5 * float(rho_single ^ c_iso.kernel(rho_single))
            - (float(c_iso.ewald(p1[None], Z1)) + self_g)
        )
        < 1e-8
    )
    assert (
        abs(
            0.5 * float(rho_single ^ c_sph.kernel(rho_single))
            - (float(c_sph.ewald(p1[None], Z1)) + self_g)
        )
        < 1e-8
    )


@pytest.mark.mpi
@pytest.mark.parametrize("analytic", [False, True], ids=["numeric", "analytic"])
def test_isolated_mpi(analytic: bool) -> None:
    """Verify MPI-distributed isolated kernels match sequential versions."""
    lattice = _isolated_test_lattice()
    sym = Symmetries(lattice=lattice)
    energies: list[float] = []
    stresses: list[torch.Tensor] = []
    for group in (None, dist.group.WORLD):
        grid = Grid(lattice=lattice, symmetries=sym, shape=(16, 16, 16), group=group)
        rho = FieldH(grid, shape_batch=(2,))
        rho.randomize(seed=1)
        rho1, rho2 = rho
        coulomb = Coulomb(grid=grid, analytic=analytic)
        energies.append(float(rho1 ^ coulomb.kernel(rho2)))
        stresses.append(coulomb.kernel.stress(rho1, rho2))
    E_seq, E_par = energies
    S_seq, S_par = stresses
    assert abs(E_seq - E_par) < 1e-12 * abs(E_seq)
    assert float((S_seq - S_par).abs().max()) < 1e-12 * float(S_seq.abs().max())
