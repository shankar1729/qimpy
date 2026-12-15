import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
import torch.distributed as dist
from scipy.special import k0

from qimpy import rc
from qimpy.io import log_config
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid, FieldR, FieldH
from . import Coulomb
from ._wire import EwaldWire, KernelCylindrical, KernelWire


def _wire_test_lattice(i_dir: int, hexagonal: bool = False) -> Lattice:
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


@pytest.mark.mpi_skip
@pytest.mark.parametrize("i_dir", [0, 1, 2])
@pytest.mark.parametrize("analytic", [False, True])
def test_wire_ewald(i_dir: int, analytic: bool) -> None:
    """Verify 1D Ewald energy, forces, and stress."""
    lattice = _wire_test_lattice(i_dir)
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=(8, 8, 8),
        group=None,
    )
    coul = Coulomb(grid=grid, analytic=analytic)
    pos = torch.tensor(
        [[0.1, 0.2, 0.3], [0.22, 0.15, 0.71], [-0.05, 0.08, 0.52]],
        dtype=torch.double,
        device=rc.device,
    )
    Z = torch.tensor([1.5, -0.7, -0.8], dtype=torch.double, device=rc.device)

    # Forces vs finite difference (use h = 1e-5 with 4th-order Richardson):
    pos.requires_grad_(True)
    pos.grad = torch.zeros_like(pos)
    lattice.requires_grad_(True, clear=True)
    _ = coul.ewald(pos, Z)

    rng = torch.Generator(device=rc.device).manual_seed(42)
    dx = 1e-4 * torch.randn_like(pos, generator=rng)
    dE_force_a = float((pos.grad.detach() * dx).sum())
    strain = torch.randn((3, 3), generator=rng, dtype=torch.double, device=rc.device)
    strain = 0.5 * (strain + strain.T)
    for d in range(3):
        if d != i_dir:
            strain[i_dir, d] = 0.0
            strain[d, i_dir] = 0.0
    eps = 1e-5
    dE_stress_a = float((lattice.grad.detach() * (eps * strain)).sum())

    pos_d = pos.detach()
    lattice.requires_grad_(False, clear=True)
    dE_force_fd = (
        8.0 * float(coul.ewald(pos_d + dx, Z) - coul.ewald(pos_d - dx, Z))
        - float(coul.ewald(pos_d + 2 * dx, Z) - coul.ewald(pos_d - 2 * dx, Z))
    ) / 12.0
    assert abs(dE_force_a - dE_force_fd) < 1e-10 * max(abs(dE_force_fd), 1.0)

    # Stress vs finite difference (orthogonality-preserving strain):
    dR = eps * (strain @ lattice.Rbasis)
    assert isinstance(coul.kernel, KernelWire | KernelCylindrical)
    rho0 = coul.kernel.rho0
    lat_p = Lattice(Rbasis=lattice.Rbasis + dR, periodic=lattice.periodic)
    lat_m = Lattice(Rbasis=lattice.Rbasis - dR, periodic=lattice.periodic)
    dE_stress_fd = 0.5 * float(
        EwaldWire(lat_p, i_dir, rho0)(pos_d, Z)
        - EwaldWire(lat_m, i_dir, rho0)(pos_d, Z)
    )
    assert abs(dE_stress_a - dE_stress_fd) < 1e-7 * max(abs(dE_stress_fd), 1.0)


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
@pytest.mark.parametrize("i_dir", [0, 1, 2])
@pytest.mark.parametrize("analytic", [False, True])
def test_wire_kernel_stress(i_dir: int, analytic: bool) -> None:
    """Verify KernelWire and KernelCylindrical stress against finite differences."""
    lattice = _wire_test_lattice(i_dir)
    shape = tuple(16 if i == i_dir else 32 for i in range(3))
    grid = Grid(
        lattice=lattice, symmetries=Symmetries(lattice=lattice), shape=shape, group=None
    )
    rho1 = FieldH(grid)
    rho2 = FieldH(grid)
    rho1.randomize(seed=1)
    rho2.randomize(seed=2)
    radius = 4.0 if analytic else 0.0
    coul = Coulomb(grid=grid, analytic=analytic, radius=radius)
    stress = coul.kernel.stress(rho1, rho2)

    rng = torch.Generator(device=rc.device).manual_seed(123)
    strain = torch.randn((3, 3), generator=rng, dtype=torch.double, device=rc.device)
    strain = 0.5 * (strain + strain.T)
    for d in range(3):
        if d != i_dir:
            strain[i_dir, d] = 0.0
            strain[d, i_dir] = 0.0
    eps = 1e-5
    dE_a = float((stress * (eps * strain)).sum())
    dR = eps * (strain @ lattice.Rbasis)
    lat_p = Lattice(Rbasis=lattice.Rbasis + dR, periodic=lattice.periodic)
    lat_m = Lattice(Rbasis=lattice.Rbasis - dR, periodic=lattice.periodic)
    gp = Grid(
        lattice=lat_p, symmetries=Symmetries(lattice=lat_p), shape=shape, group=None
    )
    gm = Grid(
        lattice=lat_m, symmetries=Symmetries(lattice=lat_m), shape=shape, group=None
    )
    cp = Coulomb(grid=gp, analytic=analytic, radius=radius)
    cm = Coulomb(grid=gm, analytic=analytic, radius=radius)
    Ep = (
        float(FieldH(gp, data=rho1.data) ^ cp.kernel(FieldH(gp, data=rho2.data)))
        / lat_p.volume
        * lattice.volume
    )
    Em = (
        float(FieldH(gm, data=rho1.data) ^ cm.kernel(FieldH(gm, data=rho2.data)))
        / lat_m.volume
        * lattice.volume
    )
    dE_fd = 0.5 * (Ep - Em)
    assert abs(dE_a - dE_fd) < 1e-6 * abs(dE_fd)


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
    x = grid.get_mesh("R") / torch.tensor(
        grid.shape, dtype=torch.double, device=rc.device
    )
    p1 = torch.tensor([0.05, 0.02, 0.2], dtype=torch.double, device=rc.device)
    p2 = torch.tensor([-0.03, 0.04, 0.6], dtype=torch.double, device=rc.device)
    r1 = lattice.wigner_seitz_cell.wrap((x - p1) @ lattice.Rbasis.T)
    r2 = lattice.wigner_seitz_cell.wrap((x - p2) @ lattice.Rbasis.T)
    w = 0.28
    norm = (2 * np.pi * w**2) ** 1.5
    g1 = torch.exp(-0.5 * r1.square().sum(dim=-1) / w**2) / norm
    g2 = torch.exp(-0.5 * r2.square().sum(dim=-1) / w**2) / norm
    rho_neutral = ~(FieldR(grid, data=g1 - g2))
    rho_single = ~(FieldR(grid, data=g1))

    c_wire = Coulomb(grid=grid, analytic=False)
    c_cyl = Coulomb(grid=grid, analytic=True)

    # Neutral pair: KernelWire == KernelCylindrical == EwaldWire + Gaussian self-energy
    E_wire = 0.5 * float(rho_neutral ^ c_wire.kernel(rho_neutral))
    E_cyl = 0.5 * float(rho_neutral ^ c_cyl.kernel(rho_neutral))
    pos2 = torch.stack((p1, p2))
    Z2 = torch.tensor([1.0, -1.0], dtype=torch.double, device=rc.device)
    E_ew = float(c_wire.ewald(pos2, Z2)) + 1.0 / (np.sqrt(np.pi) * w)
    assert abs(E_wire - E_cyl) < 1e-10
    assert abs(E_wire - E_ew) < 1e-8

    # Single charge: checks rho0 consistency between Kernel and Ewald
    self_g = 0.5 / (np.sqrt(np.pi) * w)
    Z1 = torch.tensor([1.0], dtype=torch.double, device=rc.device)
    assert (
        abs(
            0.5 * float(rho_single ^ c_wire.kernel(rho_single))
            - (float(c_wire.ewald(p1[None], Z1)) + self_g)
        )
        < 1e-8
    )
    assert (
        abs(
            0.5 * float(rho_single ^ c_cyl.kernel(rho_single))
            - (float(c_cyl.ewald(p1[None], Z1)) + self_g)
        )
        < 1e-8
    )


@pytest.mark.mpi
@pytest.mark.parametrize("i_dir", [0, 1, 2])
@pytest.mark.parametrize("analytic", [False, True])
def test_wire_mpi(i_dir: int, analytic: bool) -> None:
    """Verify MPI-distributed wire kernels match sequential versions."""
    lattice = _wire_test_lattice(i_dir)
    sym = Symmetries(lattice=lattice)
    grid_seq = Grid(lattice=lattice, symmetries=sym, shape=(16, 16, 16), group=None)
    grid_par = Grid(
        lattice=lattice, symmetries=sym, shape=(16, 16, 16), group=dist.group.WORLD
    )
    rho1_seq = FieldH(grid_seq)
    rho2_seq = FieldH(grid_seq)
    rho1_seq.randomize(seed=1)
    rho2_seq.randomize(seed=2)
    rho1_par = rho1_seq.to(grid_par)
    rho2_par = rho2_seq.to(grid_par)

    c_seq = Coulomb(grid=grid_seq, analytic=analytic)
    c_par = Coulomb(grid=grid_par, analytic=analytic)
    E_seq = float(rho1_seq ^ c_seq.kernel(rho2_seq))
    E_par = float(rho1_par ^ c_par.kernel(rho2_par))
    S_seq = c_seq.kernel.stress(rho1_seq, rho2_seq)
    S_par = c_par.kernel.stress(rho1_par, rho2_par)
    assert abs(E_seq - E_par) < 1e-12 * abs(E_seq)
    assert float((S_seq - S_par).abs().max()) < 1e-12 * float(S_seq.abs().max())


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
