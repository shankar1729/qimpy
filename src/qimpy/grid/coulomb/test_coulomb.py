import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
import torch.distributed as dist

from qimpy import rc
from qimpy.io import log_config
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid, FieldR, FieldH
from . import Coulomb
from ._coulomb import KernelEmbed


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
    lattice = grid.lattice
    x = grid.get_mesh("R") / torch.tensor(
        grid.shape, dtype=torch.double, device=rc.device
    )
    r = lattice.wigner_seitz_cell.wrap((x - pos) @ lattice.Rbasis.T)
    norm = (2 * np.pi * w**2) ** 1.5
    return torch.exp(-0.5 * r.square().sum(dim=-1) / w**2) / norm


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    "periodic",
    [(True, True, False), (False, False, True), (False, False, False)],
    ids=["slab", "wire", "isolated"],
)
def test_embed_kernel_ewald_consistency(periodic: tuple[bool, bool, bool]) -> None:
    """Verify KernelEmbed energy matches Ewald for localized Gaussians."""
    lattice = _embed_test_lattice(periodic)
    shape = tuple(32 if p else 40 for p in periodic)
    grid = Grid(
        lattice=lattice, symmetries=Symmetries(lattice=lattice), shape=shape, group=None
    )
    p1 = torch.tensor([-0.12, 0.02, -0.08], dtype=torch.double, device=rc.device)
    p2 = torch.tensor([0.14, -0.05, 0.10], dtype=torch.double, device=rc.device)
    w = 0.35
    rho_neutral = ~(
        FieldR(grid, data=_embed_gaussian(grid, p1, w) - _embed_gaussian(grid, p2, w))
    )
    coul = Coulomb(grid=grid, embed=True)
    assert isinstance(coul.kernel, KernelEmbed)
    assert coul.kernel.G0_correction == 0.0
    E_kernel = 0.5 * float(rho_neutral ^ coul.kernel(rho_neutral))
    pos2 = torch.stack((p1, p2))
    Z2 = torch.tensor([1.0, -1.0], dtype=torch.double, device=rc.device)
    E_ew = float(coul.ewald(pos2, Z2)) + 1.0 / (np.sqrt(np.pi) * w)
    assert abs(E_kernel - E_ew) < 1e-7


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
    stress = coul.kernel.stress(rho1, rho2)

    rng = torch.Generator(device=rc.device).manual_seed(123)
    strain = torch.randn((3, 3), generator=rng, dtype=torch.double, device=rc.device)
    strain = 0.5 * (strain + strain.T)
    for i in range(3):
        for j in range(3):
            if periodic[i] != periodic[j]:
                strain[i, j] = 0.0

    eps = 1e-5
    dE_a = float((stress * (eps * strain)).sum())
    dR = eps * (strain @ lattice.Rbasis)
    dE_fd = 0.0
    for scale, weight in ((-2, 1 / 12), (-1, -2 / 3), (+1, +2 / 3), (+2, -1 / 12)):
        lat_s = Lattice(Rbasis=lattice.Rbasis + (scale * dR), periodic=periodic)
        g_s = Grid(
            lattice=lat_s,
            symmetries=Symmetries(lattice=lat_s),
            shape=shape,
            group=None,
        )
        c_s = Coulomb(grid=g_s, embed=True)
        E_s = (
            float(FieldH(g_s, data=rho1.data) ^ c_s.kernel(FieldH(g_s, data=rho2.data)))
            / lat_s.volume
            * lattice.volume
        )
        dE_fd += weight * E_s
    assert abs(dE_a - dE_fd) < 1e-8 * abs(dE_fd)


@pytest.mark.mpi
@pytest.mark.parametrize(
    "periodic",
    [(True, True, False), (False, False, True), (False, False, False)],
    ids=["slab", "wire", "isolated"],
)
def test_embed_mpi(periodic: tuple[bool, bool, bool]) -> None:
    """Verify MPI-distributed KernelEmbed matches sequential version."""
    lattice = _embed_test_lattice(periodic)
    sym = Symmetries(lattice=lattice)
    energies: list[float] = []
    stresses: list[torch.Tensor] = []
    for group in (None, dist.group.WORLD):
        grid = Grid(lattice=lattice, symmetries=sym, shape=(12, 12, 12), group=group)
        rho = FieldH(grid, shape_batch=(2,))
        rho.randomize(seed=1)
        rho1, rho2 = rho
        coul = Coulomb(grid=grid, embed=True)
        energies.append(float(rho1 ^ coul.kernel(rho2)))
        stresses.append(coul.kernel.stress(rho1, rho2))
    E_seq, E_par = energies
    S_seq, S_par = stresses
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
