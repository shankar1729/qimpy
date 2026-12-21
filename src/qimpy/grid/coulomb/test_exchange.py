import numpy as np
import pytest
import torch

from qimpy import rc
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid, FieldC, FieldR
from . import ExchangeKernel
from ._isolated import KernelSpherical


def _direct_spherical(
    lattice: Lattice, iG: torch.Tensor, radius: float, delta_k: torch.Tensor | None
) -> torch.Tensor:
    if delta_k is not None:
        iG = iG + delta_k
    q = (iG @ lattice.Gbasis.T).norm(dim=-1)
    q_nonzero = q != 0.0
    out = torch.full_like(q, 2.0 * np.pi * radius**2)
    q_nz = q[q_nonzero]
    out[q_nonzero] = 4.0 * np.pi * (1.0 - torch.cos(radius * q_nz)) / q_nz.square()
    return out


@pytest.mark.mpi_skip
def test_exchange_kernel_spherical() -> None:
    """Verify spherical ExchangeKernel at finite delta_k, lattice updates, and errors."""
    Rbasis = torch.tensor(
        [[6.0, 0.5, 0.0], [0.0, 6.5, -0.3], [0.2, 0.0, 7.0]],
        dtype=torch.double,
        device=rc.device,
    )
    lattice = Lattice(Rbasis=Rbasis, periodic=(True, True, True))
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice, override="identity"),
        shape=(8, 8, 8),
        group=None,
    )
    k_size = (2, 2, 2)
    exx_k = ExchangeKernel(
        grid=grid, k_size=k_size, regularization="spherical-truncated"
    )
    assert isinstance(exx_k.kernel, KernelSpherical)

    dk = torch.tensor([0.25, -0.3, 0.1], dtype=torch.double, device=rc.device)
    for is_complex, dk_val in ((False, None), (True, dk)):
        mesh = grid.get_mesh("G" if is_complex else "H").to(torch.double)
        Rc = (3.0 * lattice.volume * 8 / (4.0 * np.pi)) ** (1.0 / 3)
        got = exx_k.kernel.get_kernel(is_complex=is_complex, delta_k=dk_val)
        ref = _direct_spherical(lattice, mesh, Rc, dk_val)
        assert torch.allclose(got, ref, rtol=1e-12, atol=1e-12)

    # Updating lattice in place must invalidate cached kernels:
    lattice.update(1.1 * Rbasis, report_change=False)
    Rc_new = (3.0 * lattice.volume * 8 / (4.0 * np.pi)) ** (1.0 / 3)
    got_new = exx_k.kernel.get_kernel(is_complex=True, delta_k=dk)
    ref_new = _direct_spherical(
        lattice, grid.get_mesh("G").to(torch.double), Rc_new, dk
    )
    assert torch.allclose(got_new, ref_new, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError):
        ExchangeKernel(grid=grid, regularization="unknown")  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        ExchangeKernel(grid=grid, regularization="wigner-seitz-truncated")

    lat_slab = Lattice(
        Rbasis=torch.diag(
            torch.tensor([6.0, 6.0, 8.0], dtype=torch.double, device=rc.device)
        ),
        periodic=(True, True, False),
    )
    grid_slab = Grid(
        lattice=lat_slab,
        symmetries=Symmetries(lattice=lat_slab, override="identity"),
        shape=(8, 8, 8),
        group=None,
    )
    with pytest.raises(ValueError):
        ExchangeKernel(grid=grid_slab, k_size=(2, 2, 2), embed=True)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("is_complex", [False, True], ids=["FieldR", "FieldC"])
def test_exchange_kernel_embed(is_complex: bool) -> None:
    """Verify ExchangeKernel with Embedder for both FieldR and FieldC."""
    Rbasis = torch.tensor(
        [[7.0, 0.8, 0.3], [-0.4, 7.5, -0.5], [0.2, -0.3, 8.0]],
        dtype=torch.double,
        device=rc.device,
    )
    lattice = Lattice(Rbasis=Rbasis, periodic=(False, False, False))
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice, override="identity"),
        shape=(10, 10, 10),
        group=None,
    )
    exx_k = ExchangeKernel(
        grid=grid,
        k_size=(1, 1, 1),
        regularization="spherical-truncated",
        embed=True,
    )
    assert exx_k.embedder is not None
    assert exx_k.embedder.grid_large.shape == (20, 20, 20)

    FieldSpace = FieldC if is_complex else FieldR
    n1 = FieldSpace(grid, shape_batch=(2, 2))
    n2 = FieldSpace(grid, shape_batch=(2, 2))
    n1.randomize(seed=1)
    n2.randomize(seed=2)
    dk = (0.15, -0.2, 0.05) if is_complex else None
    v1 = exx_k(n1, dk)
    v2 = exx_k(n2, dk)
    assert isinstance(v1, FieldSpace)
    lhs = n1 ^ v2
    rhs = v1 ^ n2
    assert torch.allclose(lhs, rhs, rtol=1e-12, atol=1e-12)

    # Verify lattice update rebuilds embedder and kernel:
    lattice.update(1.05 * Rbasis, report_change=False)
    v1_new = exx_k(n1, dk)
    assert exx_k.embedder.grid_large.lattice.volume == pytest.approx(lattice.volume * 8)
    assert torch.allclose(n1 ^ exx_k(n2, dk), v1_new ^ n2, rtol=1e-12, atol=1e-12)
