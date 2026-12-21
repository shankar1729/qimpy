import numpy as np
import pytest
import torch

from qimpy import rc
from qimpy.conftest import check_derivative
from qimpy.lattice import Lattice, WignerSeitz
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid, FieldC, FieldG, FieldR
from . import ExchangeKernel, Regularization
from ._isolated import KernelIsolated, KernelSpherical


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
        ExchangeKernel(grid=grid, regularization="auxiliary-function")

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
@pytest.mark.parametrize(
    "regularization", ["spherical-truncated", "wigner-seitz-truncated"]
)
@pytest.mark.parametrize("is_complex", [False, True], ids=["FieldR", "FieldC"])
def test_exchange_kernel_embed(
    regularization: Regularization, is_complex: bool
) -> None:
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
        regularization=regularization,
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
    exx_k(n1, dk)
    assert exx_k.embedder.grid_large.lattice.volume == pytest.approx(lattice.volume * 8)


def _exx_ws_test_lattice(
    *, periodic: bool = True, compute_stress: bool = False
) -> Lattice:
    Rbasis = torch.tensor(
        [[5.5, 0.4, -0.2], [0.0, 6.0, 0.3], [0.2, -0.1, 6.5]],
        dtype=torch.double,
        device=rc.device,
    )
    return Lattice(
        Rbasis=Rbasis,
        periodic=(periodic, periodic, periodic),
        compute_stress=compute_stress,
    )


def _band_limited_field(grid: Grid, *, seed: int, max_iG: int = 2) -> FieldC:
    """Return random `FieldC` with Fourier modes restricted to `|iG| <= max_iG`."""
    f = FieldC(grid)
    f.randomize(seed=seed)
    n_G = ~f
    iG = grid.get_mesh("G")
    mask = (iG.abs() <= max_iG).all(dim=-1)
    return ~FieldG(grid, data=n_G.data * mask)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("omega", [0.0, 0.2], ids=["unscreened", "screened"])
def test_exchange_kernel_wigner_seitz(omega: float) -> None:
    """Verify k-mesh WS kernel against explicit supercell, cache reset, and high omega."""
    lattice = _exx_ws_test_lattice()
    shape = (8, 8, 8)
    k_size = (2, 2, 1)
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice, override="identity"),
        shape=shape,
        group=None,
    )
    exx_k = ExchangeKernel(
        grid=grid, k_size=k_size, regularization="wigner-seitz-truncated", omega=omega
    )
    assert isinstance(exx_k.kernel, KernelIsolated)

    # Matching explicit 2x2x1 isolated supercell reference:
    k_scale = torch.tensor(k_size, dtype=torch.double, device=rc.device)
    lat_super = Lattice(
        Rbasis=lattice.Rbasis * k_scale,
        periodic=(False, False, False),
    )
    shape_super = tuple(s * k for s, k in zip(shape, k_size))
    grid_super = Grid(
        lattice=lat_super,
        symmetries=Symmetries(lattice=lat_super, override="identity"),
        shape=shape_super,
        group=None,
    )
    kernel_super = ExchangeKernel(
        grid=grid_super,
        k_size=(1, 1, 1),
        regularization="wigner-seitz-truncated",
        omega=omega,
    )

    n1 = _band_limited_field(grid, seed=11)
    n2 = _band_limited_field(grid, seed=17)
    x_super = grid_super.get_mesh("R").to(torch.double) / torch.tensor(
        shape, dtype=torch.double, device=rc.device
    )
    n1_super_base = n1.data.repeat(*k_size)
    n2_super_base = n2.data.repeat(*k_size)

    for dk_tup in ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0)):
        dk = torch.tensor(dk_tup, dtype=torch.double, device=rc.device)
        phase = torch.exp(2j * np.pi * (x_super @ dk))
        n1_super = FieldC(grid_super, data=n1_super_base * phase)
        n2_super = FieldC(grid_super, data=n2_super_base * phase)
        e_ref = float((n1_super ^ kernel_super(n2_super)).real) / np.prod(k_size)
        e_got = float((n1 ^ exx_k(n2, dk_tup)).real)
        assert np.isclose(e_got, e_ref, rtol=1e-12, atol=1e-12)

    # Updating lattice in place must invalidate cached kernels:
    lattice.update(1.1 * lattice.Rbasis, report_change=False)
    dk = torch.tensor([0.25, -0.15, 0.1], dtype=torch.double, device=rc.device)
    exx_ref = ExchangeKernel(
        grid=grid, k_size=k_size, regularization="wigner-seitz-truncated", omega=omega
    )
    assert torch.allclose(
        exx_k.kernel.get_kernel(is_complex=True, delta_k=dk, omega=omega),
        exx_ref.kernel.get_kernel(is_complex=True, delta_k=dk, omega=omega),
        rtol=1e-12,
        atol=1e-12,
    )

    # Large omega hits skip_real branch and matches periodic short-range kernel:
    omega_hi = 20.0
    got_hi = exx_k.kernel.get_kernel(is_complex=True, delta_k=dk, omega=omega_hi)
    q = ((grid.get_mesh("G").to(torch.double) + dk) @ lattice.Gbasis.T).norm(dim=-1)
    q_sq = q.square()
    ref_hi = torch.where(
        q > 0.0,
        4.0 * np.pi * (1.0 - torch.exp(-0.25 * q_sq / (omega_hi**2))) / q_sq,
        torch.full_like(q, np.pi / (omega_hi**2)),
    )
    assert torch.allclose(got_hi, ref_hi, rtol=1e-12, atol=1e-12)


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    ("is_complex", "delta_k", "omega"),
    [
        (False, None, 0.0),
        (True, (0.25, 0.25, 0.0), 0.2),
    ],
    ids=["FieldR-unscreened", "FieldC-dk-screened"],
)
def test_exchange_kernel_wigner_seitz_stress(
    is_complex: bool, delta_k: tuple[float, float, float] | None, omega: float
) -> None:
    """Verify k-mesh KernelIsolated stress against 4th-order finite differences."""
    lattice = _exx_ws_test_lattice(compute_stress=True)
    shape = (24, 24, 24)
    k_size = (2, 2, 1)
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice, override="identity"),
        shape=shape,
        group=None,
    )
    FieldSpace = FieldC if is_complex else FieldR
    n1 = FieldSpace(grid)
    n2 = FieldSpace(grid)
    n1.randomize(seed=3)
    n2.randomize(seed=5)

    exx_k = ExchangeKernel(
        grid=grid, k_size=k_size, regularization="wigner-seitz-truncated", omega=omega
    )
    assert isinstance(exx_k.kernel, KernelIsolated)
    dk_t = (
        None
        if delta_k is None
        else torch.tensor(delta_k, dtype=torch.double, device=rc.device)
    )
    stress_kernel = exx_k.kernel.get_stress_kernel(
        is_complex=is_complex, delta_k=dk_t, omega=omega
    )
    stress = (n1 ^ n2.convolve(stress_kernel)).real

    rng = torch.Generator(device=rc.device).manual_seed(123)
    strain = torch.randn((3, 3), generator=rng, dtype=torch.double, device=rc.device)
    strain = 0.5 * (strain + strain.T)
    dE_a = float((stress * strain).sum())
    dR = strain @ lattice.Rbasis

    def eval_stress(delta: torch.Tensor) -> float:
        lat_s = Lattice(Rbasis=lattice.Rbasis + delta, periodic=(True, True, True))
        g_s = Grid(
            lattice=lat_s,
            symmetries=Symmetries(lattice=lat_s, override="identity"),
            shape=shape,
            group=None,
        )
        exx_s = ExchangeKernel(
            grid=g_s,
            k_size=k_size,
            regularization="wigner-seitz-truncated",
            omega=omega,
        )
        return (
            float(
                (
                    FieldSpace(g_s, data=n1.data)
                    ^ exx_s(FieldSpace(g_s, data=n2.data), delta_k)
                ).real
            )
            / lat_s.volume
            * lattice.volume
        )

    check_derivative(eval_stress, dR, 1e-6, dE_a, rtol=1e-7, atol=0.0)


@pytest.mark.mpi_skip
def test_wigner_seitz_boundary_symmetrization() -> None:
    """Verify `wrap_symmetrized` weights and C4 symmetry at supercell zone corner."""
    ws = WignerSeitz(4.0 * torch.eye(3, dtype=torch.double, device=rc.device))
    pts = torch.tensor(
        [
            [0.5, 0.0, 0.0],  # interior -> 1 image
            [2.0, 0.0, 0.0],  # face -> 2 images
            [2.0, 2.0, 0.0],  # edge -> 4 images
            [2.0, 2.0, 2.0],  # corner -> 8 images
        ],
        dtype=torch.double,
        device=rc.device,
    )
    _, bdy_idx, r_bdy, w_bdy = ws.wrap_symmetrized(pts)
    assert bdy_idx is not None and r_bdy is not None and w_bdy is not None
    assert bdy_idx.tolist() == [1, 2, 3]
    expected_counts = [2, 4, 8]
    for k, n_img in enumerate(expected_counts):
        active = w_bdy[k] > 0
        assert int(active.sum().item()) == n_img
        assert torch.allclose(
            w_bdy[k, active],
            torch.full((n_img,), 1.0 / n_img, dtype=torch.double, device=rc.device),
        )
        norms = r_bdy[k, active].norm(dim=-1)
        assert torch.allclose(norms, norms[:1].expand_as(norms), atol=1e-12)

    # Check exact C4 equivariance of 4x4x1 WS exchange kernel at corner delta_k:
    lattice = Lattice(
        Rbasis=4.0 * torch.eye(3, dtype=torch.double, device=rc.device),
        periodic=(True, True, True),
    )
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice, override="identity"),
        shape=(8, 8, 8),
        group=None,
    )
    exx_k = ExchangeKernel(
        grid=grid, k_size=(4, 4, 1), regularization="wigner-seitz-truncated"
    )
    assert isinstance(exx_k.kernel, KernelIsolated)
    dk = torch.tensor([0.25, 0.25, 0.0], dtype=torch.double, device=rc.device)
    dk_rot = torch.tensor([-0.25, 0.25, 0.0], dtype=torch.double, device=rc.device)
    K1 = exx_k.kernel.get_kernel(is_complex=True, delta_k=dk)
    K2 = exx_k.kernel.get_kernel(is_complex=True, delta_k=dk_rot)
    # 90-degree z-rotation in reciprocal fractional coords: (ix, iy, iz) -> (-iy, ix, iz),
    # restricting to inner indices without Nyquist ambiguity (-3..3):
    iG = grid.get_mesh("G")
    inner = (iG.abs() <= 3).all(dim=-1)
    ix, iy, iz = iG[inner].unbind(-1)
    K1_at = K1[ix % 8, iy % 8, iz % 8]
    K2_rot = K2[(-iy) % 8, ix % 8, iz % 8]
    assert torch.allclose(K1_at, K2_rot, rtol=1e-12, atol=1e-12)
