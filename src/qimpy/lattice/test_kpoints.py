from __future__ import annotations

import pytest
import torch

from qimpy import dft, rc
from qimpy.conftest import CrystalGeometry
from qimpy.mpi import ProcessGrid
from qimpy.symmetries import Symmetries
from . import Kmesh, Lattice


def _wrap(x: torch.Tensor) -> torch.Tensor:
    return x - x.round()


def _full_mesh(size: tuple[int, ...], offset: tuple[float, ...]) -> torch.Tensor:
    grids1d = [
        (offset[i] + torch.arange(size[i], device=rc.device)) / size[i]
        for i in range(3)
    ]
    mesh = torch.stack(torch.meshgrid(*tuple(grids1d), indexing="ij")).view(3, -1).T
    return _wrap(mesh)


def _check_kmesh_invariants(kmesh: Kmesh, sym: Symmetries) -> None:
    assert abs(float(kmesh.wk.sum().item()) - 1.0) < 1e-13
    mesh = _full_mesh(kmesh.size, kmesh.offset)
    i_red = kmesh.i_reduced.flatten()
    i_sym = kmesh.i_sym.flatten()
    inv = kmesh.invert.flatten()
    mapped = inv[:, None] * torch.einsum("kj, kji -> ki", mesh, sym.rot[i_sym])
    diff = _wrap(mapped - kmesh.k[i_red])
    assert diff.abs().max() < sym.tolerance
    _, counts = torch.unique(i_red, return_counts=True)
    assert torch.allclose(kmesh.wk, counts / len(mesh))


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    "system, size, offset, expected_nk",
    [
        (dict(name="cubic", a=5.0), (4, 4, 4), (0.0, 0.0, 0.0), 10),
        (dict(name="cubic", a=5.0), (4, 4, 4), (0.5, 0.5, 0.5), 4),
        (dict(name="hexagonal", a=4.0, c=6.0), (6, 6, 4), (0.0, 0.0, 0.0), 21),
    ],
    ids=["cubic-gamma", "cubic-shifted", "hexagonal"],
)
def test_kmesh_reduction(
    system: dict,
    size: tuple[int, int, int],
    offset: tuple[float, float, float],
    expected_nk: int,
) -> None:
    """Verify standard k-mesh IBZ reduction, weights, and symmetry maps."""
    lattice = Lattice(system=system)
    sym = Symmetries(lattice=lattice)
    process_grid = ProcessGrid("kb", (-1, 1))
    kmesh = Kmesh(
        process_grid=process_grid,
        symmetries=sym,
        lattice=lattice,
        size=size,
        offset=offset,
    )
    assert len(kmesh.k) == expected_nk
    _check_kmesh_invariants(kmesh, sym)


@pytest.mark.mpi_skip
def test_kmesh_inversion() -> None:
    """Verify explicit k-inversion reduction and disable/offset handling."""
    lattice = CrystalGeometry.build("Oh_cubic").lattice
    # Identity-only and polar non-centrosymmetric groups lack spatial inversion:
    sym_id = Symmetries(lattice=lattice, override="identity")
    process_grid = ProcessGrid("kb", (-1, 1))

    k_inv = Kmesh(
        process_grid=process_grid,
        symmetries=sym_id,
        lattice=lattice,
        size=(4, 4, 4),
        use_inversion=True,
    )
    # 4^3 = 64 -> 8 self-conjugate Gamma/boundary points + 56/2 = 28 pairs -> 36:
    assert len(k_inv.k) == 36
    assert int(k_inv.invert.min().item()) == -1
    _check_kmesh_invariants(k_inv, sym_id)

    k_no_inv = Kmesh(
        process_grid=process_grid,
        symmetries=sym_id,
        lattice=lattice,
        size=(4, 4, 4),
        use_inversion=False,
    )
    assert len(k_no_inv.k) == 64
    assert int(k_no_inv.invert.min().item()) == 1
    _check_kmesh_invariants(k_no_inv, sym_id)

    # Shifted offset breaking -k inversion must fall back to full 64 points:
    k_shift = Kmesh(
        process_grid=process_grid,
        symmetries=sym_id,
        lattice=lattice,
        size=(4, 4, 4),
        offset=(0.1, 0.0, 0.0),
        use_inversion=True,
    )
    assert len(k_shift.k) == 64
    assert int(k_shift.invert.min().item()) == 1
    _check_kmesh_invariants(k_shift, sym_id)

    # Polar symmetry group (C4v, 8 ops, no -I):
    geom_polar = CrystalGeometry.build("C4v_polar")
    sym_polar = Symmetries(
        lattice=geom_polar.lattice, labeled_positions=geom_polar.labeled_positions
    )
    assert sym_polar.i_inv == []
    k_pol = Kmesh(
        process_grid=process_grid,
        symmetries=sym_polar,
        lattice=geom_polar.lattice,
        size=(4, 4, 4),
        use_inversion=True,
    )
    # 6 irreducible (kx, ky) x 3 kz in [0, 0.5] under C4v + inversion (= D4h) -> 18:
    assert len(k_pol.k) == 18
    assert int(k_pol.invert.min().item()) == -1
    _check_kmesh_invariants(k_pol, sym_polar)


@pytest.mark.mpi_skip
def test_kmesh_subgroup_incommensurate() -> None:
    """Verify incommensurate mesh reduces strictly to its valid symmetry subgroup."""
    lattice = Lattice(system=dict(name="cubic", a=5.0))
    sym_cubic = Symmetries(lattice=lattice)
    sym_tetra_x = Symmetries(
        lattice=Lattice(system=dict(name="tetragonal", a=5.0, c=6.0))
    )
    # Swap axes to align unique axis along x by comparing against tetragonal on (6, 6, 4):
    process_grid = ProcessGrid("kb", (-1, 1))
    k_sub = Kmesh(
        process_grid=process_grid, symmetries=sym_cubic, lattice=lattice, size=(6, 6, 4)
    )
    k_ref = Kmesh(
        process_grid=process_grid,
        symmetries=sym_tetra_x,
        lattice=Lattice(system=dict(name="tetragonal", a=5.0, c=6.0)),
        size=(6, 6, 4),
    )
    assert len(k_sub.k) == len(k_ref.k) == 30
    assert torch.allclose(k_sub.k, k_ref.k)
    assert torch.allclose(k_sub.wk, k_ref.wk)
    _check_kmesh_invariants(k_sub, sym_cubic)


@pytest.mark.mpi_skip
def test_kmesh_scalar_size_and_offset_types() -> None:
    """Verify scalar supercell size respects periodicity and integer offset works."""
    lattice = Lattice(system=dict(name="cubic", a=5.0), periodic=(True, True, False))
    sym = Symmetries(lattice=lattice)
    process_grid = ProcessGrid("kb", (-1, 1))
    kmesh = Kmesh(
        process_grid=process_grid,
        symmetries=sym,
        lattice=lattice,
        size=12.0,
        offset=(0, 0, 0),
    )
    assert kmesh.size == (3, 3, 1)
    _check_kmesh_invariants(kmesh, sym)


@pytest.mark.mpi_skip
def test_electrons_spinorial_inversion() -> None:
    """Verify spinorial+spin_polarized forces use_inversion=False, unlike spin-orbit."""
    lattice = dict(system=dict(name="cubic", a=6.0))
    common_elec = dict(
        k_mesh=dict(size=(4, 4, 4), use_inversion=True),
        basis=dict(ke_cutoff=5.0),
    )
    # Non-magnetic spinorial (SpinOrbit) keeps Kramers k-inversion symmetry:
    sys_so = dft.System(
        lattice=lattice,
        symmetries=dict(override="identity"),
        electrons=dict(**common_elec, spinorial=True, spin_polarized=False),
    )
    assert isinstance(sys_so.electrons.kpoints, Kmesh)
    assert sys_so.electrons.kpoints.use_inversion is True
    assert len(sys_so.electrons.kpoints.k) == 36

    # Magnetic non-collinear (SpinVector) disables k-inversion symmetry:
    sys_sv = dft.System(
        lattice=lattice,
        symmetries=dict(override="identity"),
        electrons=dict(**common_elec, spinorial=True, spin_polarized=True),
    )
    assert isinstance(sys_sv.electrons.kpoints, Kmesh)
    assert sys_sv.electrons.kpoints.use_inversion is False
    assert len(sys_sv.electrons.kpoints.k) == 64

    # Direct Kmesh with use_inversion=True must be rejected in SpinVector mode:
    process_grid = ProcessGrid("kb", (-1, 1))
    lat_obj = Lattice(system=dict(name="cubic", a=6.0))
    sym_id = Symmetries(lattice=lat_obj, override="identity")
    k_bad = Kmesh(
        process_grid=process_grid,
        symmetries=sym_id,
        lattice=lat_obj,
        size=(4, 4, 4),
        use_inversion=True,
    )
    with pytest.raises(ValueError):
        dft.electrons.Electrons(
            process_grid=process_grid,
            lattice=lat_obj,
            ions=dft.ions.Ions(lattice=lat_obj),
            symmetries=sym_id,
            k_mesh=k_bad,
            spinorial=True,
            spin_polarized=True,
            basis=dict(ke_cutoff=5.0),
        )


def test_standalone_kmesh_and_kpoints() -> None:
    """Verify standalone Kmesh without process_grid and Electrons k_points init."""
    lattice = dict(system=dict(name="cubic", a=6.0))
    lat_obj = Lattice(**lattice)
    sym = Symmetries(lattice=lat_obj)
    kmesh = Kmesh(symmetries=sym, lattice=lat_obj, size=(4, 4, 4))
    assert kmesh.group.size() == 1
    _check_kmesh_invariants(kmesh, sym)

    k_block = kmesh.k[:4]
    wk_block = kmesh.wk[:4]
    sys_block = dft.System(
        lattice=lattice,
        electrons=dict(
            basis=dict(ke_cutoff=4.0),
            k_points=dict(k=k_block, wk=wk_block / wk_block.sum()),
        ),
    )
    assert torch.allclose(sys_block.electrons.kpoints.k, k_block)
    assert torch.allclose(sys_block.electrons.kpoints.wk, wk_block / wk_block.sum())
