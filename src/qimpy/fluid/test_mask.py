"""Tests for spatial cavity masking (`CavityMask` and `SlabMask`)."""

from __future__ import annotations
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist

from qimpy import rc
from qimpy.grid import FieldR, Grid
from qimpy.grid.coulomb import Coulomb
from qimpy.io import Checkpoint, CheckpointContext, CheckpointPath
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from . import CavityMask, Fluid, SlabMask
from .conftest import (
    IONS_1M_NACL,
    check_fluid_gradients,
    make_gaussian_field,
    make_solute_fields,
    make_test_grid,
)


def test_slab_mask_geometry(tmp_path: Path) -> None:
    """Verify `SlabMask` coordinate mapping, wraparound, ion inheritance, and embedder."""
    grid = make_test_grid(shape=(8, 8, 16), periodic=(True, True, True))
    z = grid.get_mesh("R")[..., 2] / grid.shape[2]

    # Standard interior exclusion [0.25, 0.75] and inherited ions:
    slab = SlabMask(axis=2, start=0.25, stop=0.75, sigma=0.2)
    m_diel, m_ion = slab.get_masks(grid)
    assert (m_diel is not None) and (m_ion is m_diel)
    assert torch.all(m_diel.data[z == 0.5] < 1e-4)
    assert torch.all(m_diel.data[z == 0.0] > 1.0 - 1e-4)

    # Periodic wraparound interval [0.85, 0.15]:
    slab_wrap = SlabMask(axis=2, start=0.85, stop=0.15, sigma=0.2)
    m_wrap, _ = slab_wrap.get_masks(grid)
    assert m_wrap is not None
    assert torch.all(m_wrap.data[z == 0.0] < 1e-4)
    assert torch.all(m_wrap.data[z == 0.5] > 1.0 - 1e-4)

    # Separate ion bounds and explicit ion-mask disable (start_ion == stop_ion):
    slab_sep = SlabMask(
        axis=1, start=0.25, stop=0.75, start_ion=0.125, stop_ion=0.875, sigma=0.2
    )
    m_d, m_i = slab_sep.get_masks(grid)
    y = grid.get_mesh("R")[..., 1] / grid.shape[1]
    assert (m_d is not None) and (m_i is not None) and (m_i is not m_d)
    if (vals := m_i.data[y == 0.125]).numel():
        assert float(vals.mean()) == pytest.approx(0.5, abs=1e-6)
    slab_no_ion = SlabMask(axis=2, start=0.25, stop=0.75, start_ion=0.0, stop_ion=0.0)
    m_d2, m_i2 = slab_no_ion.get_masks(grid)
    assert (m_d2 is not None) and (m_i2 is not None)
    assert torch.allclose(m_i2.data, torch.ones_like(m_i2.data))

    # Validation checks:
    with pytest.raises(ValueError):
        SlabMask(axis=3, start=0.2, stop=0.6)
    with pytest.raises(ValueError):
        SlabMask(axis=2, start=0.2)
    with pytest.raises(ValueError):
        SlabMask(axis=2, start=0.2, stop=0.6, sigma=0.0)

    # Embedded non-periodic slab mapping along axis 2 (both scale=2 and scale=3):
    for scale in (2, 3):
        lattice = Lattice(
            system=dict(name="orthorhombic", a=8.0, b=8.0, c=12.0),
            periodic=(True, True, False),
            center=(0.5, 0.5, 0.5),
        )
        g_small = Grid(
            lattice=lattice,
            symmetries=Symmetries(lattice=lattice),
            shape=(8, 8, 12),
            group=(dist.group.WORLD if rc.n_procs > 1 else None),
        )
        coul = Coulomb(grid=g_small, embed=True, embed_scale=scale)
        coul.initialize_kernels(fluid_mode=True)
        assert coul.embedder is not None
        g_large = coul.embedder.grid_large
        slab_emb = SlabMask(axis=2, start=0.25, stop=0.75, sigma=0.3)
        m_emb, _ = slab_emb.get_masks(g_large, coul.embedder)
        assert m_emb is not None
        z_large = g_large.get_mesh("R")[..., 2] / g_large.shape[2]
        assert torch.all(m_emb.data[z_large == 0.0] < 1e-4)
        assert torch.all(
            m_emb.data[torch.isclose(z_large, torch.tensor(0.5))] > (1.0 - 1e-4)
        )

    # Checkpoint write of Fluid with SlabMask:
    cp_file = str(tmp_path / "mask.h5")
    if rc.n_procs > 1:
        cp_file = rc.comm.bcast(cp_file, root=0)
    coul_p = Coulomb(grid=grid)
    f0 = Fluid(
        grid=grid,
        coulomb=coul_p,
        solvent="H2O",
        linear=dict(GLSSA13={}),
        cavity_mask=dict(slab=dict(axis=2, start=0.2, stop=0.7, sigma=0.4)),
    )
    assert f0.cavity_mask.enabled and isinstance(f0.cavity_mask.mask, SlabMask)
    with Checkpoint(cp_file, writable=True) as cp:
        f0.save_checkpoint(CheckpointPath(cp), CheckpointContext("end"))
    if rc.is_head:
        assert Path(cp_file).exists()


class _GaussianCustomMask:
    """Example Python custom Mask leaving a cavity-free core near cell center."""

    def get_masks(
        self, grid: Grid, embedder: Any = None
    ) -> tuple[FieldR | None, FieldR | None]:
        bump = make_gaussian_field(grid, peak=0.8, width=1.2).data[0]
        return FieldR(grid, data=1.0 - bump), None


_MASK_GRADIENT_CASES: list[
    tuple[
        str,
        tuple[int, int, int],
        tuple[bool, bool, bool],
        dict[str, Any],
        Any,
        dict[str, Any],
        bool,
    ]
] = [
    (
        "linear",
        (12, 12, 12),
        (True, True, True),
        {},
        dict(slab=dict(axis=2, start=0.35, stop=0.65, sigma=0.6)),
        dict(threshold=1e-12, n_iterations=300, GLSSA13={}, ions=IONS_1M_NACL),
        False,
    ),
    (
        "linear",
        (12, 12, 12),
        (True, True, True),
        {},
        dict(
            slab=dict(
                axis=2,
                start=0.35,
                stop=0.65,
                start_ion=0.25,
                stop_ion=0.75,
                sigma=0.6,
            )
        ),
        dict(threshold=1e-12, n_iterations=300, GLSSA13={}, ions=IONS_1M_NACL),
        False,
    ),
    (
        "linear",
        (12, 12, 12),
        (True, True, True),
        {},
        dict(
            slab=dict(
                axis=2,
                start=0.35,
                stop=0.65,
                start_ion=0.0,
                stop_ion=0.0,
                sigma=0.6,
            )
        ),
        dict(threshold=1e-12, n_iterations=300, GLSSA13={}, ions=IONS_1M_NACL),
        False,
    ),
    (
        "linear",
        (12, 12, 12),
        (True, True, False),
        dict(embed=True),
        dict(slab=dict(axis=2, start=0.35, stop=0.65, sigma=0.6)),
        dict(threshold=1e-12, n_iterations=300, GLSSA13={}, ions=IONS_1M_NACL),
        False,
    ),
    (
        "linear",
        (12, 12, 12),
        (True, True, True),
        {},
        CavityMask(slab=SlabMask(axis=2, start=0.4, stop=0.6, sigma=0.6)),
        dict(threshold=1e-12, n_iterations=500, SoftSphere={}, ions=IONS_1M_NACL),
        True,
    ),
    (
        "nonlinear",
        (12, 12, 12),
        (True, True, True),
        {},
        dict(
            slab=dict(
                axis=2,
                start=0.35,
                stop=0.65,
                start_ion=0.25,
                stop_ion=0.75,
                sigma=0.5,
            )
        ),
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            SoftSphere={},
            ions=IONS_1M_NACL,
        ),
        True,
    ),
    (
        "nonlinear",
        (12, 12, 12),
        (True, True, True),
        {},
        dict(slab=dict(axis=2, start=0.35, stop=0.65, sigma=0.5)),
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            CANON=dict(ion_spacing=0.5, cavity_pressure=-1e-5),
            ions=IONS_1M_NACL,
        ),
        False,
    ),
    (
        "salsa",
        (12, 12, 12),
        (True, True, True),
        {},
        dict(slab=dict(axis=2, start=0.35, stop=0.65, sigma=0.5)),
        dict(threshold=1e-12, l_max=2, ions=IONS_1M_NACL),
        False,
    ),
    (
        "linear",
        (12, 12, 12),
        (True, True, True),
        {},
        dict(custom=_GaussianCustomMask()),
        dict(threshold=1e-12, GLSSA13={}, ions=IONS_1M_NACL),
        False,
    ),
]
_MASK_GRADIENT_IDS = [
    "linear-GLSSA13-inherited",
    "linear-GLSSA13-sep-ions",
    "linear-GLSSA13-no-ion-mask",
    "linear-GLSSA13-slab-embed",
    "linear-SoftSphere-forces",
    "nonlinear-SoftSphere-sep-ions-forces",
    "nonlinear-CANON-ionspacing",
    "salsa-slab",
    "linear-custom-mask",
]


@pytest.mark.parametrize(
    (
        "model_key",
        "shape",
        "periodic",
        "coulomb_kwargs",
        "mask_arg",
        "model_kwargs",
        "check_forces",
    ),
    _MASK_GRADIENT_CASES,
    ids=_MASK_GRADIENT_IDS,
)
def test_fluid_mask_gradients(
    model_key: str,
    shape: tuple[int, int, int],
    periodic: tuple[bool, bool, bool],
    coulomb_kwargs: dict[str, Any],
    mask_arg: Any,
    model_kwargs: dict[str, Any],
    check_forces: bool,
) -> None:
    """Verify FD density/charge/ionic gradients with `CavityMask` across fluid models."""
    grid = make_test_grid(shape=shape, periodic=periodic)
    coulomb = Coulomb(grid=grid, **coulomb_kwargs)
    fluid = Fluid(
        grid=grid,
        coulomb=coulomb,
        solvent="H2O",
        cavity_mask=mask_arg,
        **{model_key: model_kwargs},
    )
    assert fluid.cavity_mask.enabled
    extra_peak = -0.05 if ("CANON" in model_kwargs) else 0.1
    check_fluid_gradients(fluid, grid, extra_peak=extra_peak, check_forces=check_forces)


def test_salsa_rejects_separate_ion_mask() -> None:
    """Verify SaLSA raises an informative error if ion mask differs from diel mask."""
    grid = make_test_grid(shape=(12, 12, 12))
    coulomb = Coulomb(grid=grid)
    fluid = Fluid(
        grid=grid,
        coulomb=coulomb,
        solvent="H2O",
        cavity_mask=dict(
            slab=dict(axis=2, start=0.3, stop=0.7, start_ion=0.2, stop_ion=0.8)
        ),
        salsa=dict(l_max=1, ions=IONS_1M_NACL),
    )
    n, rho_tilde, _, _ = make_solute_fields(grid)
    with pytest.raises(ValueError, match="ionic mask"):
        fluid.update(n, rho_tilde, phi_o_offset=0.0)
