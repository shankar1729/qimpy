from __future__ import annotations
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist

from qimpy import Energy, rc
from qimpy.grid import FieldH, FieldR, Grid
from qimpy.grid.coulomb import Coulomb
from qimpy.io import InvalidInputException, Unit
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from . import Fluid
from .variants import CANDLE, GLSSA13, LA12, SCCS
from .variants._isodensity import SCCS_PARAMS


def _make_test_grid(
    shape: tuple[int, int, int] = (16, 16, 16),
    periodic: tuple[bool, bool, bool] = (True, True, True),
) -> Grid:
    mixed = any(periodic) and not all(periodic)
    lattice = Lattice(
        system=dict(
            name="triclinic",
            a=8.0,
            b=8.2,
            c=8.4,
            alpha=(90 if mixed else 82) * Unit.MAP["deg"],
            beta=(90 if mixed else 85) * Unit.MAP["deg"],
            gamma=88 * Unit.MAP["deg"],
        ),
        periodic=periodic,
    )
    symmetries = Symmetries(lattice=lattice)
    return Grid(
        lattice=lattice,
        symmetries=symmetries,
        shape=shape,
        group=(dist.group.WORLD if rc.n_procs > 1 else None),
    )


def _make_gaussian_field(
    grid: Grid, *, peak: float = 0.05, width: float = 1.4, shift: float = 0.0
) -> FieldR:
    """Smooth Gaussian real-space density centered in the unit cell."""
    shape_t = torch.tensor(grid.shape, dtype=torch.double, device=rc.device)
    r = (grid.get_mesh("R") / shape_t) @ grid.lattice.Rbasis.T
    center = 0.5 * grid.lattice.Rbasis.sum(dim=1)
    r_sq = (r - center).square().sum(dim=-1)
    data = peak * torch.exp(-r_sq / (2.0 * width**2)) + shift
    return FieldR(grid, data=data[None])


def _make_solute_fields(
    grid: Grid,
) -> tuple[FieldR, FieldH, FieldR, FieldH]:
    """Return `(n, rho_tilde, dn, drho_tilde)` for fluid FD gradient tests."""
    n = _make_gaussian_field(grid, peak=0.04, width=1.3)
    rho_nuc = _make_gaussian_field(grid, peak=0.04, width=0.9).data[0]
    rho_tilde = ~(FieldR(grid, data=n.data[0] - rho_nuc))
    dn = _make_gaussian_field(grid, peak=1e-3, width=1.6)
    drho_tilde = ~(FieldR(grid, data=dn.data[0]))
    return n, rho_tilde, dn, drho_tilde


_VARIANT_CASES: list[tuple[type, dict[str, Any]]] = [
    (LA12, {}),
    (GLSSA13, {}),
    (CANDLE, {}),
    *[(SCCS, {"parameterization": p, "epsilon_0": 78.4}) for p in SCCS_PARAMS.keys()],
]
_VARIANT_IDS = [
    "LA12",
    "GLSSA13",
    "CANDLE",
    *[f"SCCS-{p}" for p in SCCS_PARAMS.keys()],
]


@pytest.mark.parametrize(
    ("variant_cls", "variant_kwargs"), _VARIANT_CASES, ids=_VARIANT_IDS
)
def test_variant_shape_and_energy_gradients(
    variant_cls: type, variant_kwargs: dict[str, Any]
) -> None:
    """Verify shape bounds, energy terms, and FD gradients for all fluid variants."""
    grid = _make_test_grid()
    variant = variant_cls(solvent="H2O", **variant_kwargs)
    n = _make_gaussian_field(grid)
    w = _make_gaussian_field(grid, peak=1.0, width=1.8).data[0]
    dn = _make_gaussian_field(grid, peak=1e-3, width=2.0)

    def eval_fn(field_n: FieldR, *, need_grad: bool = False) -> float:
        variant.update_shape(field_n)
        energy = Energy(name="Atest")
        # Include proxy shape functional so shape.grad propagation is exercised:
        variant.shape.requires_grad_(need_grad)
        if need_grad:
            variant.shape.grad = FieldR(grid, data=w.clone())
        energy["proxy"] = (variant.shape * FieldR(grid, data=w)).integral()
        variant.update_energy(energy)
        if need_grad:
            field_n.requires_grad_(True, clear=True)
            variant.propagate_shape_grad(field_n)
        return float(energy)

    # Check shape limits and variant-specific energy terms:
    variant.update_shape(n)
    shape_data = variant.shape.data
    assert torch.all((shape_data >= -1e-2) & (shape_data <= 1.0 + 1e-2))
    if not isinstance(variant, CANDLE):
        assert torch.all((shape_data >= 0.0) & (shape_data <= 1.0))

    energy0 = Energy(name="Atest")
    variant.update_energy(energy0)
    if isinstance(variant, LA12):
        assert len(energy0) == 0
    elif isinstance(variant, GLSSA13):
        assert "Acavity" in energy0
    elif isinstance(variant, CANDLE):
        assert "Acavity" in energy0
        assert "Adisp" in energy0
    elif isinstance(variant, SCCS):
        assert torch.all(shape_data[n.data[0] <= variant.rho_min] == 1.0)
        assert torch.all(shape_data[n.data[0] >= variant.rho_max] == 0.0)
        assert ("Acavity" in energy0) == bool(variant.cavity_tension)
        assert ("Apressure" in energy0) == bool(variant.cavity_pressure)

    # Check analytic gradient against 2nd-order central finite differences:
    E_zero = eval_fn(n, need_grad=True)
    assert np.isfinite(E_zero)
    dE_analytic = (n.grad ^ dn).item()
    delta = 1e-6
    dE_fd = (eval_fn(n + delta * dn) - eval_fn(n - delta * dn)) / (2.0 * delta)
    assert np.isclose(dE_analytic, dE_fd, rtol=1e-5, atol=1e-10)


_LINEAR_CASES: list[tuple[tuple[bool, bool, bool], dict[str, Any], dict[str, Any]]] = [
    ((True, True, True), {}, dict(LA12={})),
    ((True, True, True), {}, dict(GLSSA13={})),
    ((True, True, True), {}, dict(GLSSA13={}, screening_length=5.0)),
    ((True, True, True), {}, dict(SCCS=dict(parameterization="g09"))),
    ((True, True, True), {}, dict(SCCS=dict(parameterization="g09beta"))),
    (
        (True, True, True),
        {},
        dict(SCCS=dict(parameterization="g09beta"), screening_length=5.0),
    ),
    ((True, True, True), {}, dict(SCCS=dict(parameterization="cation"))),
    ((True, True, True), {}, dict(SCCS=dict(parameterization="anion"))),
    ((False, False, False), {}, dict(GLSSA13={})),
    (
        (True, True, False),
        dict(embed=True),
        dict(SCCS=dict(parameterization="g09beta"), screening_length=5.0),
    ),
    (
        (False, False, False),
        dict(embed_scale=3),
        dict(SCCS=dict(parameterization="g09beta"), screening_length=5.0),
    ),
    ((True, True, True), {}, dict(CANDLE={})),
    ((True, True, True), {}, dict(CANDLE={}, screening_length=5.0)),
    ((False, False, False), {}, dict(CANDLE={}, screening_length=5.0)),
    (
        (True, True, False),
        dict(embed=True),
        dict(CANDLE={}, screening_length=5.0),
    ),
]
_LINEAR_IDS = [
    "LA12",
    "GLSSA13",
    "GLSSA13-screened",
    "SCCS-g09",
    "SCCS-g09beta",
    "SCCS-g09beta-screened",
    "SCCS-cation",
    "SCCS-anion",
    "GLSSA13-isolated-autoembed",
    "SCCS-slab-screened",
    "SCCS-isolated-scale3",
    "CANDLE",
    "CANDLE-screened",
    "CANDLE-isolated-autoembed",
    "CANDLE-slab-screened",
]


@pytest.mark.parametrize(
    ("periodic", "coulomb_kwargs", "linear_kwargs"),
    _LINEAR_CASES,
    ids=_LINEAR_IDS,
)
def test_linear_fluid_gradients(
    periodic: tuple[bool, bool, bool],
    coulomb_kwargs: dict[str, Any],
    linear_kwargs: dict[str, Any],
) -> None:
    """Verify full `Linear` fluid solvation energy and gradients (incl. embed)."""
    shape = (12, 12, 12) if (coulomb_kwargs.get("embed_scale", 2) > 2) else (16, 16, 16)
    grid = _make_test_grid(shape=shape, periodic=periodic)
    coulomb = Coulomb(grid=grid, **coulomb_kwargs)
    fluid = Fluid(
        grid=grid,
        coulomb=coulomb,
        solvent="H2O",
        linear=dict(threshold=1e-12, **linear_kwargs),
    )
    assert fluid.enabled
    assert coulomb.embed == (not all(periodic))
    n, rho_tilde, dn, drho_tilde = _make_solute_fields(grid)
    # Give solute net negative charge (anion-like) so CANDLE asymmetry x > 0 is active:
    rho_tilde = rho_tilde + ~(_make_gaussian_field(grid, peak=0.06, width=0.9)[0])

    def eval_fluid(
        cur_n: FieldR, cur_rho_tilde: FieldH, *, need_grad: bool = False
    ) -> float:
        cur_n.requires_grad_(need_grad, clear=True)
        cur_rho_tilde.requires_grad_(need_grad, clear=True)
        fluid.update(cur_n, cur_rho_tilde, phi_o_offset=0.15)
        return float(fluid.model.energy)

    eval_fluid(n, rho_tilde, need_grad=True)
    dE_analytic = ((n.grad ^ dn) + (rho_tilde.grad ^ drho_tilde)).item()
    delta = 1e-6
    dE_fd = (
        eval_fluid(n + delta * dn, rho_tilde + delta * drho_tilde)
        - eval_fluid(n - delta * dn, rho_tilde - delta * drho_tilde)
    ) / (2.0 * delta)
    assert np.isclose(dE_analytic, dE_fd, rtol=1e-4, atol=1e-9)


def test_fluid_null_and_validation() -> None:
    """Verify `Null` default, explicit parameters without solvent, and validation."""
    grid = _make_test_grid((8, 8, 8))
    coulomb = Coulomb(grid=grid)
    fluid_null = Fluid(grid=grid, coulomb=coulomb)
    assert not fluid_null.enabled

    # Explicit SCCS parameters without solvent, including epsilon_0 == 1 limit:
    sccs = SCCS(
        rho_min=1e-4,
        rho_max=2e-3,
        cavity_tension=1e-5,
        cavity_pressure=-1e-6,
        epsilon_0=1.0,
    )
    n_mid = FieldR(grid, data=torch.full((1, *grid.shapeR_mine), np.sqrt(1e-4 * 2e-3)))
    sccs.update_shape(n_mid)
    assert torch.allclose(sccs.shape.data, torch.full_like(sccs.shape.data, 0.5))

    # Validation checks across fluid models and variants:
    with pytest.raises(InvalidInputException):
        SCCS(parameterization="invalid", solvent="H2O")  # type: ignore[arg-type]

    for cls in (LA12, GLSSA13, SCCS):
        with pytest.raises(InvalidInputException):
            cls()  # missing explicit parameters when solvent=""
        with pytest.raises(InvalidInputException):
            cls(solvent="CH3CN")  # unsupported solvent

    with pytest.raises(InvalidInputException):
        CANDLE()  # missing explicit parameters when solvent=""
    candle_ch3cn = CANDLE(solvent="CH3CN")
    assert candle_ch3cn.p_cavity == -31.0

    # Non-periodic fluid must fail if embed=False is explicitly forced:
    grid_iso = _make_test_grid((8, 8, 8), periodic=(False, False, False))
    coulomb_no_embed = Coulomb(grid=grid_iso, embed=False)
    with pytest.raises(InvalidInputException):
        Fluid(grid=grid_iso, coulomb=coulomb_no_embed, solvent="H2O", linear={})
    with pytest.raises(InvalidInputException):
        Coulomb(grid=grid_iso, embed=True, embed_scale=1)

    # Check Embedder(scale=3) adjointness and EwaldEmbed FD forces across boundary:
    coulomb_s3 = Coulomb(
        grid=grid_iso, n_ions=2, embed=True, embed_scale=3, initialize=False
    )
    coulomb_s3.initialize_kernels(fluid_mode=True)
    embedder = coulomb_s3.embedder
    assert embedder is not None
    f_small = _make_gaussian_field(grid_iso, peak=0.3, width=1.2)[0]
    g_large = _make_gaussian_field(embedder.grid_large, peak=0.7, width=1.5)[0]
    assert np.isclose(
        (embedder.shrink(g_large) ^ f_small).item(),
        (g_large ^ embedder.expand(f_small)).item(),
        rtol=1e-12,
    )
    assert np.isclose(
        embedder.expand(f_small).integral().item(),
        f_small.integral().item(),
        rtol=1e-12,
    )

    pos = torch.tensor(
        [[0.02, 0.01, -0.03], [0.97, 0.99, 0.04]],
        dtype=torch.double,
        device=rc.device,
    )
    Z = torch.tensor([1.0, -2.0], dtype=torch.double, device=rc.device)
    dpos = torch.tensor(
        [[0.3, -0.2, 0.4], [-0.1, 0.5, -0.2]],
        dtype=torch.double,
        device=rc.device,
    )
    pos.requires_grad_(True)
    pos.grad = torch.zeros_like(pos)
    coulomb_s3.ewald(pos, Z)
    dE_ewald_a = (pos.grad * dpos).sum().item()
    delta = 1e-6
    pos.requires_grad_(False)
    dE_ewald_fd = (
        coulomb_s3.ewald(pos + delta * dpos, Z)
        - coulomb_s3.ewald(pos - delta * dpos, Z)
    ).item() / (2.0 * delta)
    assert np.isclose(dE_ewald_a, dE_ewald_fd, rtol=1e-7, atol=1e-12)
