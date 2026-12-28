from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist

from qimpy import Energy, TreeNode, rc
from qimpy.grid import FieldH, FieldR, Grid
from qimpy.grid.coulomb import Coulomb
from qimpy.io import (
    Checkpoint,
    CheckpointContext,
    CheckpointPath,
    InvalidInputException,
    Unit,
)
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from . import CavityFields, CavityMask, Fluid, Linear, Nonlinear, SaLSA, SlabMask
from .variants import CANDLE, CANON, GLSSA13, LA12, SCCS, SGA13, SS17, SoftSphere
from .variants._isodensity import (
    GLSSA13_LINEAR_PARAMS,
    GLSSA13_NONLINEAR_PARAMS,
    SCCS_PARAMS,
    SS17_LINEAR_PARAMS,
    SS17_NONLINEAR_PARAMS,
)
from .variants._soft_sphere import (
    SOFT_SPHERE_LINEAR_PARAMS,
    SOFT_SPHERE_NONLINEAR_PARAMS,
)
from ._solvent_properties import (
    DEFAULT_TEMPERATURE,
    ION_PROPERTIES,
    FluidIon,
    resolve_ions,
)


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
    (SS17, {}),
    (CANDLE, {}),
    (SoftSphere, {}),
    (CANON, {}),
    (SGA13, {}),
    *[(SCCS, {"parameterization": p, "epsilon_0": 78.4}) for p in SCCS_PARAMS.keys()],
]
_VARIANT_IDS = [
    "LA12",
    "GLSSA13",
    "SS17",
    "CANDLE",
    "SoftSphere",
    "CANON",
    "SGA13",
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
    need_sigma = bool(getattr(variant, "need_sigma", False))
    sigma = (
        FieldR(
            grid,
            data=FieldR(grid, data=n.data[0])
            .gradient(zero_nyquist=True)
            .data.square()
            .sum(dim=0),
        )
        if need_sigma
        else None
    )
    dn = (
        FieldR(grid, data=_make_gaussian_field(grid, peak=1e-5, width=2.0).data[0])
        if need_sigma
        else _make_gaussian_field(grid, peak=1e-3, width=2.0)
    )

    def eval_fn(field_in: FieldR, *, need_grad: bool = False) -> float:
        fields = CavityFields(
            n=(n if need_sigma else field_in),
            sigma=(field_in if need_sigma else None),
        )
        variant.update_shape(fields)
        energy = Energy(name="Atest")
        # Include proxy shape functional so shape.grad propagation is exercised:
        variant.shape.requires_grad_(need_grad)
        if need_grad:
            variant.shape.grad = FieldR(grid, data=w.clone())
        energy["proxy"] = (variant.shape * FieldR(grid, data=w)).integral()
        variant.update_energy(energy, fields)
        if need_grad:
            field_in.requires_grad_(True, clear=True)
            variant.propagate_shape_grad(fields)
        return float(energy)

    # Check shape limits and variant-specific energy terms:
    fields0 = CavityFields(n=n, sigma=sigma)
    variant.update_shape(fields0)
    shape_data = variant.shape.data
    assert torch.all((shape_data >= -1e-2) & (shape_data <= 1.0 + 1e-2))
    if not isinstance(variant, (CANDLE, CANON)):
        assert torch.all((shape_data >= 0.0) & (shape_data <= 1.0))

    energy0 = Energy(name="Atest")
    variant.update_energy(energy0, fields0)
    if isinstance(variant, LA12):
        assert len(energy0) == 0
    elif isinstance(variant, GLSSA13):
        assert "Acavity" in energy0
    elif isinstance(variant, CANON):
        assert "Acavity" in energy0
    elif isinstance(variant, (CANDLE, SGA13)):
        assert "Acavity" in energy0
        assert "Adisp" in energy0
    elif isinstance(variant, SCCS):
        assert torch.all(shape_data[n.data[0] <= variant.rho_min] == 1.0)
        assert torch.all(shape_data[n.data[0] >= variant.rho_max] == 0.0)
        assert ("Acavity" in energy0) == bool(variant.cavity_tension)
        assert ("Apressure" in energy0) == bool(variant.cavity_pressure)

    # Check analytic gradient against 2nd-order central finite differences:
    x0 = sigma if need_sigma else n
    assert x0 is not None
    E_zero = eval_fn(x0, need_grad=True)
    assert np.isfinite(E_zero)
    dE_analytic = (x0.grad ^ dn).item()
    delta = 1e-6
    dE_fd = (eval_fn(x0 + delta * dn) - eval_fn(x0 - delta * dn)) / (2.0 * delta)
    assert np.isclose(dE_analytic, dE_fd, rtol=1e-5, atol=1e-10)


_N_ION_1M = 1.0 * Unit.MAP["M"]
_IONS_1M_NACL: dict[str, Any] = {"Na+": _N_ION_1M, "Cl-": _N_ION_1M}
_IONS_MIX: dict[str, Any] = {
    "Na+": 0.6 * _N_ION_1M,
    "K+": 0.4 * _N_ION_1M,
    "Cl-": 0.5 * _N_ION_1M,
    "ClO4-": 0.5 * _N_ION_1M,
}

_FLUID_GRADIENT_CASES: list[
    tuple[str, tuple[bool, bool, bool], dict[str, Any], dict[str, Any], float]
] = [
    ("linear", (True, True, True), {}, dict(threshold=1e-12, LA12={}), 0.06),
    ("linear", (True, True, True), {}, dict(threshold=1e-12, GLSSA13={}), 0.06),
    ("linear", (True, True, True), {}, dict(threshold=1e-12, SS17={}), 0.06),
    ("linear", (True, True, True), {}, dict(threshold=1e-12, SoftSphere={}), 0.06),
    (
        "linear",
        (True, True, True),
        {},
        dict(threshold=1e-12, GLSSA13={}, ions=_IONS_1M_NACL),
        0.06,
    ),
    (
        "linear",
        (True, True, True),
        {},
        dict(threshold=1e-12, SCCS=dict(parameterization="g09")),
        0.06,
    ),
    (
        "linear",
        (True, True, True),
        {},
        dict(threshold=1e-12, SCCS=dict(parameterization="g09beta")),
        0.06,
    ),
    (
        "linear",
        (True, True, True),
        {},
        dict(
            threshold=1e-12,
            SCCS=dict(parameterization="g09beta"),
            ions=_IONS_1M_NACL,
        ),
        0.06,
    ),
    (
        "linear",
        (True, True, True),
        {},
        dict(threshold=1e-12, SCCS=dict(parameterization="cation")),
        0.06,
    ),
    (
        "linear",
        (True, True, True),
        {},
        dict(threshold=1e-12, SCCS=dict(parameterization="anion")),
        0.06,
    ),
    ("linear", (False, False, False), {}, dict(threshold=1e-12, GLSSA13={}), 0.06),
    (
        "linear",
        (True, True, False),
        dict(embed=True),
        dict(
            threshold=1e-12,
            SCCS=dict(parameterization="g09beta"),
            ions=_IONS_MIX,
        ),
        0.06,
    ),
    (
        "linear",
        (False, False, False),
        dict(embed_scale=3),
        dict(
            threshold=1e-12,
            SCCS=dict(parameterization="g09beta"),
            ions=_IONS_1M_NACL,
        ),
        0.06,
    ),
    ("linear", (True, True, True), {}, dict(threshold=1e-12, CANDLE={}), 0.06),
    (
        "linear",
        (True, True, True),
        {},
        dict(threshold=1e-12, CANDLE={}, ions=_IONS_MIX),
        0.06,
    ),
    (
        "linear",
        (False, False, False),
        {},
        dict(threshold=1e-12, CANDLE={}, ions=_IONS_1M_NACL),
        0.06,
    ),
    (
        "linear",
        (True, True, False),
        dict(embed=True),
        dict(threshold=1e-12, CANDLE={}, ions=_IONS_1M_NACL),
        0.06,
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            LA12={},
        ),
        0.06,
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            GLSSA13={},
        ),
        0.15,
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            GLSSA13={},
            ions=_IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "nonlinear",
        (False, False, False),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            GLSSA13={},
            ions=_IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "nonlinear",
        (True, True, False),
        dict(embed=True),
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            GLSSA13={},
            ions=_IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            SS17={},
            ions=_IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            SoftSphere={},
            ions=_IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            CANON={},
            ions=_IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "nonlinear",
        (False, False, False),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            CANON=dict(ion_spacing=0.6, cavity_pressure=-1e-5),
            ions=_IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "linear",
        (True, True, True),
        {},
        dict(threshold=1e-12, SGA13={}, ions=_IONS_1M_NACL),
        0.06,
    ),
    (
        "nonlinear",
        (False, False, False),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            SGA13={},
            ions=_IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "salsa",
        (True, True, True),
        {},
        dict(threshold=1e-12, l_max=2),
        0.06,
    ),
    (
        "salsa",
        (False, False, False),
        {},
        dict(threshold=1e-12, ions=_IONS_1M_NACL),
        0.12,
    ),
]
_FLUID_GRADIENT_IDS = [
    "LA12",
    "GLSSA13",
    "SS17",
    "SoftSphere",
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
    "NL-LA12",
    "NL-GLSSA13",
    "NL-GLSSA13-screened",
    "NL-GLSSA13-isolated-autoembed",
    "NL-GLSSA13-slab-screened",
    "NL-SS17",
    "NL-SoftSphere",
    "NL-CANON",
    "NL-CANON-ionspacing-embed",
    "SGA13",
    "NL-SGA13-isolated-embed",
    "SaLSA",
    "SaLSA-isolated-screened",
]


@pytest.mark.parametrize(
    ("model_key", "periodic", "coulomb_kwargs", "model_kwargs", "extra_peak"),
    _FLUID_GRADIENT_CASES,
    ids=_FLUID_GRADIENT_IDS,
)
def test_fluid_gradients(
    model_key: str,
    periodic: tuple[bool, bool, bool],
    coulomb_kwargs: dict[str, Any],
    model_kwargs: dict[str, Any],
    extra_peak: float,
) -> None:
    """Verify full `Linear` and `Nonlinear` solvation energy and FD gradients."""
    shape = (12, 12, 12) if (coulomb_kwargs.get("embed_scale", 2) > 2) else (16, 16, 16)
    grid = _make_test_grid(shape=shape, periodic=periodic)
    coulomb = Coulomb(grid=grid, **coulomb_kwargs)
    fluid = Fluid(
        grid=grid,
        coulomb=coulomb,
        solvent="H2O",
        **{model_key: model_kwargs},
    )
    assert fluid.enabled
    assert coulomb.embed == (not all(periodic))
    n, rho_tilde, dn, drho_tilde = _make_solute_fields(grid)
    # Add net charge so ionic/CANDLE asymmetry and dielectric saturation are active:
    rho_tilde = rho_tilde + ~(_make_gaussian_field(grid, peak=extra_peak, width=0.9)[0])
    need_sigma = fluid.model.need_sigma
    sigma = (
        FieldR(
            grid,
            data=FieldR(grid, data=n.data[0])
            .gradient(zero_nyquist=True)
            .data.square()
            .sum(dim=0),
        )
        if need_sigma
        else None
    )
    dsigma = FieldR(grid, data=_make_gaussian_field(grid, peak=1e-5, width=1.6).data[0])

    def eval_fluid(
        cur_x: FieldR, cur_rho_tilde: FieldH, *, need_grad: bool = False
    ) -> float:
        cur_n = n if need_sigma else cur_x
        cur_sigma = cur_x if need_sigma else None
        cur_n.requires_grad_(need_grad and (not need_sigma), clear=True)
        if cur_sigma is not None:
            cur_sigma.requires_grad_(need_grad, clear=True)
        cur_rho_tilde.requires_grad_(need_grad, clear=True)
        fluid.update(cur_n, cur_rho_tilde, phi_o_offset=0.15, sigma=cur_sigma)
        return float(fluid.model.energy)

    x0 = sigma if need_sigma else n
    dx = dsigma if need_sigma else dn
    assert x0 is not None
    eval_fluid(x0, rho_tilde, need_grad=True)
    dE_analytic = ((x0.grad ^ dx) + (rho_tilde.grad ^ drho_tilde)).item()
    delta = 1e-6
    dE_fd = (
        eval_fluid(x0 + delta * dx, rho_tilde + delta * drho_tilde)
        - eval_fluid(x0 - delta * dx, rho_tilde - delta * drho_tilde)
    ) / (2.0 * delta)
    assert np.isclose(dE_analytic, dE_fd, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize(
    "ions",
    [None, _IONS_1M_NACL, _IONS_MIX],
    ids=["unscreened", "screened", "multicomponent"],
)
def test_nonlinear_linear_limit(ions: dict[str, Any] | None) -> None:
    """Verify `Nonlinear` reproduces `Linear` exactly when both switches are linear."""
    grid = _make_test_grid(shape=(32, 32, 32), periodic=(True, True, True))
    n = _make_gaussian_field(grid, peak=0.04, width=0.85)
    rho_nuc = _make_gaussian_field(grid, peak=0.04, width=0.65).data[0]
    rho_tilde = ~(FieldR(grid, data=n.data[0] - rho_nuc))
    rho_tilde = rho_tilde + ~(_make_gaussian_field(grid, peak=0.02, width=0.75)[0])
    n.requires_grad_(True, clear=True)
    rho_tilde.requires_grad_(True, clear=True)

    f_lin = Fluid(
        grid=grid,
        coulomb=Coulomb(grid=grid),
        solvent="H2O",
        ions=ions,
        linear=dict(
            threshold=1e-14,
            n_iterations=300,
            GLSSA13=dict(nc=3.7e-4, sigma=1.0, cavity_tension=5.4e-6),
        ),
    )
    f_nl = Fluid(
        grid=grid,
        coulomb=Coulomb(grid=grid),
        solvent="H2O",
        ions=ions,
        nonlinear=dict(
            linear_dielectric=True,
            linear_screening=True,
            energy_threshold=1e-14,
            grad_threshold=1e-8,
            n_iterations=300,
            GLSSA13=dict(nc=3.7e-4, sigma=1.0, cavity_tension=5.4e-6),
        ),
    )
    assert isinstance(f_nl.model, Nonlinear)
    assert f_lin.model.screening_length == f_nl.model.screening_length
    f_lin.update(n, rho_tilde, phi_o_offset=0.12)
    e_lin = float(f_lin.model.energy)
    n_grad_lin = n.grad.clone()
    rho_grad_lin = rho_tilde.grad.clone()

    n.requires_grad_(True, clear=True)
    rho_tilde.requires_grad_(True, clear=True)
    f_nl.update(n, rho_tilde, phi_o_offset=0.12)
    e_nl = float(f_nl.model.energy)

    assert np.isclose(e_nl, e_lin, rtol=1e-5, atol=1e-7)
    assert (n.grad - n_grad_lin).norm().item() < 1e-4 * n_grad_lin.norm().item()
    assert (
        rho_tilde.grad - rho_grad_lin
    ).norm().item() < 1e-5 * rho_grad_lin.norm().item()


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
    sccs.update_shape(CavityFields(n=n_mid))
    assert torch.allclose(sccs.shape.data, torch.full_like(sccs.shape.data, 0.5))

    # Validation checks across fluid models and variants:
    with pytest.raises(InvalidInputException):
        SCCS(parameterization="invalid", solvent="H2O")  # type: ignore[arg-type]

    for cls in (LA12, GLSSA13, SS17, SCCS, SoftSphere, CANON, SGA13):
        with pytest.raises(InvalidInputException):
            cls()  # missing explicit parameters when solvent=""
        with pytest.raises(InvalidInputException):
            cls(solvent="DMF")  # unparameterized solvent for these variants

    for sol in ("H2O", "CHCl3", "CCl4", "CH3CN"):
        assert SGA13(solvent=sol).vdw_scale > 0.0
        salsa_sol = SaLSA(grid=grid, coulomb=coulomb, solvent=sol)
        assert salsa_sol.vdw_scale > 0.0
        assert salsa_sol.screening_length is None
    conc = 0.5 * Unit.MAP["M"]
    salsa_electrolyte = SaLSA(
        grid=grid,
        coulomb=coulomb,
        solvent="H2O",
        ions={
            "Na+": conc,
            "ClO4-": 2.0 * conc,
            "Custom+": dict(concentration=conc, Z=1.0, Rhs=2.5),
        },
    )
    assert salsa_electrolyte.screening_length is not None
    with pytest.raises(InvalidInputException):
        SaLSA(grid=grid, coulomb=coulomb, solvent="Ethanol")
    for bad_kwargs in (
        dict(l_max=-1),
        dict(l_max=7),
        dict(nc=0.0),
        dict(sigma=0.0),
        dict(vdw_scale=-0.1),
        dict(epsilon_0=0.5),
        dict(T=0.0),
    ):
        with pytest.raises(InvalidInputException):
            SaLSA(grid=grid, coulomb=coulomb, solvent="H2O", **bad_kwargs)
    with pytest.raises(InvalidInputException):
        SGA13(solvent="H2O", nc=0.0)
    with pytest.raises(InvalidInputException):
        SGA13(solvent="H2O", sigma=0.0)
    with pytest.raises(InvalidInputException):
        SGA13(solvent="H2O", R_es=0.0)
    with pytest.raises(InvalidInputException):
        SGA13(solvent="H2O", R_vdw=1.0)
    with pytest.raises(InvalidInputException):
        SGA13(solvent="H2O", vdw_scale=-0.1)

    with pytest.raises(InvalidInputException):
        CANON(solvent="CH3CN")  # only H2O is parameterized for CANON
    with pytest.raises(InvalidInputException):
        CANON(solvent="H2O", eta_w_diel=0.0)
    with pytest.raises(InvalidInputException):
        CANON(solvent="H2O", R_vdw=0.4)
    with pytest.raises(InvalidInputException):
        CANON(solvent="H2O", ion_spacing=-0.1)
    with pytest.raises(TypeError):
        Fluid(grid=grid, coulomb=coulomb, solvent="H2O", linear=dict(CANON={}))

    assert (
        SoftSphere(solvent="Ethanol").cavity_scale
        == SOFT_SPHERE_LINEAR_PARAMS["Ethanol"].cavity_scale
    )
    assert (
        Fluid(
            grid=grid, coulomb=coulomb, solvent="H2O", nonlinear=dict(SoftSphere={})
        ).model.variant.cavity_scale
        == SOFT_SPHERE_NONLINEAR_PARAMS["H2O"].cavity_scale
    )
    with pytest.raises(InvalidInputException):
        SoftSphere(solvent="H2O", sigma=0.0)
    with pytest.raises(InvalidInputException):
        SoftSphere(solvent="H2O", cavity_scale=0.0)
    with pytest.raises(InvalidInputException):
        SoftSphere(solvent="H2O", ion_spacing=-0.1)
    with pytest.raises(InvalidInputException):
        SoftSphere(solvent="H2O", radii={"H": -1.0})

    assert GLSSA13(solvent="CH3CN").nc == GLSSA13_LINEAR_PARAMS["CH3CN"].nc
    assert SS17(solvent="H2O").nc == SS17_LINEAR_PARAMS["H2O"].nc
    assert (
        Fluid(
            grid=grid, coulomb=coulomb, solvent="H2O", linear=dict(SS17={})
        ).model.variant.cavity_tension
        == SS17_LINEAR_PARAMS["H2O"].cavity_tension
    )
    ss_nl = Fluid(grid=grid, coulomb=coulomb, solvent="H2O", nonlinear=dict(SS17={}))
    assert ss_nl.model.variant.nc == SS17_NONLINEAR_PARAMS["H2O"].nc
    assert (
        ss_nl.model.variant.cavity_tension
        == SS17_NONLINEAR_PARAMS["H2O"].cavity_tension
    )
    with pytest.raises(InvalidInputException):
        SS17(solvent="CH3CN")  # SS17 is H2O-only
    with pytest.raises(InvalidInputException):
        GLSSA13(
            solvent="CCl4", linear=False
        )  # nonpolar solvent has no Nonlinear params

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
        Fluid(grid=grid_iso, coulomb=coulomb_no_embed, solvent="H2O", nonlinear={})
    with pytest.raises(InvalidInputException):
        Coulomb(grid=grid_iso, embed=True, embed_scale=1)

    # Concentration units and ion preset resolution + override checks:
    assert np.isclose(float(Unit.parse("1.0 M")), _N_ION_1M)
    assert np.isclose(float(Unit.parse("1.0 mol/L")), _N_ION_1M)
    resolved_override = resolve_ions(
        {
            "Na+": dict(
                concentration=Unit.parse("1.0 M"), Rhs=Unit.parse("1.2 Angstrom")
            ),
            "Cl-": Unit.parse("1.0 mol/L"),
        }
    )
    assert resolved_override == [
        FluidIon("Na+", _N_ION_1M, +1.0, 1.2 * Unit.MAP["Angstrom"]),
        FluidIon("Cl-", _N_ION_1M, -1.0, ION_PROPERTIES["Cl-"].Rhs),
    ]
    custom_resolved = resolve_ions(
        {
            "Mg2+": dict(concentration=0.5 * _N_ION_1M, Z=2.0, Rhs=1.5),
            "Cl-": _N_ION_1M,
        }
    )
    assert custom_resolved[0] == FluidIon("Mg2+", 0.5 * _N_ION_1M, 2.0, 1.5)
    assert resolve_ions({"Na+": 0.0, "Cl-": 0.0}) == []

    # Derived Debye length matches 1M NaCl in water at 298 K:
    f_screened = Fluid(
        grid=grid, coulomb=coulomb, solvent="H2O", ions=_IONS_1M_NACL, linear={}
    )
    assert f_screened.model.screening_length is not None
    expected_lambda = np.sqrt(78.4 * DEFAULT_TEMPERATURE / (8.0 * np.pi * _N_ION_1M))
    assert np.isclose(f_screened.model.screening_length, expected_lambda, rtol=1e-12)

    # Nonlinear parameter & ion validation checks:
    gl_nl = GLSSA13(solvent="H2O", linear=False)
    assert gl_nl.nc == GLSSA13_NONLINEAR_PARAMS["H2O"].nc
    assert gl_nl.cavity_tension == GLSSA13_NONLINEAR_PARAMS["H2O"].cavity_tension
    with pytest.raises(InvalidInputException):
        Nonlinear(grid=grid, coulomb=coulomb)  # missing solvent dielectric params
    with pytest.raises(InvalidInputException):
        Nonlinear(grid=grid, coulomb=coulomb, solvent="H2O", p_mol=0.0)
    with pytest.raises(InvalidInputException):
        Nonlinear(grid=grid, coulomb=coulomb, solvent="H2O", p_mol=5.0)  # alpha < 0
    with pytest.raises(InvalidInputException):
        Nonlinear(
            grid=grid,
            coulomb=coulomb,
            solvent="H2O",
            ions={"Na+": 100.0 * _N_ION_1M, "Cl-": 100.0 * _N_ION_1M},
        )  # x0 >= 1 packing overflow
    with pytest.raises(InvalidInputException):
        Nonlinear(
            grid=grid,
            coulomb=coulomb,
            solvent="H2O",
            ions={
                "Na+": 2.0 * _N_ION_1M,
                "X2-": dict(concentration=_N_ION_1M, Z=-2.0, Rhs=3.0),
            },
        )  # steric Nonlinear requires |Z_cat| == |Z_an|
    with pytest.raises(InvalidInputException):
        Nonlinear(
            grid=grid,
            coulomb=coulomb,
            solvent="H2O",
            ions=_IONS_MIX,
        )  # steric Nonlinear rejects multi-ion mixture (requires linear_screening=True)
    with pytest.raises(InvalidInputException):
        resolve_ions({"Na+": _N_ION_1M, "Cl-": 0.5 * _N_ION_1M})  # non-neutral
    with pytest.raises(InvalidInputException):
        resolve_ions({"Na+": -_N_ION_1M, "Cl-": -_N_ION_1M})  # negative concentration
    with pytest.raises(InvalidInputException):
        resolve_ions({"Mg2+": _N_ION_1M, "Cl-": 2.0 * _N_ION_1M})  # missing Z/Rhs
    with pytest.raises(InvalidInputException):
        resolve_ions({"ZeroZ": dict(concentration=_N_ION_1M, Z=0.0, Rhs=1.0)})
    with pytest.raises(TypeError):
        Linear(grid=grid, coulomb=coulomb, solvent="H2O", screening_length=5.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Nonlinear(grid=grid, coulomb=coulomb, solvent="H2O", screening_length=5.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Fluid(
            grid=grid, coulomb=coulomb, solvent="H2O", linear=dict(CANDLE=dict(T=0.001))
        )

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


@dataclass
class _MockCore:
    f: torch.Tensor
    wr: torch.Tensor


@dataclass
class _MockPS:
    atomic_number: int
    Z_nuc: float = 8.0
    Z: float = 6.0
    n_core: _MockCore | None = None
    is_paw: bool = False


@dataclass
class _MockIons:
    n_ions: int
    positions: torch.Tensor
    symbols: list[str]
    pseudopotentials: list[_MockPS]
    slices: list[slice]
    n_types: int = 1
    Z: torch.Tensor | None = None


@pytest.mark.parametrize(
    ("model_key", "periodic", "coulomb_kwargs", "ion_spacing", "radii"),
    [
        ("linear", (True, True, True), {}, 0.0, {"O": 1.6}),
        ("linear", (False, False, False), {}, 0.6, {}),
        ("nonlinear", (True, True, False), dict(embed=True), 0.5, {}),
    ],
    ids=[
        "linear-periodic-override",
        "linear-isolated-ionspacing",
        "nonlinear-slab-ionspacing",
    ],
)
def test_soft_sphere_positions_and_ion_spacing(
    model_key: str,
    periodic: tuple[bool, bool, bool],
    coulomb_kwargs: dict[str, Any],
    ion_spacing: float,
    radii: dict[str, float],
) -> None:
    """Verify `SoftSphere` cavity shape, `ion_spacing`, caching, and position FD gradients."""
    grid = _make_test_grid(shape=(16, 16, 16), periodic=periodic)
    coulomb = Coulomb(grid=grid, **coulomb_kwargs)
    model_kwargs: dict[str, Any] = dict(
        ions=_IONS_1M_NACL,
        SoftSphere=dict(
            ion_spacing=ion_spacing,
            cavity_pressure=-1e-5,
            radii=radii,
        ),
    )
    if model_key == "linear":
        model_kwargs.update(threshold=1e-12, n_iterations=200)
    else:
        model_kwargs.update(
            energy_threshold=1e-13, grad_threshold=1e-7, n_iterations=300
        )
    fluid = Fluid(
        grid=grid, coulomb=coulomb, solvent="H2O", **{model_key: model_kwargs}
    )
    assert isinstance(fluid.model.variant, SoftSphere)

    # Offset charges slightly from atomic centers to break symmetry cleanly:
    pos0 = torch.tensor(
        [[0.46, 0.48, 0.47], [0.57, 0.49, 0.53], [0.43, 0.56, 0.52]],
        dtype=torch.double,
        device=rc.device,
    )
    dpos = torch.tensor(
        [[0.2, -0.3, 0.1], [-0.4, 0.2, 0.3], [0.1, 0.2, -0.3]],
        dtype=torch.double,
        device=rc.device,
    )
    ions = _MockIons(
        n_ions=3,
        positions=pos0.clone(),
        symbols=["O", "H"],
        pseudopotentials=[_MockPS(8), _MockPS(1)],
        slices=[slice(0, 1), slice(1, 3)],
    )
    n, rho_tilde, _, _ = _make_solute_fields(grid)
    rho_tilde = rho_tilde + ~(_make_gaussian_field(grid, peak=0.12, width=0.75)[0])

    def eval_energy(pos: torch.Tensor, *, need_grad: bool = False) -> float:
        ions.positions = pos.detach().clone()
        ions.positions.requires_grad_(need_grad)
        if need_grad:
            ions.positions.grad = torch.zeros_like(ions.positions)
        fluid.update(n, rho_tilde, phi_o_offset=0.1, ions=ions)  # type: ignore[arg-type]
        return float(fluid.model.energy)

    # Run once to populate shape cache, then run with gradients to exercise cache hit + grad:
    e0 = eval_energy(pos0, need_grad=False)
    variant = fluid.model.variant
    shape_cached = variant.shape
    e1 = eval_energy(pos0, need_grad=True)
    assert np.isclose(e0, e1, rtol=1e-12, atol=1e-13)
    assert variant.shape is shape_cached
    assert (variant.shape_ion is variant.shape) == (ion_spacing == 0.0)
    assert ions.positions.grad is not None
    dE_analytic = (ions.positions.grad * dpos).sum().item()

    delta = 1e-4
    dE_fd = (eval_energy(pos0 + delta * dpos) - eval_energy(pos0 - delta * dpos)) / (
        2.0 * delta
    )
    assert np.isclose(dE_analytic, dE_fd, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("model_key", ["linear", "nonlinear"])
def test_custom_variant(model_key: str, tmp_path: Path) -> None:
    """Verify plugging a plain custom `Variant` class into `Linear` and `Nonlinear`."""

    class _CustomSigmoidVariant:
        """Minimal non-TreeNode custom cavity with linear tension energy."""

        shape: FieldR

        def __init__(self, n0: float, gamma: float) -> None:
            self.n0 = n0
            self.gamma = gamma
            self._s_prime: torch.Tensor | None = None

        @property
        def shape_ion(self) -> FieldR:
            return self.shape

        def update_shape(self, fields: CavityFields) -> None:
            x = fields.n.data[0] / self.n0
            s = torch.reciprocal(1.0 + x * x)
            self._s_prime = (-2.0 / self.n0) * x * s * s
            self.shape = FieldR(fields.n.grid, data=s)

        def update_energy(self, energy: Energy, fields: CavityFields) -> None:
            energy["Acavity"] = (self.gamma * (1.0 - self.shape)).integral().detach()
            if self.shape.requires_grad:
                assert self.shape.grad is not None
                self.shape.grad.data -= self.gamma

        def propagate_shape_grad(self, fields: CavityFields) -> None:
            if fields.n.grad is None:
                return
            assert (self.shape.grad is not None) and (self._s_prime is not None)
            fields.n.grad.data[0] += self.shape.grad.data * self._s_prime

    grid = _make_test_grid((12, 12, 12))
    coulomb = Coulomb(grid=grid)
    variant = _CustomSigmoidVariant(n0=1e-2, gamma=5e-4)
    model_kwargs: dict[str, Any] = dict(custom=variant, ions=_IONS_1M_NACL)
    if model_key == "linear":
        model_kwargs["threshold"] = 1e-12
    else:
        model_kwargs.update(energy_threshold=1e-13, grad_threshold=1e-7)

    fluid = Fluid(
        grid=grid, coulomb=coulomb, solvent="H2O", **{model_key: model_kwargs}
    )
    assert fluid.model.variant is variant
    assert "variant" not in fluid.model.child_names

    n, rho_tilde, dn, drho_tilde = _make_solute_fields(grid)
    rho_tilde = rho_tilde + ~(_make_gaussian_field(grid, peak=0.06, width=0.9)[0])
    n.requires_grad_(True, clear=True)
    rho_tilde.requires_grad_(True, clear=True)
    fluid.update(n, rho_tilde, phi_o_offset=0.1)
    dE_analytic = ((n.grad ^ dn) + (rho_tilde.grad ^ drho_tilde)).item()

    delta = 1e-6
    n_p = n + delta * dn
    n_m = n - delta * dn
    fluid.update(n_p, rho_tilde + delta * drho_tilde, phi_o_offset=0.1)
    e_p = float(fluid.model.energy)
    fluid.update(n_m, rho_tilde - delta * drho_tilde, phi_o_offset=0.1)
    e_m = float(fluid.model.energy)
    assert np.isclose(dE_analytic, (e_p - e_m) / (2.0 * delta), rtol=1e-4, atol=1e-9)

    # Verify save_checkpoint handles both non-TreeNode and TreeNode custom variants:
    cp_file = str(tmp_path / "custom_variant.h5")
    if rc.n_procs > 1:
        cp_file = rc.comm.bcast(cp_file, root=0)
    with Checkpoint(cp_file, writable=True) as cp:
        fluid.save_checkpoint(CheckpointPath(cp), CheckpointContext("end"))

    tree_variant = LA12(solvent="H2O")
    fluid_tree = Fluid(
        grid=grid,
        coulomb=coulomb,
        solvent="H2O",
        **{model_key: dict(custom=tree_variant)},
    )
    assert fluid_tree.model.variant is tree_variant
    assert tree_variant.variant_name == "custom"
    assert "variant" in fluid_tree.model.child_names

    # Mutual exclusivity and protocol checks:
    with pytest.raises(ValueError, match="Cannot use more than one"):
        Fluid(
            grid=grid,
            coulomb=coulomb,
            solvent="H2O",
            **{model_key: dict(custom=variant, LA12={})},
        )
    with pytest.raises(TypeError, match="Variant protocol"):
        Fluid(
            grid=grid,
            coulomb=coulomb,
            solvent="H2O",
            **{model_key: dict(custom="invalid")},
        )


_STRESS_CASES: list[
    tuple[str, tuple[bool, bool, bool], dict[str, Any], dict[str, Any]]
] = [
    ("linear", (True, True, True), {}, dict(threshold=1e-13, LA12={})),
    ("linear", (True, True, True), {}, dict(threshold=1e-13, GLSSA13={})),
    ("linear", (True, True, True), {}, dict(threshold=1e-13, SS17={})),
    (
        "linear",
        (True, True, True),
        {},
        dict(threshold=1e-13, SCCS=dict(parameterization="g09beta")),
    ),
    (
        "linear",
        (True, True, True),
        {},
        dict(threshold=1e-13, SoftSphere=dict(ion_spacing=0.4)),
    ),
    ("linear", (True, True, True), {}, dict(threshold=1e-13, CANDLE={})),
    (
        "linear",
        (True, True, True),
        {},
        dict(threshold=1e-13, SGA13={}, ions=_IONS_1M_NACL),
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-10,
            n_iterations=150,
            LA12={},
            ions=_IONS_1M_NACL,
        ),
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-10,
            n_iterations=150,
            GLSSA13={},
            ions=_IONS_1M_NACL,
        ),
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-10,
            n_iterations=150,
            SoftSphere=dict(ion_spacing=0.4, cavity_pressure=-1e-5),
            ions=_IONS_1M_NACL,
        ),
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-10,
            n_iterations=150,
            CANON=dict(ion_spacing=0.5, cavity_pressure=-1e-5),
            ions=_IONS_1M_NACL,
        ),
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-10,
            n_iterations=150,
            SGA13={},
            ions=_IONS_1M_NACL,
        ),
    ),
    ("salsa", (True, True, True), {}, dict(threshold=1e-13, l_max=2, vdw_scale=0.0)),
    (
        "salsa",
        (True, True, True),
        {},
        dict(threshold=1e-13, ions=_IONS_1M_NACL),
    ),
    (
        "linear",
        (True, True, False),
        dict(embed=True),
        dict(threshold=1e-13, GLSSA13={}, ions=_IONS_1M_NACL),
    ),
    (
        "nonlinear",
        (True, True, False),
        dict(embed=True),
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-9,
            n_iterations=150,
            GLSSA13={},
            ions=_IONS_1M_NACL,
        ),
    ),
]
_STRESS_IDS = [
    "linear-LA12",
    "linear-GLSSA13",
    "linear-SS17",
    "linear-SCCS-g09beta",
    "linear-SoftSphere",
    "linear-CANDLE",
    "linear-SGA13",
    "nonlinear-LA12",
    "nonlinear-GLSSA13",
    "nonlinear-SoftSphere",
    "nonlinear-CANON",
    "nonlinear-SGA13",
    "salsa-novdw",
    "salsa-full",
    "linear-slab-embed",
    "nonlinear-slab-embed",
]


@pytest.mark.parametrize(
    ("model_key", "periodic", "coulomb_kwargs", "model_kwargs"),
    _STRESS_CASES,
    ids=_STRESS_IDS,
)
def test_fluid_stress(
    model_key: str,
    periodic: tuple[bool, bool, bool],
    coulomb_kwargs: dict[str, Any],
    model_kwargs: dict[str, Any],
) -> None:
    """Verify lattice gradients (`lattice_grad`) across fluid models and cavity variants."""
    is_slab = not all(periodic)
    R0 = torch.tensor(
        (
            [[8.0, 0.4, 0.0], [-0.2, 8.2, 0.0], [0.0, 0.0, 14.0]]
            if is_slab
            else [[8.0, 0.3, -0.2], [-0.1, 8.2, 0.4], [0.2, -0.2, 8.5]]
        ),
        dtype=torch.double,
        device=rc.device,
    )
    lattice = Lattice(
        Rbasis=R0.clone(),
        periodic=periodic,
        center=((0.5, 0.5, 0.5) if is_slab else (0.0, 0.0, 0.0)),
    )
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=((12, 12, 20) if is_slab else (18, 18, 18)),
        group=(dist.group.WORLD if rc.n_procs > 1 else None),
    )
    coulomb = Coulomb(grid=grid, n_ions=1, **coulomb_kwargs)
    fluid = Fluid(
        grid=grid, coulomb=coulomb, solvent="H2O", **{model_key: model_kwargs}
    )

    # Fixed fractional-grid fields representing DFT inputs held constant across R steps:
    n_data = _make_gaussian_field(
        grid, peak=0.04, width=1.0, shift=(0.0 if is_slab else 1e-4)
    ).data.clone()
    rho_nuc = _make_gaussian_field(grid, peak=0.04, width=0.75).data[0]
    rho_data = (~(FieldR(grid, data=n_data[0] - rho_nuc))).data.clone()
    sigma_data = (
        FieldR(grid, data=n_data[0])
        .gradient(zero_nyquist=True)
        .data.square()
        .sum(dim=0)
        .clone()
    )
    ions = _MockIons(
        n_ions=1,
        positions=torch.tensor(
            [[0.48, 0.51, 0.49]], dtype=torch.double, device=rc.device
        ),
        symbols=["O"],
        pseudopotentials=[
            _MockPS(
                atomic_number=8,
                Z_nuc=8.0,
                Z=6.0,
                n_core=_MockCore(
                    f=torch.tensor([[0.5]], dtype=torch.double, device=rc.device),
                    wr=torch.tensor([4.0], dtype=torch.double, device=rc.device),
                ),
            )
        ],
        slices=[slice(0, 1)],
        Z=torch.tensor([8.0], dtype=torch.double, device=rc.device),
    )
    strain = torch.tensor(
        (
            [[0.4, 0.15, 0.0], [0.15, -0.3, 0.0], [0.0, 0.0, 0.0]]
            if is_slab
            else [[0.4, 0.15, -0.1], [0.15, -0.3, 0.2], [-0.1, 0.2, 0.25]]
        ),
        dtype=torch.double,
        device=rc.device,
    )

    def eval_fn(R: torch.Tensor, *, need_grad: bool = False) -> tuple[float, float]:
        lattice.update(R, report_change=False)
        coulomb.update_lattice_dependent()
        n = FieldR(grid, data=n_data.clone())
        rho_tilde = FieldH(grid, data=rho_data.clone())
        sigma = (
            FieldR(grid, data=sigma_data.clone()) if fluid.model.need_sigma else None
        )
        lattice_grad = (
            torch.zeros((3, 3), dtype=torch.double, device=rc.device)
            if need_grad
            else None
        )
        fluid.update(
            n,
            rho_tilde,
            phi_o_offset=0.06,
            ions=ions,
            sigma=sigma,
            lattice_grad=lattice_grad,
        )
        dE = (
            float((lattice_grad * strain).sum().item())
            if lattice_grad is not None
            else 0.0
        )
        return float(fluid.model.energy), dE

    _, dE_analytic = eval_fn(R0.clone(), need_grad=True)
    delta = 5e-5
    eye3 = torch.eye(3, dtype=torch.double, device=rc.device)
    e_p, _ = eval_fn((eye3 + delta * strain) @ R0)
    e_m, _ = eval_fn((eye3 - delta * strain) @ R0)
    dE_fd = (e_p - e_m) / (2.0 * delta)
    assert np.isclose(dE_analytic, dE_fd, rtol=1e-4, atol=1e-7)


def test_slab_mask_geometry(tmp_path: Path) -> None:
    """Verify `SlabMask` coordinate mapping, wraparound, ion inheritance, and embedder."""
    grid = _make_test_grid(shape=(8, 8, 16), periodic=(True, True, True))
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
        # iv_large = 0 maps to center = 0.5 (excluded); iv_large = half cell (0.5) is buffer (1.0):
        assert torch.all(m_emb.data[z_large == 0.0] < 1e-4)
        assert torch.all(
            m_emb.data[torch.isclose(z_large, torch.tensor(0.5))] > (1.0 - 1e-4)
        )

    # Checkpoint round-trip of Fluid with SlabMask:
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
        bump = _make_gaussian_field(grid, peak=0.8, width=1.2).data[0]
        return FieldR(grid, data=1.0 - bump), None


_MASK_GRADIENT_CASES: list[
    tuple[str, tuple[bool, bool, bool], dict[str, Any], Any, dict[str, Any], bool]
] = [
    (
        "linear",
        (True, True, True),
        {},
        dict(slab=dict(axis=2, start=0.35, stop=0.65, sigma=0.6)),
        dict(threshold=1e-12, n_iterations=500, GLSSA13={}, ions=_IONS_1M_NACL),
        False,
    ),
    (
        "linear",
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
        dict(threshold=1e-12, n_iterations=500, GLSSA13={}, ions=_IONS_1M_NACL),
        False,
    ),
    (
        "linear",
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
        dict(threshold=1e-12, n_iterations=500, GLSSA13={}, ions=_IONS_1M_NACL),
        False,
    ),
    (
        "linear",
        (True, True, False),
        dict(embed=True),
        dict(slab=dict(axis=2, start=0.35, stop=0.65, sigma=0.6)),
        dict(threshold=1e-12, n_iterations=500, GLSSA13={}, ions=_IONS_1M_NACL),
        False,
    ),
    (
        "linear",
        (True, True, True),
        {},
        CavityMask(slab=SlabMask(axis=2, start=0.35, stop=0.65, sigma=0.6)),
        dict(threshold=1e-12, n_iterations=1500, SoftSphere={}, ions=_IONS_1M_NACL),
        True,
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(
            slab=dict(
                axis=2,
                start=0.35,
                stop=0.65,
                start_ion=0.25,
                stop_ion=0.75,
                sigma=0.4,
            )
        ),
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            SoftSphere={},
            ions=_IONS_1M_NACL,
        ),
        True,
    ),
    (
        "nonlinear",
        (True, True, True),
        {},
        dict(slab=dict(axis=2, start=0.35, stop=0.65, sigma=0.4)),
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            CANON=dict(ion_spacing=0.5, cavity_pressure=-1e-5),
            ions=_IONS_1M_NACL,
        ),
        False,
    ),
    (
        "salsa",
        (True, True, True),
        {},
        dict(slab=dict(axis=2, start=0.35, stop=0.65, sigma=0.4)),
        dict(threshold=1e-12, l_max=2, ions=_IONS_1M_NACL),
        False,
    ),
    (
        "linear",
        (True, True, True),
        {},
        dict(custom=_GaussianCustomMask()),
        dict(threshold=1e-12, GLSSA13={}, ions=_IONS_1M_NACL),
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
    periodic: tuple[bool, bool, bool],
    coulomb_kwargs: dict[str, Any],
    mask_arg: Any,
    model_kwargs: dict[str, Any],
    check_forces: bool,
) -> None:
    """Verify FD density/charge/ionic gradients with `CavityMask` across fluid models."""
    grid = _make_test_grid(shape=(16, 16, 16), periodic=periodic)
    coulomb = Coulomb(grid=grid, **coulomb_kwargs)
    fluid = Fluid(
        grid=grid,
        coulomb=coulomb,
        solvent="H2O",
        cavity_mask=mask_arg,
        **{model_key: model_kwargs},
    )
    assert fluid.cavity_mask.enabled
    n, rho_tilde, dn, drho_tilde = _make_solute_fields(grid)
    rho_tilde = rho_tilde + ~(_make_gaussian_field(grid, peak=0.1, width=0.9)[0])
    need_sigma = fluid.model.need_sigma
    sigma = (
        FieldR(
            grid,
            data=FieldR(grid, data=n.data[0])
            .gradient(zero_nyquist=True)
            .data.square()
            .sum(dim=0),
        )
        if need_sigma
        else None
    )
    dsigma = FieldR(grid, data=_make_gaussian_field(grid, peak=1e-5, width=1.6).data[0])

    pos0 = torch.tensor([[0.48, 0.51, 0.49]], dtype=torch.double, device=rc.device)
    dpos = torch.tensor([[0.1, -0.08, 0.12]], dtype=torch.double, device=rc.device)
    ions = (
        _MockIons(
            n_ions=1,
            positions=pos0.clone(),
            symbols=["O"],
            pseudopotentials=[_MockPS(atomic_number=8, Z_nuc=8.0, Z=6.0)],
            slices=[slice(0, 1)],
            Z=torch.tensor([8.0], dtype=torch.double, device=rc.device),
        )
        if check_forces
        else None
    )

    def eval_fluid(
        cur_x: FieldR,
        cur_rho_tilde: FieldH,
        cur_pos: torch.Tensor | None = None,
        *,
        need_grad: bool = False,
    ) -> float:
        cur_n = n if need_sigma else cur_x
        cur_sigma = cur_x if need_sigma else None
        cur_n.requires_grad_(need_grad and (not need_sigma), clear=True)
        if cur_sigma is not None:
            cur_sigma.requires_grad_(need_grad, clear=True)
        cur_rho_tilde.requires_grad_(need_grad, clear=True)
        if ions is not None:
            assert cur_pos is not None
            ions.positions = cur_pos.clone()
            ions.positions.requires_grad_(need_grad)
            ions.positions.grad = (
                torch.zeros_like(ions.positions) if need_grad else None
            )
        fluid.update(cur_n, cur_rho_tilde, phi_o_offset=0.1, ions=ions, sigma=cur_sigma)
        return float(fluid.model.energy)

    x0 = sigma if need_sigma else n
    dx = dsigma if need_sigma else dn
    assert x0 is not None
    eval_fluid(x0, rho_tilde, pos0, need_grad=True)
    dE_analytic = ((x0.grad ^ dx) + (rho_tilde.grad ^ drho_tilde)).item()
    delta = 1e-6
    dE_fd = (
        eval_fluid(x0 + delta * dx, rho_tilde + delta * drho_tilde, pos0)
        - eval_fluid(x0 - delta * dx, rho_tilde - delta * drho_tilde, pos0)
    ) / (2.0 * delta)
    assert np.isclose(dE_analytic, dE_fd, rtol=1e-4, atol=1e-9)

    if check_forces:
        eval_fluid(x0, rho_tilde, pos0, need_grad=True)
        assert (ions is not None) and (ions.positions.grad is not None)
        dE_pos_analytic = float((ions.positions.grad * dpos).sum().item())
        dE_pos_fd = (
            eval_fluid(x0, rho_tilde, pos0 + delta * dpos)
            - eval_fluid(x0, rho_tilde, pos0 - delta * dpos)
        ) / (2.0 * delta)
        assert np.isclose(dE_pos_analytic, dE_pos_fd, rtol=1e-4, atol=1e-9)


def test_salsa_rejects_separate_ion_mask() -> None:
    """Verify SaLSA raises an informative error if ion mask differs from diel mask."""
    grid = _make_test_grid(shape=(12, 12, 12))
    coulomb = Coulomb(grid=grid)
    fluid = Fluid(
        grid=grid,
        coulomb=coulomb,
        solvent="H2O",
        cavity_mask=dict(
            slab=dict(axis=2, start=0.3, stop=0.7, start_ion=0.2, stop_ion=0.8)
        ),
        salsa=dict(l_max=1, ions=_IONS_1M_NACL),
    )
    n, rho_tilde, _, _ = _make_solute_fields(grid)
    with pytest.raises(ValueError, match="ionic mask"):
        fluid.update(n, rho_tilde, phi_o_offset=0.0)


_CHECKPOINT_CASES: list[
    tuple[tuple[bool, bool, bool], dict[str, Any], dict[str, Any] | None]
] = [
    (
        (True, True, True),
        dict(
            solvent="H2O",
            T=310.0 * Unit.MAP["K"],
            ions={
                "Na+": _N_ION_1M,
                "Cl-": {"concentration": _N_ION_1M, "Rhs": 4.2},
            },
            linear=dict(threshold=1e-13, n_iterations=1000, GLSSA13=dict(nc=5e-4)),
            cavity_mask=dict(
                slab=dict(axis=2, start=0.35, stop=0.65, start_ion=0.3, stop_ion=0.7)
            ),
        ),
        None,
    ),
    (
        (True, True, True),
        dict(
            solvent="H2O",
            ions=_IONS_1M_NACL,
            linear=dict(
                threshold=1e-11,
                SCCS=dict(parameterization="g09beta", cavity_pressure=-1e-5),
            ),
        ),
        None,
    ),
    (
        (True, True, True),
        dict(
            solvent="H2O",
            ions=_IONS_1M_NACL,
            linear=dict(threshold=1e-11, CANDLE=dict(p_cavity=20.0)),
        ),
        None,
    ),
    (
        (True, True, True),
        dict(
            solvent="H2O",
            ions=_IONS_1M_NACL,
            nonlinear=dict(
                energy_threshold=1e-14,
                grad_threshold=1e-11,
                n_iterations=300,
                method="cg",
                SoftSphere=dict(ion_spacing=0.5, radii={"O": 2.9}),
            ),
        ),
        dict(n_ions=1),
    ),
    (
        (True, True, True),
        dict(
            solvent="H2O",
            ions=_IONS_1M_NACL,
            nonlinear=dict(
                energy_threshold=1e-14,
                grad_threshold=1e-11,
                n_iterations=300,
                CANON=dict(ion_spacing=0.4, cavity_pressure=-1e-5),
            ),
        ),
        None,
    ),
    (
        (True, True, True),
        dict(
            solvent="H2O",
            ions=_IONS_1M_NACL,
            nonlinear=dict(
                energy_threshold=1e-14,
                grad_threshold=1e-11,
                n_iterations=300,
                SGA13=dict(vdw_scale=0.5),
            ),
        ),
        None,
    ),
    (
        (True, True, True),
        dict(
            solvent="H2O",
            ions=_IONS_1M_NACL,
            salsa=dict(threshold=1e-11, l_max=1, vdw_scale=0.5),
        ),
        None,
    ),
    (
        (False, False, False),
        dict(
            solvent="H2O",
            ions=_IONS_1M_NACL,
            linear=dict(threshold=1e-11, SS17={}),
            cavity_mask=dict(slab=dict(axis=2, start=0.35, stop=0.65, sigma=0.6)),
        ),
        None,
    ),
]
_CHECKPOINT_IDS = [
    "linear-GLSSA13-mask",
    "linear-SCCS",
    "linear-CANDLE",
    "nonlinear-SoftSphere-radii",
    "nonlinear-CANON",
    "nonlinear-SGA13",
    "salsa",
    "linear-SS17-isolated-embed",
]


@pytest.mark.parametrize(
    ("periodic", "fluid_kwargs", "ions_cfg"),
    _CHECKPOINT_CASES,
    ids=_CHECKPOINT_IDS,
)
def test_fluid_checkpoint_roundtrip(
    periodic: tuple[bool, bool, bool],
    fluid_kwargs: dict[str, Any],
    ions_cfg: dict[str, Any] | None,
    tmp_path: Path,
) -> None:
    """Verify Fluid config/parameter attrs and `phi` state save and reload cleanly."""
    grid = _make_test_grid(shape=(12, 12, 12), periodic=periodic)
    coulomb = Coulomb(grid=grid)
    f0 = Fluid(grid=grid, coulomb=coulomb, **fluid_kwargs)

    n, rho_tilde, _, _ = _make_solute_fields(grid)
    rho_tilde = rho_tilde + ~(_make_gaussian_field(grid, peak=0.08, width=0.9)[0])
    ions = (
        _MockIons(
            n_ions=1,
            positions=torch.tensor(
                [[0.48, 0.51, 0.49]], dtype=torch.double, device=rc.device
            ),
            symbols=["O"],
            pseudopotentials=[_MockPS(atomic_number=8, Z_nuc=8.0, Z=6.0)],
            slices=[slice(0, 1)],
            Z=torch.tensor([8.0], dtype=torch.double, device=rc.device),
        )
        if (ions_cfg is not None)
        else None
    )
    sigma = (
        FieldR(
            grid,
            data=FieldR(grid, data=n.data[0])
            .gradient(zero_nyquist=True)
            .data.square()
            .sum(dim=0),
        )
        if f0.model.need_sigma
        else None
    )
    f0.update(n, rho_tilde, phi_o_offset=0.1, ions=ions, sigma=sigma)
    e0 = float(f0.model.energy)
    phi0 = f0.model.phi_tilde.data.clone()

    cp_file = str(tmp_path / "fluid_ckpt.h5")
    if rc.n_procs > 1:
        cp_file = rc.comm.bcast(cp_file, root=0)
    with Checkpoint(cp_file, writable=True) as cp:
        f0.save_checkpoint(
            CheckpointPath(cp).relative("fluid"), CheckpointContext("end")
        )
    if rc.n_procs > 1:
        rc.comm.Barrier()

    # Restart without repeating YAML parameters (matching System.add_child + initialize=False flow):
    coulomb1 = Coulomb(grid=grid, initialize=False)
    with Checkpoint(cp_file) as cp:
        host = TreeNode()
        host.add_child(
            "fluid",
            Fluid,
            None,
            CheckpointPath(cp),
            grid=grid,
            coulomb=coulomb1,
        )
        f1: Fluid = host.fluid  # type: ignore[attr-defined]
        coulomb1.initialize_kernels(f1.enabled)
        f1.initialize_grid()

    assert f1.enabled == f0.enabled
    assert type(f1.model) is type(f0.model)
    assert f1.solvent == f0.solvent
    assert f1.model.T == pytest.approx(f0.model.T)
    assert f1.model.ions == f0.model.ions
    assert f1.cavity_mask.enabled == f0.cavity_mask.enabled
    assert type(f1.cavity_mask.mask) is type(f0.cavity_mask.mask)
    if isinstance(f0.model, (Linear, Nonlinear)):
        assert type(f1.model.variant) is type(f0.model.variant)
    assert torch.allclose(
        (~f1.model.phi_tilde).data,
        (~FieldH(f1.model.grid, data=phi0)).data,
        atol=1e-12,
        rtol=1e-12,
    )

    # Confirm warm-started state already satisfies solver residual / energy:
    f1.update(n, rho_tilde, phi_o_offset=0.1, ions=ions, sigma=sigma)
    assert float(f1.model.energy) == pytest.approx(e0, rel=1e-12, abs=1e-12)
    if isinstance(f1.model, (Linear, SaLSA)):
        rho_in = (
            rho_tilde.clone()
            if (f1.embedder is None)
            else ~f1.embedder.expand(~rho_tilde)
        )
        if f1.model.zero_nyquist:
            rho_in.zero_nyquist()
        assert f1.model.solve(rho_in, f1.model.phi_tilde) == 0


def test_fluid_checkpoint_overrides_and_shape_mismatch(tmp_path: Path) -> None:
    """Verify YAML overrides win over checkpoint attrs and grid-size changes don't crash."""
    grid0 = _make_test_grid(shape=(12, 12, 12))
    coul0 = Coulomb(grid=grid0)
    f0 = Fluid(
        grid=grid0,
        coulomb=coul0,
        solvent="H2O",
        ions=_IONS_1M_NACL,
        linear=dict(threshold=1e-10, GLSSA13=dict(nc=5e-4)),
    )
    n0, rho0, _, _ = _make_solute_fields(grid0)
    f0.update(n0, rho0, phi_o_offset=0.0)

    cp_file = str(tmp_path / "override.h5")
    if rc.n_procs > 1:
        cp_file = rc.comm.bcast(cp_file, root=0)
    with Checkpoint(cp_file, writable=True) as cp:
        f0.save_checkpoint(
            CheckpointPath(cp).relative("fluid"), CheckpointContext("end")
        )
    if rc.n_procs > 1:
        rc.comm.Barrier()

    # 1. Partial override of child parameter + grid size change (should skip phi cleanly):
    grid1 = _make_test_grid(shape=(16, 16, 16))
    with Checkpoint(cp_file) as cp:
        h1 = TreeNode()
        h1.add_child(
            "fluid",
            Fluid,
            dict(linear=dict(threshold=1e-12)),
            CheckpointPath(cp),
            grid=grid1,
            coulomb=Coulomb(grid=grid1),
        )
        f1: Fluid = h1.fluid  # type: ignore[attr-defined]
    assert isinstance(f1.model, Linear)
    assert f1.model.threshold == pytest.approx(1e-12)
    assert isinstance(f1.model.variant, GLSSA13)
    assert f1.model.variant.nc == pytest.approx(5e-4)
    assert torch.all(f1.model.phi_tilde.data == 0.0)

    # 2. Switch model on restart while preserving Fluid-level solvent/T/ions:
    with Checkpoint(cp_file) as cp:
        h2 = TreeNode()
        h2.add_child(
            "fluid",
            Fluid,
            dict(nonlinear=dict(grad_threshold=1e-7)),
            CheckpointPath(cp),
            grid=grid0,
            coulomb=Coulomb(grid=grid0),
        )
        f2: Fluid = h2.fluid  # type: ignore[attr-defined]
    assert isinstance(f2.model, Nonlinear)
    assert f2.model.ions == f0.model.ions
