"""Tests for solvation free energies, FD gradients, and linear-limit consistency."""

from __future__ import annotations
from typing import Any

import numpy as np
import pytest
import torch

from qimpy import rc
from qimpy.grid import FieldH, FieldR
from qimpy.grid.coulomb import Coulomb
from . import Fluid, Linear, Nonlinear
from .conftest import (
    IONS_1M_NACL,
    IONS_MIX,
    check_fluid_gradients,
    make_gaussian_field,
    make_test_grid,
)

_FLUID_GRADIENT_CASES: list[
    tuple[
        str,
        tuple[int, int, int],
        tuple[bool, bool, bool],
        dict[str, Any],
        dict[str, Any],
        float,
    ]
] = [
    (
        "linear",
        (16, 16, 16),
        (True, True, True),
        {},
        dict(threshold=1e-12, LA12={}),
        0.06,
    ),
    (
        "linear",
        (16, 16, 16),
        (True, True, True),
        {},
        dict(threshold=1e-12, GLSSA13={}),
        0.06,
    ),
    (
        "linear",
        (16, 16, 16),
        (True, True, True),
        {},
        dict(threshold=1e-12, SS17={}),
        0.06,
    ),
    (
        "linear",
        (16, 16, 16),
        (True, True, True),
        {},
        dict(threshold=1e-12, SoftSphere={}),
        0.06,
    ),
    (
        "linear",
        (16, 16, 16),
        (True, True, True),
        {},
        dict(threshold=1e-12, GLSSA13={}, ions=IONS_1M_NACL),
        0.06,
    ),
    (
        "linear",
        (16, 16, 16),
        (True, True, True),
        {},
        dict(threshold=1e-12, SCCS=dict(parameterization="g09beta")),
        0.06,
    ),
    (
        "linear",
        (16, 16, 16),
        (False, False, False),
        {},
        dict(threshold=1e-12, GLSSA13={}),
        0.06,
    ),
    (
        "linear",
        (12, 12, 12),
        (True, True, False),
        dict(embed=True),
        dict(
            threshold=1e-12,
            SCCS=dict(parameterization="g09beta"),
            ions=IONS_MIX,
        ),
        0.06,
    ),
    (
        "linear",
        (12, 12, 12),
        (False, False, False),
        dict(embed_scale=3),
        dict(
            threshold=1e-12,
            SCCS=dict(parameterization="g09beta"),
            ions=IONS_1M_NACL,
        ),
        0.06,
    ),
    (
        "linear",
        (16, 16, 16),
        (True, True, True),
        {},
        dict(threshold=1e-12, CANDLE={}),
        0.06,
    ),
    (
        "linear",
        (16, 16, 16),
        (True, True, True),
        {},
        dict(threshold=1e-12, CANDLE={}, ions=IONS_MIX),
        0.06,
    ),
    (
        "linear",
        (12, 12, 12),
        (False, False, False),
        {},
        dict(threshold=1e-12, CANDLE={}, ions=IONS_1M_NACL),
        0.06,
    ),
    (
        "linear",
        (16, 16, 16),
        (True, True, True),
        {},
        dict(threshold=1e-12, SGA13={}, ions=IONS_1M_NACL),
        0.06,
    ),
    (
        "nonlinear",
        (12, 12, 12),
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
        (12, 12, 12),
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
        (12, 12, 12),
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            GLSSA13={},
            ions=IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "nonlinear",
        (12, 12, 12),
        (False, False, False),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            GLSSA13={},
            ions=IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "nonlinear",
        (12, 12, 12),
        (True, True, False),
        dict(embed=True),
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            GLSSA13={},
            ions=IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "nonlinear",
        (12, 12, 12),
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            SS17={},
            ions=IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "nonlinear",
        (12, 12, 12),
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            SoftSphere={},
            ions=IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "nonlinear",
        (12, 12, 12),
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            CANON=dict(ion_spacing=0.6, cavity_pressure=-1e-5),
            ions=IONS_1M_NACL,
        ),
        -0.06,
    ),
    (
        "nonlinear",
        (12, 12, 12),
        (True, True, True),
        {},
        dict(
            energy_threshold=1e-13,
            grad_threshold=1e-7,
            n_iterations=300,
            SGA13={},
            ions=IONS_1M_NACL,
        ),
        0.15,
    ),
    (
        "salsa",
        (12, 12, 12),
        (True, True, True),
        {},
        dict(threshold=1e-12, l_max=2),
        0.06,
    ),
    (
        "salsa",
        (12, 12, 12),
        (False, False, False),
        {},
        dict(threshold=1e-12, ions=IONS_1M_NACL),
        0.12,
    ),
]
_FLUID_GRADIENT_IDS = [
    "LA12",
    "GLSSA13",
    "SS17",
    "SoftSphere",
    "GLSSA13-screened",
    "SCCS-g09beta",
    "GLSSA13-isolated-autoembed",
    "SCCS-slab-screened",
    "SCCS-isolated-scale3",
    "CANDLE",
    "CANDLE-screened",
    "CANDLE-isolated-autoembed",
    "SGA13",
    "NL-LA12",
    "NL-GLSSA13",
    "NL-GLSSA13-screened",
    "NL-GLSSA13-isolated-autoembed",
    "NL-GLSSA13-slab-screened",
    "NL-SS17",
    "NL-SoftSphere",
    "NL-CANON-ionspacing",
    "NL-SGA13",
    "SaLSA",
    "SaLSA-isolated-screened",
]


@pytest.mark.parametrize(
    ("model_key", "shape", "periodic", "coulomb_kwargs", "model_kwargs", "extra_peak"),
    _FLUID_GRADIENT_CASES,
    ids=_FLUID_GRADIENT_IDS,
)
def test_fluid_gradients(
    model_key: str,
    shape: tuple[int, int, int],
    periodic: tuple[bool, bool, bool],
    coulomb_kwargs: dict[str, Any],
    model_kwargs: dict[str, Any],
    extra_peak: float,
) -> None:
    """Verify full `Linear`, `Nonlinear`, and `SaLSA` solvation energy and FD gradients."""
    grid = make_test_grid(shape=shape, periodic=periodic)
    coulomb = Coulomb(grid=grid, **coulomb_kwargs)
    fluid = Fluid(
        grid=grid,
        coulomb=coulomb,
        solvent="H2O",
        **{model_key: model_kwargs},
    )
    assert fluid.enabled
    assert coulomb.embed == (not all(periodic))
    check_fluid_gradients(fluid, grid, extra_peak=extra_peak)


@pytest.mark.parametrize(
    "ions",
    [None, IONS_1M_NACL, IONS_MIX],
    ids=["unscreened", "screened", "multicomponent"],
)
def test_nonlinear_linear_limit(ions: dict[str, Any] | None) -> None:
    """Verify `Nonlinear` reproduces `Linear` exactly when both switches are linear."""
    grid = make_test_grid(shape=(32, 32, 32), periodic=(True, True, True))
    n = make_gaussian_field(grid, peak=0.04, width=0.85)
    rho_nuc = make_gaussian_field(grid, peak=0.04, width=0.65).data[0]
    rho_tilde = ~(FieldR(grid, data=n.data[0] - rho_nuc))
    rho_tilde = rho_tilde + ~(make_gaussian_field(grid, peak=0.02, width=0.75)[0])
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


def test_linear_nyquist_zeroing() -> None:
    """Verify screened `Linear` projects out Nyquist modes in Hessian and preconditioner."""
    grid = make_test_grid(shape=(16, 16, 16), periodic=(True, True, True))
    n = make_gaussian_field(grid, peak=0.05, width=0.8)
    rho_tilde = ~FieldR(grid, data=n.data[0] - n.data[0].mean())
    fluid = Fluid(
        grid=grid,
        coulomb=Coulomb(grid=grid),
        solvent="H2O",
        ions=IONS_1M_NACL,
        linear=dict(threshold=1e-12, GLSSA13={}),
    )
    assert isinstance(fluid.model, Linear)
    fluid.update(n, rho_tilde, 0.0)

    probe = FieldH(
        grid, data=torch.ones(grid.shapeH_mine, dtype=torch.cdouble, device=rc.device)
    )
    probe_nz = probe.clone()
    probe_nz.zero_nyquist()
    assert (probe - probe_nz).norm().item() > 0.0
    for out in (fluid.model.hessian(probe), fluid.model.precondition(probe)):
        out_nz = out.clone()
        out_nz.zero_nyquist()
        assert (out - out_nz).norm().item() == 0.0
    phi_nz = fluid.model.phi_tilde.clone()
    phi_nz.zero_nyquist()
    assert (fluid.model.phi_tilde - phi_nz).norm().item() == 0.0


def test_nonlinear_screening_bounds() -> None:
    """Verify odd-extension screening spline positivity and steric `Q_max` assertion."""
    from ._nonlinear import _eval_poly_01

    grid = make_test_grid(shape=(12, 12, 12), periodic=(True, True, True))
    n = make_gaussian_field(grid, peak=0.05, width=0.8)
    fluid = Fluid(
        grid=grid,
        coulomb=Coulomb(grid=grid),
        solvent="H2O",
        ions=IONS_1M_NACL,
        nonlinear=dict(GLSSA13={}),
    )
    assert isinstance(fluid.model, Nonlinear)
    screening = fluid.model._screening
    assert (screening is not None) and (screening.poly_coeff is not None)

    # Odd left BC keeps E_inv = 1 / (1 + energy) strictly positive across domain:
    vm = torch.linspace(1e-13, 2.0 - 1e-13, 50000, dtype=torch.double, device=rc.device)
    E_inv, _ = _eval_poly_01(vm, 1.0 / screening._DX, screening.poly_coeff, False)
    assert torch.all(E_inv > 0.0)

    # Solute net charge exceeding cell steric packing capacity must raise AssertionError:
    shape_ion_est = grid.lattice.volume
    Q_over_neg = -(shape_ion_est * screening.q_max_neg + 1.0)
    Q_over_pos = shape_ion_est * screening.q_max_pos + 1.0
    for Q_solute in (Q_over_neg, Q_over_pos):
        rho_tilde = ~FieldR(
            grid,
            data=torch.full(
                grid.shapeR_mine, Q_solute / grid.lattice.volume, device=rc.device
            ),
        )
        with pytest.raises(AssertionError, match="Q_max"):
            fluid.update(n, rho_tilde, 0.0)
