"""Tests for fluid lattice gradients (stress) across models and variants."""

from __future__ import annotations
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist

from qimpy import rc
from qimpy.grid import FieldH, FieldR, Grid
from qimpy.grid.coulomb import Coulomb
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from . import Fluid
from .conftest import IONS_1M_NACL, MockCore, MockIons, MockPS, make_gaussian_field

_STRESS_CASES: list[
    tuple[str, tuple[bool, bool, bool], dict[str, Any], dict[str, Any]]
] = [
    ("linear", (True, True, True), {}, dict(threshold=1e-13, GLSSA13={})),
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
        dict(threshold=1e-13, SGA13={}, ions=IONS_1M_NACL),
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
            ions=IONS_1M_NACL,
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
            ions=IONS_1M_NACL,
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
            ions=IONS_1M_NACL,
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
            ions=IONS_1M_NACL,
        ),
    ),
    ("salsa", (True, True, True), {}, dict(threshold=1e-13, l_max=2, vdw_scale=0.0)),
    (
        "salsa",
        (True, True, True),
        {},
        dict(threshold=1e-13, ions=IONS_1M_NACL),
    ),
    (
        "linear",
        (True, True, False),
        dict(embed=True),
        dict(threshold=1e-13, GLSSA13={}, ions=IONS_1M_NACL),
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
            ions=IONS_1M_NACL,
        ),
    ),
]
_STRESS_IDS = [
    "linear-GLSSA13",
    "linear-SCCS-g09beta",
    "linear-SoftSphere",
    "linear-CANDLE",
    "linear-SGA13",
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
        shape=((12, 12, 20) if is_slab else (14, 14, 14)),
        group=(dist.group.WORLD if rc.n_procs > 1 else None),
    )
    coulomb = Coulomb(grid=grid, n_ions=1, **coulomb_kwargs)
    fluid = Fluid(
        grid=grid, coulomb=coulomb, solvent="H2O", **{model_key: model_kwargs}
    )

    n_data = make_gaussian_field(
        grid, peak=0.04, width=1.0, shift=(0.0 if is_slab else 1e-4)
    ).data.clone()
    rho_nuc = make_gaussian_field(grid, peak=0.04, width=0.75).data[0]
    rho_data = (~(FieldR(grid, data=n_data[0] - rho_nuc))).data.clone()
    sigma_data = (
        FieldR(grid, data=n_data[0])
        .gradient(zero_nyquist=True)
        .data.square()
        .sum(dim=0)
        .clone()
    )
    ions = MockIons(
        n_ions=1,
        positions=torch.tensor(
            [[0.48, 0.51, 0.49]], dtype=torch.double, device=rc.device
        ),
        symbols=["O"],
        pseudopotentials=[
            MockPS(
                atomic_number=8,
                Z_nuc=8.0,
                Z=6.0,
                n_core=MockCore(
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
            ions=ions,  # type: ignore[arg-type]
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
