from __future__ import annotations
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch

from qimpy import rc
from qimpy.dft import System
from qimpy.dft.ions.vdw import D3
from qimpy.io import (
    Checkpoint,
    CheckpointContext,
    CheckpointPath,
    InvalidInputException,
)


def test_d3_xc_params_and_validation() -> None:
    """Verify D3 XC functional parameter lookups, overrides, and error checks."""
    pbe_bj = D3.get_xc_params("gga-pbe", "bj")
    assert pbe_bj == D3.XCParams(1.0, 0.7875, 0.4289, 4.4407)
    assert D3.get_xc_params("gga-xc-pbe", "bj") == pbe_bj
    assert D3.get_xc_params("mgga-r2scan", "bj") == D3.XCParams(
        1.0, 0.7898, 0.4948, 5.7308
    )
    assert D3.get_xc_params("hyb-hse06", "bj") == D3.XCParams(
        1.0, 2.3100, 0.3830, 5.6850
    )
    assert D3.get_xc_params("hyb-gga-xc-b3lyp", "zero") == D3.XCParams(
        1.0, 1.703, 1.261, 1.0
    )
    assert D3.get_xc_params("lda-pz", "zero") == D3.XCParams(1.0, -1.957, 0.999, 0.697)

    # Partial override preserves functional defaults:
    assert D3.get_xc_params("gga-pbe", "bj", s8=0.5) == D3.XCParams(
        1.0, 0.5, 0.4289, 4.4407
    )

    # Unknown functional requires all four explicit parameters:
    with pytest.raises(InvalidInputException):
        D3.get_xc_params("mgga-r2scan", "zero")
    assert D3.get_xc_params(
        "mgga-r2scan", "zero", s6=1.0, s8=0.5, p1=1.2, p2=1.0
    ) == D3.XCParams(1.0, 0.5, 1.2, 1.0)

    # Reject mismatched damping keywords on D3.__init__:
    with pytest.raises(InvalidInputException):
        D3(damping="bj", sr6=1.0)
    with pytest.raises(InvalidInputException):
        D3(damping="zero", a1=0.4)


@pytest.mark.parametrize("damping", ["bj", "zero"])
@pytest.mark.parametrize(
    "periodic",
    [(True, True, True), (True, True, False), (False, False, False)],
    ids=["periodic-3d", "slab-2d", "isolated-0d"],
)
def test_vdw_d3_periodicities_forces_stress(
    damping: Literal["bj", "zero"],
    periodic: tuple[bool, bool, bool],
    get_test_pseudo: Callable[..., str],
) -> None:
    """Verify D3 EvdW, forces, and stress (incl. dE/dCN) via finite differences."""
    H_upf = get_test_pseudo("H")
    O_upf = get_test_pseudo("O")
    sys = System(
        lattice=dict(
            system=dict(name="orthorhombic", a=11.0, b=12.0, c=13.0),
            periodic=list(periodic),
            compute_stress=True,
        ),
        ions=dict(
            pseudopotentials=[H_upf, O_upf],
            fractional=False,
            coordinates=[
                ["H", 0.0, -1.45, 1.13],
                ["H", 0.0, +1.45, 1.13],
                ["O", 0.1, 0.2, -0.1],
            ],
            vdw=dict(d3=dict(damping=damping, r_cut=40.0, r_cut_cn=25.0)),
        ),
        electrons=dict(
            basis=dict(ke_cutoff=5.0),
            fillings=dict(smearing=None),
        ),
    )
    assert sys.ions.vdw.enabled
    assert isinstance(sys.ions.vdw.model, D3)
    E0 = float(sys.energy["EvdW"])
    assert E0 < 0.0

    # Isolated H2O has strong CN variation around equilibrium bonds; check against direct formula:
    if periodic == (False, False, False):
        d3 = sys.ions.vdw.model
        cn = d3._compute_cn(sys)
        assert float(cn.max()) > 0.5  # ensures non-trivial CN sensitivity is exercised
        L, _ = d3._compute_cn_weights(sys.ions.types, cn)
        C6_ij, _ = d3._contract_c6(sys.ions.types, L, L)
        pos_cart = sys.ions.positions @ sys.lattice.Rbasis.T
        sqrtQ = d3.sqrtQ_types[sys.ions.types]
        xc_p = D3.get_xc_params("gga-pbe", damping)
        E_ref = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                r_ij = (pos_cart[i] - pos_cart[j]).norm()
                ratio = 3.0 * sqrtQ[i] * sqrtQ[j]
                R0_ij = (
                    ratio.sqrt()
                    if damping == "bj"
                    else d3.R0_pair_types[sys.ions.types[i], sys.ions.types[j]]
                )
                v6, _, v8, _ = d3._pair_terms(r_ij, R0_ij, xc_p.p1, xc_p.p2)
                E_ref -= float(C6_ij[i, j] * (xc_p.s6 * v6 + xc_p.s8 * ratio * v8))
        assert np.isclose(E0, E_ref, rtol=1e-12, atol=1e-14)

    # Check forces and stress directly on vdw(sys) via 2nd-order central differences:
    lattice = sys.lattice
    ions = sys.ions
    pos0 = ions.positions.clone()
    Rbasis0 = lattice.Rbasis.clone()

    ions.positions.requires_grad_(True)
    ions.positions.grad = torch.zeros_like(ions.positions)
    lattice.requires_grad_(True, clear=True)
    ions.vdw(sys)
    f0 = -ions.positions.grad.detach() @ lattice.invRbasis
    stress0 = lattice.grad.detach().clone()
    ions.positions.requires_grad_(False)
    lattice.requires_grad_(False)

    torch.manual_seed(0)
    dr = torch.randn_like(ions.positions)
    dx = dr @ lattice.invRbasis.T
    delta = 1e-4

    def eval_vdw() -> float:
        return float(ions.vdw(sys))

    ions.positions.copy_(pos0 + delta * dx)
    Ep = eval_vdw()
    ions.positions.copy_(pos0 - delta * dx)
    Em = eval_vdw()
    ions.positions.copy_(pos0)
    dE_force_analytic = -float((f0 * dr).sum())
    assert np.isclose(dE_force_analytic, (Ep - Em) / (2 * delta), rtol=1e-6, atol=1e-10)

    if any(periodic):
        strain = torch.randn((3, 3), dtype=torch.double, device=rc.device)
        strain = 0.5 * (strain + strain.T)
        if periodic == (True, True, False):
            strain[2, :2] = 0.0
            strain[:2, 2] = 0.0
        dRbasis = strain @ Rbasis0
        lattice.update(Rbasis0 + delta * dRbasis, report_change=False)
        Ep_lat = eval_vdw()
        lattice.update(Rbasis0 - delta * dRbasis, report_change=False)
        Em_lat = eval_vdw()
        lattice.update(Rbasis0, report_change=False)
        dE_stress_analytic = float((stress0 * strain).sum())
        assert np.isclose(
            dE_stress_analytic, (Ep_lat - Em_lat) / (2 * delta), rtol=1e-4, atol=1e-9
        )


def test_vdw_d3_fluid_isolated_and_checkpoint(
    get_test_pseudo: Callable[..., str], mpi_tmp_path: Path
) -> None:
    """Verify fluid-mode isolation and checkpoint roundtrip for D3."""
    Si_upf = get_test_pseudo("Si")
    cp_path = str(mpi_tmp_path / "vdw_d3.h5")

    common_kwargs = dict(
        lattice=dict(system=dict(name="cubic", a=14.0), periodic=[False, False, False]),
        electrons=dict(basis=dict(ke_cutoff=5.0), fillings=dict(smearing=None)),
    )
    ions_kwargs = dict(
        pseudopotentials=Si_upf,
        fractional=False,
        coordinates=[["Si", 0.0, 0.0, 0.0], ["Si", 4.5, 0.0, 0.0]],
        vdw=dict(
            d3=dict(damping="bj", s8=0.9, a1=0.45, a2=4.5, r_cut=60.0, r_cut_cn=30.0)
        ),
    )

    sys_fluid = System(
        **common_kwargs,
        ions=ions_kwargs,
        fluid=dict(solvent="H2O", linear=dict(GLSSA13={})),
    )
    assert sys_fluid.coulomb.fluid_mode

    sys = System(**common_kwargs, ions=ions_kwargs, checkpoint_out=cp_path)
    assert np.isclose(
        float(sys_fluid.energy["EvdW"]), float(sys.energy["EvdW"]), rtol=1e-12
    )
    sys.electrons.update(sys)
    with Checkpoint(cp_path, writable=True, rotate=False) as cp:
        sys.save_checkpoint(CheckpointPath(cp), CheckpointContext("end"))
    if rc.n_procs > 1:
        rc.comm.Barrier()

    sys_reloaded = System(checkpoint=cp_path)
    assert sys_reloaded.ions.vdw.enabled
    assert isinstance(sys_reloaded.ions.vdw.model, D3)
    assert sys_reloaded.ions.vdw.model.damping == "bj"
    assert sys_reloaded.ions.vdw.model.s8 == 0.9
    assert sys_reloaded.ions.vdw.model.a1 == 0.45
    assert sys_reloaded.ions.vdw.model.a2 == 4.5
    assert sys_reloaded.ions.vdw.model.r_cut == 60.0
    assert sys_reloaded.ions.vdw.model.r_cut_cn == 30.0
    assert np.isclose(
        float(sys_reloaded.energy["EvdW"]), float(sys.energy["EvdW"]), rtol=1e-12
    )
