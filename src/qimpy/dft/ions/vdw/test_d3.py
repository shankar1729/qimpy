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
        1.0, 0.78981345, 0.49484001, 5.73083694
    )
    assert D3.get_xc_params("hyb-hse06", "bj") == D3.XCParams(
        1.0, 2.3100, 0.3830, 5.6850
    )
    assert D3.get_xc_params("hyb-gga-xc-b3lyp", "zero") == D3.XCParams(
        1.0, 1.703, 1.261, 1.0
    )
    assert D3.get_xc_params("lda-pz", "zero") == D3.XCParams(1.0, -1.957, 0.999, 0.697)

    # LibXC BHandHLYP is BHLYP, PBEh is PBE0; BHandH (LDA exchange) and LC-BOP have no D3 fit:
    assert D3.get_xc_params("hyb-gga-xc-bhandhlyp", "bj") == D3.XCParams(
        1.0, 1.0354, 0.2793, 4.9615
    )
    assert D3.get_xc_params("hyb-gga-xc-pbeh", "bj") == D3.get_xc_params(
        "hyb-pbe0", "bj"
    )
    assert D3.get_xc_params("hyb-gga-xc-pbeh", "zero") == D3.XCParams(
        1.0, 0.928, 1.287, 1.0
    )
    for name in ("hyb-gga-xc-bhandh", "hyb-gga-xc-lc-bop"):
        with pytest.raises(InvalidInputException):
            D3.get_xc_params(name, "bj")

    # Split exchange + correlation LibXC pairs (both matched stems and BOP):
    bop_bj = D3.XCParams(1.0, 3.2950, 0.4870, 3.5043)
    assert D3.get_xc_params("gga-x-b88 gga-c-op_b88", "bj") == bop_bj
    assert D3.get_xc_params("gga-c-op-b88 gga-x-b88", "bj") == bop_bj
    assert D3.get_xc_params("hyb-gga-x-n12-sx gga-c-n12-sx", "bj") == D3.XCParams(
        1.0, 2.4900, 0.3283, 5.7898
    )
    for invalid in (
        "gga-c-pbe",
        "gga-x-b88 gga-c-lyp",
        "gga-x-pbe gga-x-rpbe",
        "gga-x-b88*0.5 gga-c-op_b88*0.5",
    ):
        with pytest.raises(InvalidInputException):
            D3.get_xc_params(invalid, "bj")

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

    sys = System(**common_kwargs, ions=ions_kwargs, checkpoint=cp_path)
    assert np.isclose(
        float(sys_fluid.energy["EvdW"]), float(sys.energy["EvdW"]), rtol=1e-12
    )
    sys.electrons.update(sys)
    with Checkpoint(cp_path, writable=True, rotate=False) as cp:
        sys.save_checkpoint(CheckpointPath(cp), CheckpointContext("end"))
    if rc.n_procs > 1:
        rc.comm.Barrier()

    sys_reloaded = System(checkpoint_in=cp_path)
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


@pytest.mark.importorskip("tad_dftd3", "tad_mctc")
def test_vdw_d3_tad_dftd3_tables() -> None:
    """Verify D3 elemental/XC parameter tables against tad-dftd3."""
    td3 = pytest.importorskip("tad_dftd3")
    tad_mctc = pytest.importorskip("tad_mctc")
    from qimpy.dft.ions.vdw._d3 import _get_xc_table, _load_d3_data

    qdata = _load_d3_data()
    r4r2_ref = td3.data.R4R2(dtype=torch.double)[1:95]
    cov_ref = tad_mctc.data.radii.COV_D3(dtype=torch.double)[1:95]
    assert np.allclose(qdata["sqrtQ"], r4r2_ref.numpy(), rtol=0.0, atol=1e-6)
    assert np.allclose(qdata["k2Rcov"], cov_ref.numpy(), rtol=0.0, atol=1e-6)

    ref = td3.reference.Reference(dtype=torch.double)
    for z1 in range(1, 88):
        sel1 = np.where(qdata["cn_Z"] == z1)[0]
        cn_t1 = ref.cn[z1][ref.cn[z1] >= 0].numpy()
        assert np.allclose(
            np.sort(qdata["cn_ref"][sel1]), np.sort(cn_t1), rtol=0.0, atol=1e-12
        )
        for z2 in range(z1, 87):
            sel2 = np.where(qdata["cn_Z"] == z2)[0]
            i1, i2 = np.meshgrid(sel1, sel2, indexing="ij")
            lo, hi = np.minimum(i1, i2), np.maximum(i1, i2)
            c6_q = qdata["c6_coeff"][(hi * (hi + 1)) // 2 + lo]
            c6_t = ref.c6[z1, z2, : len(sel1), : len(sel2)].numpy()
            assert np.allclose(
                np.sort(c6_q.ravel()), np.sort(c6_t.ravel()), rtol=0.0, atol=1e-12
            )

    for mode in ("bj", "zero"):
        table = _get_xc_table(mode)
        for name, vals in table.items():
            try:
                tp = td3.param.get_functional_params(
                    name.replace("_", ""), mode, dtype=torch.double
                )
            except (KeyError, ValueError):
                continue
            ref_vals = (
                (float(tp["s6"]), float(tp["s8"]), float(tp["a1"]), float(tp["a2"]))
                if mode == "bj"
                else (
                    float(tp["s6"]),
                    float(tp["s8"]),
                    float(tp["rs6"]),
                    float(tp["rs8"]),
                )
            )
            assert np.allclose(vals, ref_vals, rtol=0.0, atol=1e-12)


@pytest.mark.importorskip("tad_dftd3")
@pytest.mark.parametrize(
    ("qimpy_xc", "tad_xc", "damping"),
    [
        ("gga-pbe", "pbe", "bj"),
        ("mgga-r2scan", "r2scan", "bj"),
        ("hyb-hse06", "hse06", "bj"),
        ("hyb-gga-xc-b3lyp", "b3lyp", "bj"),
        ("gga-pbe", "pbe", "zero"),
    ],
)
def test_vdw_d3_tad_dftd3_parity(
    qimpy_xc: str,
    tad_xc: str,
    damping: Literal["bj", "zero"],
    get_test_pseudo: Callable[..., str],
) -> None:
    """Verify 2-body D3 energies and forces against tad-dftd3."""
    td3 = pytest.importorskip("tad_dftd3")

    coords = [
        ["Ag", 2.8, -1.6, 0.4],
        ["H", 0.0, -1.43, 0.99],
        ["H", 0.0, 1.43, 0.99],
        ["O", 0.0, 0.0, -0.12],
        ["Si", -2.9, 1.1, -0.7],
        ["Si", -3.4, -2.5, 1.8],
    ]
    z_map = {"Ag": 47, "H": 1, "O": 8, "Si": 14}
    sys = System(
        lattice=dict(system=dict(name="cubic", a=24.0), periodic=[False, False, False]),
        ions=dict(
            pseudopotentials=[get_test_pseudo(s) for s in ("Ag", "H", "O", "Si")],
            fractional=False,
            coordinates=coords,
            vdw=dict(d3=dict(damping=damping)),
        ),
        electrons=dict(
            xc=dict(functional=qimpy_xc),
            basis=dict(ke_cutoff=2.0),
            fillings=dict(smearing=None),
        ),
    )
    ions = sys.ions
    ions.positions.requires_grad_(True)
    ions.positions.grad = torch.zeros_like(ions.positions)
    E_qimpy = float(ions.vdw(sys))
    F_qimpy = (-ions.positions.grad.detach() @ sys.lattice.invRbasis).cpu()
    ions.positions.requires_grad_(False)

    numbers = torch.tensor([z_map[c[0]] for c in coords], dtype=torch.long)
    pos = torch.tensor([c[1:] for c in coords], dtype=torch.double, requires_grad=True)
    param = td3.param.get_functional_params(tad_xc, damping, dtype=torch.double)
    param["s9"] = torch.tensor(0.0, dtype=torch.double)
    cutoff = td3.Cutoff(cn=50.0, disp2=200.0, disp3=40.0, dtype=torch.double)

    d3_kwargs: dict[str, object] = {}
    if damping == "zero":
        assert isinstance(ions.vdw.model, D3)
        R0_mat = ions.vdw.model.R0_pair_types[
            ions.types[:, None], ions.types[None, :]
        ].cpu()

        def _zero_damping(
            order: int,
            distances: torch.Tensor,
            _qq: torch.Tensor,
            p: dict[str, torch.Tensor],
        ) -> torch.Tensor:
            alp_n = p["alp"] if order == 6 else p["alp"] + 2.0
            rs_n = p["rs6"] if order == 6 else p["rs8"]
            return 1.0 / (
                distances.pow(order)
                + 6.0 * (rs_n * R0_mat).pow(alp_n) / distances.pow(alp_n - order)
            )

        d3_kwargs["damping_function"] = _zero_damping

    E_tad = td3.dftd3(numbers, pos, param, cutoff=cutoff, **d3_kwargs).sum()
    (grad_tad,) = torch.autograd.grad(E_tad, pos)
    F_tad = (-grad_tad).detach()

    assert np.isclose(E_qimpy, float(E_tad.detach()), rtol=1e-7, atol=1e-9)
    assert torch.allclose(F_qimpy, F_tad, rtol=1e-7, atol=1e-9)
