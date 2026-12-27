from __future__ import annotations
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from qimpy import rc
from qimpy.dft import System
from qimpy.dft.ions.vdw import D2
from qimpy.io import (
    Checkpoint,
    CheckpointContext,
    CheckpointPath,
    InvalidInputException,
)


def test_d2_pair_potential_and_params() -> None:
    """Verify Grimme D2 pair potential, derivative, regularization, and lookups."""
    p_si = D2.get_params(14)
    p_o = D2.get_params(8)
    C6 = np.sqrt(p_si.C6 * p_o.C6)
    R0 = p_si.R0 + p_o.R0

    r = torch.tensor(
        [0.0, 0.2 * R0, 0.29 * R0, 0.5 * R0, 1.0 * R0, 2.5 * R0],
        dtype=torch.double,
        device=rc.device,
    )
    v, dv_dr = D2.pair_potential(r, C6, R0)

    # Plateau region must have constant v and zero derivative:
    assert torch.allclose(v[:3], v[0], atol=1e-15)
    assert torch.allclose(
        dv_dr[:3], torch.zeros(3, dtype=torch.double, device=rc.device)
    )

    # Derivative must match 2nd-order central difference outside plateau:
    delta = 1e-6
    r_test = r[3:]
    v_p, _ = D2.pair_potential(r_test + delta, C6, R0)
    v_m, _ = D2.pair_potential(r_test - delta, C6, R0)
    assert torch.allclose(dv_dr[3:], (v_p - v_m) / (2 * delta), rtol=1e-7, atol=1e-12)

    # Unit particle (R0 == 0) reduces to pure C6 / r^6:
    p_unit = D2.get_params(-1)
    assert p_unit.R0 == 0.0
    v_u, dv_u = D2.pair_potential(r_test, p_unit.C6, p_unit.R0)
    assert torch.allclose(v_u, p_unit.C6 / r_test.pow(6), rtol=1e-12)
    assert torch.allclose(dv_u, -6.0 * p_unit.C6 / r_test.pow(7), rtol=1e-12)

    # Scale factor defaults and errors:
    assert D2.get_scale_factor("gga-pbe") == 0.75
    assert D2.get_scale_factor("mgga-tpss") == 1.0
    assert D2.get_scale_factor("hyb-gga-xc-b3lyp") == 1.05
    assert D2.get_scale_factor("mgga-r2scan", s6=0.8) == 0.8
    with pytest.raises(InvalidInputException):
        D2.get_scale_factor("mgga-r2scan")


@pytest.mark.parametrize(
    "periodic",
    [(True, True, True), (True, True, False), (False, False, False)],
    ids=["periodic-3d", "slab-2d", "isolated-0d"],
)
def test_vdw_d2_periodicities_forces_stress(
    periodic: tuple[bool, bool, bool],
    get_test_pseudo: Callable[..., str],
) -> None:
    """Verify EvdW, forces, and stress against finite differences across periodicities."""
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
            vdw=dict(d2=dict(r_cut=40.0)),
        ),
        electrons=dict(
            basis=dict(ke_cutoff=5.0),
            fillings=dict(smearing=None),
        ),
    )
    assert sys.ions.vdw.enabled
    assert "EvdW" in sys.energy
    E0 = float(sys.energy["EvdW"])
    assert E0 < 0.0

    # Isolated case must match analytic pairwise dimer/trimer sum directly:
    if periodic == (False, False, False):
        pos_cart = sys.ions.positions @ sys.lattice.Rbasis.T
        assert isinstance(sys.ions.vdw.model, D2)
        c6_i = sys.ions.vdw.model.C6_types[sys.ions.types]
        r0_i = sys.ions.vdw.model.R0_types[sys.ions.types]
        E_ref = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                r_ij = (pos_cart[i] - pos_cart[j]).norm()
                v_ij, _ = D2.pair_potential(
                    r_ij, (c6_i[i] * c6_i[j]).sqrt(), r0_i[i] + r0_i[j]
                )
                E_ref += -0.75 * float(v_ij)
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
    dr = torch.randn_like(ions.positions)  # Cartesian perturbation (~1 bohr)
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
        if periodic == (True, True, False):  # keep z perpendicular to periodic xy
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


def test_vdw_d2_fluid_isolated_and_checkpoint(
    get_test_pseudo: Callable[..., str], mpi_tmp_path: Path
) -> None:
    """Verify overrides, fluid-mode non-periodic isolation, and checkpoint roundtrip."""
    Si_upf = get_test_pseudo("Si")
    cp_path = str(mpi_tmp_path / "vdw_d2.h5")

    common_kwargs = dict(
        lattice=dict(system=dict(name="cubic", a=14.0), periodic=[False, False, False]),
        electrons=dict(basis=dict(ke_cutoff=5.0), fillings=dict(smearing=None)),
    )
    ions_kwargs = dict(
        pseudopotentials=Si_upf,
        fractional=False,
        coordinates=[["Si", 0.0, 0.0, 0.0], ["Si", 4.5, 0.0, 0.0]],
        vdw=dict(
            d2=dict(
                s6=0.9,
                r_cut=60.0,
                overrides={"Si": {"C6": 200.0, "R0": 3.5}},
            )
        ),
    )

    # Non-periodic fluid calculation must still exclude periodic images from EvdW:
    sys_fluid = System(
        **common_kwargs,
        ions=ions_kwargs,
        fluid=dict(solvent="H2O", linear=dict(GLSSA13={})),
    )
    assert sys_fluid.coulomb.fluid_mode
    v_dimer, _ = D2.pair_potential(
        torch.tensor(4.5, dtype=torch.double, device=rc.device), 200.0, 7.0
    )
    assert np.isclose(
        float(sys_fluid.energy["EvdW"]), -0.9 * float(v_dimer), rtol=1e-12
    )

    # Checkpoint save & full System reload without explicit ions/vdw kwargs:
    sys = System(**common_kwargs, ions=ions_kwargs, checkpoint_out=cp_path)
    sys.electrons.update(sys)
    with Checkpoint(cp_path, writable=True, rotate=False) as cp:
        sys.save_checkpoint(CheckpointPath(cp), CheckpointContext("end"))
    if rc.n_procs > 1:
        rc.comm.Barrier()

    sys_reloaded = System(checkpoint=cp_path)
    assert sys_reloaded.ions.vdw.enabled
    assert isinstance(sys_reloaded.ions.vdw.model, D2)
    assert sys_reloaded.ions.vdw.model.s6 == 0.9
    assert sys_reloaded.ions.vdw.model.r_cut == 60.0
    assert sys_reloaded.ions.vdw.model.overrides == {"Si": D2.Params(200.0, 3.5)}
    assert np.isclose(
        float(sys_reloaded.energy["EvdW"]), float(sys.energy["EvdW"]), rtol=1e-12
    )
