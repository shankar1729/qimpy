from __future__ import annotations
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist

from qimpy import dft, rc
from qimpy.algorithms import MinimizeState
from qimpy.conftest import CrystalGeometry
from qimpy.dft.electrons import Wavefunction
from qimpy.dft.electrons._minimize import Gradient
from qimpy.io import Checkpoint, CheckpointContext, CheckpointPath


def _make_system(
    get_test_pseudo: Callable[..., str],
    *,
    name: str = "D6h_dimer",
    a: float | None = 8.0,
    c: float | None = 10.0,
    delta: float = 0.0,
    ultrasoft: bool = False,
    k_size: tuple[int, int, int] = (1, 1, 1),
    ke_cutoff: float = 5.0,
    real_wavefunctions: bool = False,
    spin_polarized: bool = False,
    fillings: dict[str, Any] | None = None,
    functional: str | None = None,
    plus_U: dict[str, float] | None = None,
    fluid: dict[str, Any] | None = None,
    lcao: dict[str, Any] | bool | None = None,
    scf: dict[str, Any] | None = None,
    minimize: dict[str, Any] | None = None,
    converge_empty_states: bool = False,
    compute_stress: bool = False,
    periodic: tuple[bool, bool, bool] = (True, True, True),
) -> dft.System:
    """Build a compact test `System` with flexible fillings/fluid/optimizer settings."""
    geom = CrystalGeometry.build(name, a=a, c=c, delta=delta)
    upf_file = get_test_pseudo("Si", ultrasoft=ultrasoft)
    coords = [["Si", *pos] for pos in geom.positions]
    electrons_cfg: dict[str, Any] = dict(
        basis=dict(ke_cutoff=ke_cutoff, real_wavefunctions=real_wavefunctions),
        k_mesh=dict(size=k_size),
        spin_polarized=spin_polarized,
        converge_empty_states=converge_empty_states,
    )
    if fillings is not None:
        electrons_cfg["fillings"] = fillings
    if lcao is not None:
        electrons_cfg["lcao"] = lcao
    if (functional is not None) or (plus_U is not None):
        xc_cfg: dict[str, Any] = {}
        if functional is not None:
            xc_cfg["functional"] = functional
        if plus_U is not None:
            xc_cfg["plus_U"] = plus_U
        electrons_cfg["xc"] = xc_cfg
    if scf is not None:
        electrons_cfg["scf"] = scf
    if minimize is not None:
        electrons_cfg["minimize"] = minimize
    lattice_cfg = dict(geom.lattice_kwargs, periodic=list(periodic))
    if compute_stress:
        lattice_cfg["compute_stress"] = True
    return dft.System(
        lattice=lattice_cfg,
        ions=dict(pseudopotentials=upf_file, coordinates=coords),
        electrons=electrons_cfg,
        fluid=fluid,
        checkpoint=None,
    )


def _random_direction(opt, scale: float) -> Gradient:
    """Create a deterministic, MPI-synced, normalized constrained test direction."""
    el = opt.system.electrons
    torch.manual_seed(42)
    coeff = torch.randn_like(el.C.coeff)
    if el.group.size() > 1:
        dist.broadcast(torch.view_as_real(coeff), group=el.group, group_src=0)
    dC = Wavefunction(el.basis, coeff=coeff)
    dH: torch.Tensor | None = None
    if opt._need_haux:
        n_bands = el.fillings.n_bands
        nk_mine = el.C.coeff.shape[1]
        dH = torch.randn(
            (el.n_spins, nk_mine, n_bands, n_bands),
            dtype=el.C.coeff.dtype,
            device=rc.device,
        )
        if el.group.size() > 1:
            dist.broadcast(torch.view_as_real(dH), group=el.group, group_src=0)
    direction = opt.constrain(Gradient(C=dC, H_aux=dH, kpoints_group=el.kpoints.group))
    norm = float(np.sqrt(max(1e-30, opt._sync(direction.vdot(direction)).item())))
    return direction * (scale / norm)


@pytest.mark.parametrize(
    "case",
    [
        "scalar",
        "non_scalar",
        "canonical_m_constrain",
        "grand_canonical_fluid",
        "real_wf",
        "mgga_plus_u",
        "exx",
    ],
)
def test_minimize_gradients_fd(get_test_pseudo: Callable[..., str], case: str) -> None:
    """Verify variational `Minimize` gradients vs finite differences (and rotated)."""
    common: dict[str, Any] = dict(
        minimize=dict(n_iterations=5, energy_threshold=1e-9),
    )
    if case == "scalar":
        system = _make_system(
            get_test_pseudo,
            name="Fd3m_diamond",
            a=None,
            c=None,
            ultrasoft=True,
            k_size=(2, 1, 1),
            fillings=dict(smearing=False, n_bands=4),
            **common,
        )
    elif case == "non_scalar":
        system = _make_system(
            get_test_pseudo,
            ultrasoft=True,
            k_size=(2, 1, 1),
            spin_polarized=True,
            fillings=dict(smearing=False, n_bands=6, M=2.0),
            **common,
        )
    elif case == "canonical_m_constrain":
        system = _make_system(
            get_test_pseudo,
            ultrasoft=True,
            k_size=(2, 1, 1),
            spin_polarized=True,
            fillings=dict(
                smearing="Gauss", sigma=0.05, n_bands=7, M=1.5, M_constrain=True
            ),
            **common,
        )
    elif case == "grand_canonical_fluid":
        system = _make_system(
            get_test_pseudo,
            periodic=(False, False, False),
            fillings=dict(
                smearing="Fermi", sigma=0.03, mu=-0.1, mu_constrain=True, n_bands=8
            ),
            fluid=dict(solvent="H2O", linear=dict(threshold=1e-12)),
            **common,
        )
    elif case == "real_wf":
        system = _make_system(
            get_test_pseudo,
            ultrasoft=True,
            real_wavefunctions=True,
            fillings=dict(smearing="Gauss", sigma=0.03, n_bands=8),
            **common,
        )
    elif case == "mgga_plus_u":
        system = _make_system(
            get_test_pseudo,
            spin_polarized=True,
            functional="mgga-tpss",
            plus_U={"Si s": 0.25},
            fillings=dict(smearing="Gauss", sigma=0.03, n_bands=8),
            **common,
        )
    else:  # "exx"
        system = _make_system(
            get_test_pseudo,
            ultrasoft=True,
            functional="hyb-pbe0",
            fillings=dict(smearing="Gauss", sigma=0.03, n_bands=8),
            **common,
        )

    el = system.electrons
    el.initialize_wavefunctions(system)
    opt = el.optimize
    opt.update(system)

    # Set non-uniform occupations for non_scalar case before testing:
    if case == "non_scalar":
        el.fillings.f[:, :, :3] = 1.0
        el.fillings.f[:, :, 3] = 0.5
        el.fillings.f[:, :, 4:] = 0.0
        opt.update(system)

    # Check both initial point (_rot_exists=False) and after an off-origin step:
    for pre_step in (0.0, 0.04):
        if pre_step:
            opt.step(_random_direction(opt, 1.0), pre_step)
        direction = _random_direction(opt, 1.0)
        state = MinimizeState[Gradient]()
        opt.compute(state, energy_only=False)
        dE_analytic = opt._sync(state.gradient.vdot(direction)).item()

        h = 1e-4
        opt.step(direction, h)
        E_plus = opt._compute(state, energy_only=True)
        opt.step(direction, -2.0 * h)
        E_minus = opt._compute(state, energy_only=True)
        opt.step(direction, h)  # restore
        dE_fd = (E_plus - E_minus) / (2.0 * h)
        atol = 1e-7 if ("fluid" in case) else 1e-8
        assert np.isclose(dE_analytic, dE_fd, rtol=1e-5, atol=atol)


@pytest.mark.parametrize(
    "case",
    ["insulator_stress", "metal_canonical", "grand_canonical_fluid", "hybrid_plus_u"],
)
def test_minimize_matches_scf(get_test_pseudo: Callable[..., str], case: str) -> None:
    """Verify variational `Minimize` converges to the same state as `SCF`."""
    scf_cfg = dict(n_iterations=60, energy_threshold=1e-10, residual_threshold=1e-8)
    min_cfg = dict(n_iterations=100, energy_threshold=1e-10)
    results: list[tuple[float, float, float, np.ndarray]] = []

    for mode_kw in (dict(scf=scf_cfg), dict(minimize=min_cfg)):
        if case == "insulator_stress":
            system = _make_system(
                get_test_pseudo,
                name="Fd3m_diamond",
                a=None,
                c=None,
                delta=0.01,
                ultrasoft=True,
                k_size=(2, 1, 1),
                compute_stress=True,
                fillings=dict(smearing=False, n_bands=4),
                **mode_kw,
            )
        elif case == "metal_canonical":
            system = _make_system(
                get_test_pseudo,
                ultrasoft=True,
                spin_polarized=True,
                fillings=dict(
                    smearing="Gauss", sigma=0.02, n_bands=8, M=1.0, M_constrain=True
                ),
                **mode_kw,
            )
        elif case == "grand_canonical_fluid":
            system = _make_system(
                get_test_pseudo,
                periodic=(False, False, False),
                fillings=dict(
                    smearing="Fermi",
                    sigma=0.02,
                    mu=-0.12,
                    mu_constrain=True,
                    n_bands=8,
                ),
                fluid=dict(solvent="H2O", linear=dict(threshold=1e-11)),
                **mode_kw,
            )
        else:  # "hybrid_plus_u"
            system = _make_system(
                get_test_pseudo,
                spin_polarized=True,
                functional="hyb-pbe0",
                plus_U={"Si s": 0.15},
                fillings=dict(smearing="Gauss", sigma=0.02, n_bands=8, M=2.0),
                **mode_kw,
            )
        system.electrons.run(system)
        system.geometry_grad()
        forces = rc.to_np(system.ions.forces)
        results.append(
            (
                float(system.energy),
                system.electrons.fillings.n_electrons,
                system.electrons.fillings.mu,
                forces,
            )
        )

    assert np.isclose(results[0][0], results[1][0], rtol=0.0, atol=1e-7)
    assert np.isclose(results[0][1], results[1][1], rtol=0.0, atol=1e-4)
    if np.isfinite(results[0][2]) and np.isfinite(results[1][2]):
        assert np.isclose(results[0][2], results[1][2], rtol=0.0, atol=1e-4)
    assert np.allclose(results[0][3], results[1][3], atol=1e-4)


def test_minimize_lcao_off_empty_states_and_checkpoint(
    get_test_pseudo: Callable[..., str], mpi_tmp_path: Path
) -> None:
    """Verify `lcao=False`, `converge_empty_states`, and checkpoint reload."""
    min_cfg = dict(
        n_iterations=80,
        energy_threshold=1e-10,
        cg_type="polak-ribiere",
        subspace_rotation_factor=0.8,
        subspace_rotation_adjust=False,
    )
    sys_scf = _make_system(
        get_test_pseudo,
        fillings=dict(smearing="Gauss", sigma=0.02, n_bands=8),
        scf=dict(n_iterations=50, energy_threshold=1e-10, residual_threshold=1e-8),
        converge_empty_states=True,
    )
    sys_min = _make_system(
        get_test_pseudo,
        fillings=dict(smearing="Gauss", sigma=0.02, n_bands=8),
        lcao=False,
        minimize=min_cfg,
        converge_empty_states=True,
    )
    sys_scf.electrons.run(sys_scf)
    sys_min.electrons.run(sys_min)

    assert np.isclose(float(sys_scf.energy), float(sys_min.energy), atol=1e-7)
    if sys_min.electrons.kpoints.division.n_mine:
        assert torch.allclose(sys_scf.electrons.eig, sys_min.electrons.eig, atol=1e-4)

    cp_file = str(mpi_tmp_path / "min.h5")
    with Checkpoint(cp_file, writable=True, rotate=False) as cp:
        sys_min.save_checkpoint(CheckpointPath(cp), CheckpointContext("end"))
    if rc.n_procs > 1:
        rc.comm.Barrier()

    sys_reload = dft.System(checkpoint_in=cp_file)
    opt = sys_reload.electrons.optimize
    assert opt.cg_type == "polak-ribiere"
    assert np.isclose(opt.subspace_rotation_factor, 0.8)
    assert opt.subspace_rotation_adjust is False
    assert sys_reload.electrons.converge_empty_states is True
