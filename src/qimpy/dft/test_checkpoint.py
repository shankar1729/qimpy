from __future__ import annotations
from collections.abc import Callable
import logging
from pathlib import Path

import numpy as np
import pytest
import torch

from qimpy import dft, io, log, rc
from qimpy.io import Checkpoint


def test_checkpoint_save_validation(make_dft_system: Callable[..., dft.System]) -> None:
    """Verify eager validation of root stages/groups and child variables/-var."""
    # Disallowed `save` on attrs-only child:
    with pytest.raises(TypeError, match="unexpected keyword argument 'save'"):
        make_dft_system(
            "Fd3m_diamond",
            k_size=(2, 1, 1),
            ke_cutoff=5.0,
            davidson={"save": {"end": ["x"]}},
        )

    # Unknown stage at root:
    with pytest.raises(ValueError, match="Unknown checkpoint save stage"):
        make_dft_system(
            "Fd3m_diamond", k_size=(2, 1, 1), ke_cutoff=5.0, save={"bogus": ["state"]}
        )

    # Unknown group / variable name at root (variable names only belong on leaves):
    with pytest.raises(ValueError, match="Unknown checkpoint save group"):
        make_dft_system(
            "Fd3m_diamond", k_size=(2, 1, 1), ke_cutoff=5.0, save={"end": ["C"]}
        )

    # Unknown variable at child:
    with pytest.raises(ValueError, match="Unknown or inactive save variable"):
        make_dft_system(
            "Fd3m_diamond",
            k_size=(2, 1, 1),
            ke_cutoff=5.0,
            electrons_save={"end": ["not_var"]},
        )

    # Inactive meta-GGA variable on PBE:
    with pytest.raises(ValueError, match="Unknown or inactive save variable"):
        make_dft_system(
            "Fd3m_diamond",
            k_size=(2, 1, 1),
            ke_cutoff=5.0,
            electrons_save={"end": ["tau"]},
        )

    # Conflicting add and negation:
    with pytest.raises(ValueError, match="Conflicting add and remove"):
        make_dft_system(
            "Fd3m_diamond",
            k_size=(2, 1, 1),
            ke_cutoff=5.0,
            electrons_save={"end": ["C", "-C"]},
        )

    # Unknown stage in checkpoint filename dict:
    sys_base = make_dft_system("Fd3m_diamond", k_size=(2, 1, 1), ke_cutoff=5.0)
    with pytest.raises(ValueError, match="Unknown checkpoint stage"):
        dft.System(
            lattice=sys_base.lattice,
            ions=sys_base.ions,
            electrons=sys_base.electrons,
            checkpoint={"bogus": "out.h5"},
        )


def test_checkpoint_groups_plus_u_and_logging(
    make_dft_system: Callable[..., dft.System],
    mpi_tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify `save` groups, PlusU rho/U_rho split, `-var`, and quiet attr logging."""
    cp_full = str(mpi_tmp_path / "full.h5")
    cp_pot = str(mpi_tmp_path / "pot_only.h5")
    cp_no_c = str(mpi_tmp_path / "no_c.h5")

    plus_U = {"Si s": 0.15}
    scf_cfg = dict(n_iterations=8, energy_threshold=1e-7)

    # 1. Default save={geometry: [minimal], end: [state, density, potential]} + PlusU:
    sys_full = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 1, 1),
        ke_cutoff=5.0,
        compute_stress=True,
        plus_U=plus_U,
        scf=scf_cfg,
    )
    sys_full.checkpoint = cp_full
    caplog.set_level(logging.INFO, logger=log.name)
    caplog.clear()
    sys_full.run()
    log_text = caplog.text
    assert "/electrons <- eig, C, n, V_ks" in log_text
    assert "/electrons/xc/plus_U <- rho, U_rho" in log_text
    # Attrs must not appear in save_checkpoint log lines:
    assert "ke_cutoff" not in log_text

    with Checkpoint(cp_full) as cp:
        assert "checkpoint" in cp.attrs
        assert "save" in cp.attrs
        for name in ("positions", "types", "symbols", "forces"):
            assert name in cp["ions"]
        assert "stress" in cp["lattice"]
        for name in ("n", "V_ks", "eig", "C"):
            assert name in cp["electrons"]
        assert "f" in cp["electrons/fillings"]
        assert "rho" in cp["electrons/xc/plus_U"]
        assert "U_rho" in cp["electrons/xc/plus_U"]

    # Reload full checkpoint without repeating kwargs (PlusU rho & U_rho restored):
    sys_reload = dft.System(checkpoint_in=cp_full)
    assert sys_reload.electrons.xc.plus_U is not None
    assert sys_reload.electrons.xc.plus_U.terms[0].rho_atom is not None
    assert sys_full.electrons.xc.plus_U is not None
    assert sys_full.electrons.xc.plus_U.terms[0].rho_atom is not None
    assert torch.allclose(
        sys_reload.electrons.xc.plus_U.terms[0].rho_atom,
        sys_full.electrons.xc.plus_U.terms[0].rho_atom,
        atol=1e-12,
    )
    assert torch.allclose(
        sys_reload.electrons.xc.plus_U.U_rho[0],
        sys_full.electrons.xc.plus_U.U_rho[0],
        atol=1e-12,
    )

    # 2. `-C` suppresses only C while keeping eig, n, V_ks, f, U_rho:
    sys_noc = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 1, 1),
        ke_cutoff=5.0,
        plus_U=plus_U,
        scf=scf_cfg,
        electrons_save={"end": ["-C"]},
    )
    sys_noc.checkpoint = cp_no_c
    sys_noc.run()
    with Checkpoint(cp_no_c) as cp:
        assert "C" not in cp["electrons"]
        for name in ("n", "V_ks", "eig"):
            assert name in cp["electrons"]
        assert "f" in cp["electrons/fillings"]

    # 3. `save={end: [potential]}` writes V_ks + U_rho + Ions metadata, skipping n/C/eig/rho,
    #    and still works cleanly as fixed_H reference!
    sys_pot = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 1, 1),
        ke_cutoff=5.0,
        plus_U=plus_U,
        scf=scf_cfg,
        save={"geometry": ["minimal"], "end": ["potential"]},
    )
    sys_pot.checkpoint = cp_pot
    sys_pot.run()
    with Checkpoint(cp_pot) as cp:
        assert "positions" in cp["ions"]  # always-saved metadata
        assert "forces" not in cp["ions"]
        assert "V_ks" in cp["electrons"]
        assert "n" not in cp["electrons"]
        assert "C" not in cp["electrons"]
        assert "eig" not in cp["electrons"]
        assert "f" not in cp["electrons/fillings"]
        assert "U_rho" in cp["electrons/xc/plus_U"]
        assert "rho" not in cp["electrons/xc/plus_U"]

    # Verify decoupled Density._load_checkpoint loads V_ks without n:
    sys_bs = make_dft_system(
        "Fd3m_diamond",
        ke_cutoff=5.0,
        plus_U=plus_U,
        fixed_H=cp_pot,
        k_path=dict(dk=0.5, points=[[0.0, 0.0, 0.0, "G"], [0.5, 0.0, 0.0, "X"]]),
    )
    sys_bs.run()
    assert np.isfinite(float(sys_bs.energy))

    # 4. Meta-GGA `potential`-only checkpoint (V_ks + V_tau without n/tau) & Fillings `-f`:
    cp_mgga_pot = str(mpi_tmp_path / "mgga_pot_only.h5")
    sys_mgga = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 1, 1),
        ke_cutoff=5.0,
        functional="mgga-tpss",
        scf=scf_cfg,
        save={"geometry": ["minimal"], "end": ["potential"]},
    )
    sys_mgga.checkpoint = cp_mgga_pot
    sys_mgga.run()
    with Checkpoint(cp_mgga_pot) as cp:
        assert "V_ks" in cp["electrons"]
        assert "V_tau" in cp["electrons"]
        assert "n" not in cp["electrons"]
        assert "tau" not in cp["electrons"]
    sys_mgga_bs = make_dft_system(
        "Fd3m_diamond",
        ke_cutoff=5.0,
        functional="mgga-tpss",
        fixed_H=cp_mgga_pot,
        k_path=dict(dk=0.5, points=[[0.0, 0.0, 0.0, "G"], [0.5, 0.0, 0.0, "X"]]),
    )
    sys_mgga_bs.run()
    assert np.isfinite(float(sys_mgga_bs.energy))

    # Fillings `-f` negation:
    cp_no_f = str(mpi_tmp_path / "no_f.h5")
    sys_no_f = dft.System(
        lattice=dict(Rbasis=sys_mgga.lattice.Rbasis.cpu()),
        ions=dict(
            pseudopotentials=sys_mgga.ions.pseudopotential_filenames[0],
            coordinates=[["Si", *pos.tolist()] for pos in sys_mgga.ions.positions],
        ),
        electrons=dict(
            k_mesh=dict(size=(2, 1, 1)),
            basis=dict(ke_cutoff=5.0),
            fillings=dict(save={"end": ["-f"]}),
            scf=dict(n_iterations=4, energy_threshold=1e-7),
        ),
        checkpoint=cp_no_f,
    )
    sys_no_f.run()
    with Checkpoint(cp_no_f) as cp:
        assert "f" not in cp["electrons/fillings"]


def test_checkpoint_stages_templates_and_restart_isolation(
    make_dft_system: Callable[..., dft.System], mpi_tmp_path: Path
) -> None:
    """Verify per-stage templates, no auto-loading, `.h5` restart, and `checkpoint-in`."""
    geom_tmpl = str(mpi_tmp_path / "geom_{:04d}.h5")
    end_file = str(mpi_tmp_path / "final.h5")
    override_file = str(mpi_tmp_path / "override.h5")

    ref = make_dft_system("Fd3m_diamond", delta=0.02, k_size=(2, 1, 1), ke_cutoff=5.0)
    upf_file = ref.ions.pseudopotential_filenames[0]
    coords = [
        [sym, *pos.tolist()] for sym, pos in zip(["Si", "Si"], ref.ions.positions)
    ]
    base = dict(
        lattice=dict(Rbasis=ref.lattice.Rbasis.cpu(), compute_stress=True),
        ions=dict(pseudopotentials=upf_file, coordinates=coords),
        electrons=dict(
            k_mesh=dict(size=(2, 1, 1)),
            basis=dict(ke_cutoff=5.0),
            scf=dict(n_iterations=6, energy_threshold=1e-7),
        ),
        geometry=dict(
            relax=dict(n_iterations=1, fmax_threshold=1e-6, energy_threshold=1e-10)
        ),
    )

    sys0 = dft.System(
        **base,
        checkpoint={"geometry": geom_tmpl, "end": end_file},
    )
    sys0.run()
    if rc.n_procs > 1:
        rc.comm.Barrier()

    # Verify geometry iteration checkpoints use `minimal` (no C/n/V_ks) and end uses `state+density+potential`:
    with Checkpoint(geom_tmpl.format(0)) as cp:
        assert "positions" in cp["ions"]
        assert "forces" in cp["ions"]
        assert "energy" in cp["geometry/action/history"]
        assert "C" not in cp["electrons"]
        assert "n" not in cp["electrons"]
        assert "V_ks" not in cp["electrons"]
    assert Path(geom_tmpl.format(1)).exists()

    with Checkpoint(end_file) as cp:
        assert "C" in cp["electrons"]
        assert "n" in cp["electrons"]
        assert "V_ks" in cp["electrons"]
        end_mtime_ns = Path(end_file).stat().st_mtime_ns

    # Starting from scratch with same `checkpoint` does NOT auto-load `end_file`:
    fresh_check = dft.System(
        **{
            **base,
            "electrons": {**base["electrons"], "lcao": False},
        },
        checkpoint=end_file,
    )
    assert fresh_check.electrons._n_bands_done == 0

    # Pure continuation from `end_file`: restores `checkpoint` mapping and `save`:
    cont_sys = dft.System(checkpoint_in=end_file)
    assert cont_sys.checkpoint == {"geometry": geom_tmpl, "end": end_file}
    assert cont_sys.save == dft.System.DEFAULT_SAVE
    assert cont_sys.electrons._n_bands_done > 0

    # Override continuation with `checkpoint-in` + different `checkpoint` leaves `end_file` untouched:
    override_sys = dft.System(
        checkpoint=override_file,
        checkpoint_in=end_file,
        geometry=dict(relax=dict(n_iterations=2)),
    )
    override_sys.run()
    assert Path(override_file).exists()
    assert Path(end_file).stat().st_mtime_ns == end_mtime_ns

    # Same continuation using CLI --override parsing on .h5 checkpoint:
    cli_override_file = str(mpi_tmp_path / "cli_override.h5")
    cli_input = io.yaml.load_cli_input(
        end_file,
        [f"checkpoint={cli_override_file}", "geometry.relax.n-iterations=2"],
    )
    cli_sys = dft.System(**cli_input)
    cli_sys.run()
    assert Path(cli_override_file).exists()
    assert cli_sys.geometry.action.n_iterations == 2


def test_dynamics_checkpoint_attrs_roundtrip(
    make_dft_system: Callable[..., dft.System], mpi_tmp_path: Path
) -> None:
    """Verify `Dynamics` and `NoseHoover` attrs and velocities round-trip from `.h5`."""
    md_file = str(mpi_tmp_path / "md.h5")
    ref = make_dft_system("Fd3m_diamond", k_size=(2, 1, 1), ke_cutoff=5.0)
    upf_file = ref.ions.pseudopotential_filenames[0]
    coords = [
        [sym, *pos.tolist()] for sym, pos in zip(["Si", "Si"], ref.ions.positions)
    ]
    sys0 = dft.System(
        lattice=dict(
            Rbasis=ref.lattice.Rbasis.cpu(), compute_stress=True, movable=True
        ),
        ions=dict(pseudopotentials=upf_file, coordinates=coords),
        electrons=dict(
            k_mesh=dict(size=(2, 1, 1)),
            basis=dict(ke_cutoff=5.0),
            scf=dict(n_iterations=6, energy_threshold=1e-7),
        ),
        geometry=dict(
            dynamics=dict(
                dt=40.0,
                n_steps=1,
                seed=7,
                T0=300.0 * 3.16681e-6,
                P0=0.0,
                t_damp_T=400.0,
                t_damp_P=800.0,
                thermostat="nose-hoover",
            )
        ),
        checkpoint=md_file,
    )
    sys0.run()
    if rc.n_procs > 1:
        rc.comm.Barrier()

    # Pure restart from md.h5 without specifying any System kwargs:
    sys1 = dft.System(checkpoint_in=md_file)
    dyn0 = sys0.geometry.action
    dyn1 = sys1.geometry.action
    assert type(dyn1) is type(dyn0)
    assert dyn1.dt == pytest.approx(dyn0.dt)
    assert dyn1.n_steps == dyn0.n_steps
    assert dyn1.seed == dyn0.seed
    assert dyn1.i_iter_start == 1
    assert torch.allclose(sys1.ions.velocities, sys0.ions.velocities, atol=1e-12)
    assert torch.allclose(
        sys1.lattice.strain_rate, sys0.lattice.strain_rate, atol=1e-12
    )


@pytest.mark.mpi
def test_grid_change_resamples_density_and_potential(
    make_dft_system: Callable[..., dft.System], mpi_tmp_path: Path
) -> None:
    """Verify derived vs explicit Grid attrs and Fourier resampling of Density fields."""
    cp_derived = str(mpi_tmp_path / "mgga_derived.h5")
    cp_explicit = str(mpi_tmp_path / "pbe_explicit.h5")

    # 1. Run meta-GGA with derived grid (n, tau, V_ks, V_tau):
    sys0 = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 1, 1),
        ke_cutoff=5.0,
        functional="mgga-tpss",
        scf=dict(n_iterations=6, energy_threshold=1e-7),
    )
    sys0.checkpoint = cp_derived
    sys0.run()
    shape0 = sys0.grid.shape
    n0_int = float(sys0.electrons.density.n_tilde.integral().item())

    # Pure restart preserves derived grid shape & ke_cutoff cleanly:
    sys_same = dft.System(checkpoint_in=cp_derived)
    assert sys_same.grid.shape == shape0
    assert sys_same.grid.ke_cutoff == pytest.approx(sys0.grid.ke_cutoff)

    # Restarting with higher grid.ke_cutoff recomputes shape and resamples all fields:
    sys_up = dft.System(checkpoint_in=cp_derived, grid=dict(ke_cutoff=80.0))
    assert sys_up.grid.ke_cutoff == pytest.approx(80.0)
    assert tuple(sys_up.grid.shape) != tuple(shape0)
    assert all(s_up >= s_0 for s_up, s_0 in zip(sys_up.grid.shape, shape0))
    assert float(sys_up.electrons.density.n_tilde.integral().item()) == pytest.approx(
        n0_int, abs=1e-10
    )
    assert sys_up.electrons.density.n_tilde.grad is not None
    assert sys_up.electrons.density.tau_tilde.grad is not None
    # Verify temporary source grid was cached and reused once across the 4 mGGA fields:
    assert len(sys_up.grid._resample_grids) == 1
    assert shape0 in sys_up.grid._resample_grids

    # 2. Explicit grid.shape is preserved on pure restart:
    explicit_shape = tuple(s + 4 for s in shape0)
    upf_file = sys0.ions.pseudopotential_filenames[0]
    coords = [
        [sym, *pos.tolist()] for sym, pos in zip(["Si", "Si"], sys0.ions.positions)
    ]
    sys_exp = dft.System(
        lattice=dict(Rbasis=sys0.lattice.Rbasis.cpu()),
        ions=dict(pseudopotentials=upf_file, coordinates=coords),
        electrons=dict(
            k_mesh=dict(size=(2, 1, 1)),
            basis=dict(ke_cutoff=5.0),
            scf=dict(n_iterations=2, energy_threshold=1e-5),
        ),
        grid=dict(shape=explicit_shape),
        checkpoint=cp_explicit,
    )
    sys_exp.run()
    sys_exp_reload = dft.System(checkpoint_in=cp_explicit)
    assert sys_exp_reload.grid.shape == explicit_shape


@pytest.mark.mpi
def test_restart_parameter_changes(
    make_dft_system: Callable[..., dft.System], mpi_tmp_path: Path
) -> None:
    """Verify lattice/symmetry/k-mesh/basis/real-wf transfers and LCAO fallback."""
    cp_base = str(mpi_tmp_path / "restart_base.h5")
    cp_unfold = str(mpi_tmp_path / "restart_unfold.h5")
    cp_real = str(mpi_tmp_path / "restart_real.h5")

    # 1. Converged baseline with symmetries and (2, 2, 2) k-mesh:
    sys0 = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 2, 2),
        ke_cutoff=4.5,
        scf=dict(n_iterations=8, energy_threshold=1e-7),
    )
    sys0.checkpoint = cp_base
    sys0.run()
    n_bands0 = sys0.electrons.fillings.n_bands
    nk_red = sys0.electrons.kpoints.k.shape[0]
    upf_file = sys0.ions.pseudopotential_filenames[0]

    # 2. Cutoff upsample + lattice vector scaling on restart (leave cp_base intact):
    sys_scaled = dft.System(
        checkpoint=None,
        checkpoint_in=cp_base,
        lattice=dict(Rbasis=sys0.lattice.Rbasis.cpu() * 1.04),
        electrons=dict(basis=dict(ke_cutoff=7.0), scf=dict(n_iterations=3)),
    )
    assert sys_scaled.lattice.changed_from_checkpoint
    assert sys_scaled.electrons.basis.changed_from_checkpoint
    assert sys_scaled.electrons._n_bands_done == n_bands0
    assert not np.isnan(sys_scaled.electrons.deig_max)
    sys_scaled.run()

    # 3. Symmetry loss (unfold k-mesh and C) followed by symmetry gain:
    sys_unfold = dft.System(
        checkpoint=cp_unfold,
        checkpoint_in=cp_base,
        symmetries=dict(override="identity"),
        electrons=dict(scf=dict(n_iterations=2, energy_threshold=1e-7)),
    )
    assert sys_unfold.symmetries.changed_from_checkpoint
    assert sys_unfold.electrons.kpoints.changed_from_checkpoint
    assert sys_unfold.electrons.basis.changed_from_checkpoint
    assert sys_unfold.electrons.kpoints.k.shape[0] > nk_red
    assert sys_unfold.electrons._k_matched
    assert sys_unfold.electrons._n_bands_done == n_bands0
    sys_unfold.run()
    assert float(sys_unfold.energy) == pytest.approx(float(sys0.energy), abs=1e-4)

    sys_refold = dft.System(
        checkpoint=None,
        checkpoint_in=cp_unfold,
        symmetries=dict(override=None),
        electrons=dict(scf=dict(n_iterations=2)),
    )
    assert sys_refold.symmetries.changed_from_checkpoint
    assert sys_refold.electrons.kpoints.changed_from_checkpoint
    assert sys_refold.electrons.kpoints.k.shape[0] == nk_red
    assert sys_refold.electrons._k_matched
    assert sys_refold.electrons._n_bands_done == n_bands0
    sys_refold.run()

    # 4. Real -> complex wavefunction toggle at Gamma:
    sys_real = make_dft_system(
        "Fd3m_diamond",
        k_size=(1, 1, 1),
        ke_cutoff=4.5,
        real_wavefunctions=True,
        scf=dict(n_iterations=6, energy_threshold=1e-6),
    )
    sys_real.checkpoint = cp_real
    sys_real.run()
    sys_cplx = dft.System(
        checkpoint=None,
        checkpoint_in=cp_real,
        electrons=dict(basis=dict(real_wavefunctions=False), scf=dict(n_iterations=2)),
    )
    assert sys_cplx.electrons.basis.changed_from_checkpoint
    assert not sys_cplx.electrons.basis.real_wavefunctions
    assert sys_cplx.electrons._n_bands_done == sys_real.electrons.fillings.n_bands
    sys_cplx.run()

    # 5. Incompatible k-mesh falls back cleanly to LCAO while keeping density:
    sys_incompat = dft.System(
        checkpoint=None,
        checkpoint_in=cp_base,
        ions=dict(pseudopotentials=upf_file),
        electrons=dict(
            k_mesh=dict(size=(3, 3, 3)),
            basis=dict(ke_cutoff=4.5),
            scf=dict(n_iterations=2),
        ),
    )
    assert not sys_incompat.electrons._k_matched
    assert np.isnan(sys_incompat.electrons.deig_max)
    assert sys_incompat.electrons._n_bands_done == 0
    sys_incompat.run()
    assert (
        sys_incompat.electrons._n_bands_done == sys_incompat.electrons.fillings.n_bands
    )


@pytest.mark.mpi
def test_relax_basis_reset(
    make_dft_system: Callable[..., dft.System],
    mpi_tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify variable-cell Relax basis resets, zero-strain end checkpoint, and disposal."""
    ref = make_dft_system("Fd3m_diamond", k_size=(2, 1, 1), ke_cutoff=5.0)
    upf_file = ref.ions.pseudopotential_filenames[0]
    coords = [
        [sym, *pos.tolist()] for sym, pos in zip(["Si", "Si"], ref.ions.positions)
    ]

    def _make_var_cell(
        *,
        scale: float = 1.08,
        n_iterations: int = 4,
        strain_reset_threshold: float = 0.015,
        checkpoint=None,
    ) -> dft.System:
        return dft.System(
            lattice=dict(Rbasis=ref.lattice.Rbasis.cpu() * scale, movable=True),
            ions=dict(pseudopotentials=upf_file, coordinates=coords),
            electrons=dict(
                k_mesh=dict(size=(2, 1, 1)),
                basis=dict(ke_cutoff=5.0),
                scf=dict(n_iterations=8, energy_threshold=1e-7),
            ),
            geometry=dict(
                relax=dict(
                    n_iterations=n_iterations,
                    fmax_threshold=1e-4,
                    stress_threshold=1e-5,
                    strain_reset_threshold=strain_reset_threshold,
                )
            ),
            checkpoint=checkpoint,
        )

    # 1. Finite strain_reset_threshold requires a non-null checkpoint:
    sys_no_cp = _make_var_cell(checkpoint=None)
    with pytest.raises(ValueError, match="non-null checkpoint"):
        sys_no_cp.run()

    # 2. Mid-run strain reset + geometry/end checkpoint + System disposal:
    geom_tmpl = str(mpi_tmp_path / "reset_step_{:04d}.h5")
    end_file = str(mpi_tmp_path / "reset_end.h5")
    sys0 = _make_var_cell(
        scale=1.08,
        n_iterations=5,
        strain_reset_threshold=0.002,
        checkpoint={"geometry": geom_tmpl, "end": end_file},
    )
    R0 = sys0.lattice.Rbasis.clone()
    with caplog.at_level(logging.INFO, logger="qimpy"):
        sys_final = sys0.run()
    assert sys_final is not sys0
    with pytest.raises(AttributeError):
        _ = sys0.energy
    assert not torch.allclose(sys_final.lattice.Rbasis, R0, atol=1e-3)
    assert sys_final.geometry.action._strain_norm <= 1e-12
    assert list(mpi_tmp_path.glob(".qimpy_basis_reset_*")) == []
    if rc.is_head:
        assert "Resetting plane-wave basis at Relax step" in caplog.text

    with Checkpoint(end_file) as cp:
        assert "C" in cp["electrons"]
        assert "n" in cp["electrons"]
        energies = cp["geometry/action/history/energy"][...]
        assert energies.shape[0] >= 2
        assert np.all(np.isfinite(energies))
        R_saved = torch.as_tensor(cp["lattice"].attrs["Rbasis"], dtype=torch.double)
        assert torch.allclose(R_saved, sys_final.lattice.Rbasis.cpu(), atol=1e-12)
        assert float(
            cp["geometry/action"].attrs["strain_reset_threshold"]
        ) == pytest.approx(0.002)

    # 3. Unconverged iteration limit still ends with a zero-strain single-point pass:
    end_lim = str(mpi_tmp_path / "reset_lim_end.h5")
    sys_lim0 = _make_var_cell(
        scale=1.08,
        n_iterations=1,
        strain_reset_threshold=0.5,
        checkpoint=end_lim,
    )
    sys_lim_final = sys_lim0.run()
    assert sys_lim_final is not sys_lim0
    with pytest.raises(AttributeError):
        _ = sys_lim0.lattice
    assert not sys_lim_final.geometry.action.converged
    assert sys_lim_final.geometry.action._strain_norm <= 1e-12
    assert list(mpi_tmp_path.glob(".qimpy_basis_reset_*")) == []

    # 4. Geometry-only checkpoint mapping works cleanly across basis resets:
    geom_only = str(mpi_tmp_path / "geom_only_{:04d}.h5")
    sys_geom0 = _make_var_cell(
        scale=1.08,
        n_iterations=4,
        strain_reset_threshold=0.002,
        checkpoint={"geometry": geom_only},
    )
    sys_geom_final = sys_geom0.run()
    assert sys_geom_final is not sys_geom0
    assert sys_geom_final.geometry.action._strain_norm <= 1e-12
    assert Path(geom_only.format(0)).exists()
    assert list(mpi_tmp_path.glob(".qimpy_basis_reset_*")) == []
