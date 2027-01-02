"""Tests for fluid checkpoint configuration attributes and `phi` state round-trip."""

from __future__ import annotations
from pathlib import Path
from typing import Any

import pytest
import torch

from qimpy import TreeNode, rc
from qimpy.grid import FieldH, FieldR
from qimpy.grid.coulomb import Coulomb
from qimpy.io import Checkpoint, CheckpointContext, CheckpointPath, Unit
from . import Fluid, Linear, Nonlinear, SaLSA
from .conftest import (
    IONS_1M_NACL,
    N_ION_1M,
    MockIons,
    MockPS,
    make_gaussian_field,
    make_solute_fields,
    make_test_grid,
)
from .variants import GLSSA13

_CHECKPOINT_CASES: list[tuple[tuple[bool, bool, bool], dict[str, Any], bool, bool]] = [
    (
        (True, True, True),
        dict(
            solvent="H2O",
            T=310.0 * Unit.MAP["K"],
            ions={
                "Na+": N_ION_1M,
                "Cl-": {"concentration": N_ION_1M, "Rhs": 4.2},
            },
            linear=dict(threshold=1e-13, n_iterations=500, GLSSA13=dict(nc=5e-4)),
            cavity_mask=dict(
                slab=dict(axis=2, start=0.35, stop=0.65, start_ion=0.3, stop_ion=0.7)
            ),
        ),
        False,
        True,
    ),
    (
        (True, True, True),
        dict(
            solvent="H2O",
            ions=IONS_1M_NACL,
            linear=dict(
                threshold=1e-11,
                SCCS=dict(parameterization="g09beta", cavity_pressure=-1e-5),
            ),
        ),
        False,
        False,
    ),
    (
        (True, True, True),
        dict(
            solvent="H2O",
            ions=IONS_1M_NACL,
            linear=dict(threshold=1e-11, CANDLE=dict(p_cavity=20.0)),
        ),
        False,
        False,
    ),
    (
        (True, True, True),
        dict(
            solvent="H2O",
            ions=IONS_1M_NACL,
            nonlinear=dict(
                energy_threshold=1e-14,
                grad_threshold=1e-11,
                n_iterations=300,
                method="cg",
                SoftSphere=dict(ion_spacing=0.5, radii={"O": 2.9}),
            ),
        ),
        True,
        True,
    ),
    (
        (True, True, True),
        dict(
            solvent="H2O",
            ions=IONS_1M_NACL,
            nonlinear=dict(
                energy_threshold=1e-12,
                grad_threshold=1e-8,
                CANON=dict(ion_spacing=0.4, cavity_pressure=-1e-5),
            ),
        ),
        False,
        False,
    ),
    (
        (True, True, True),
        dict(
            solvent="H2O",
            ions=IONS_1M_NACL,
            nonlinear=dict(
                energy_threshold=1e-12,
                grad_threshold=1e-8,
                SGA13=dict(vdw_scale=0.5),
            ),
        ),
        False,
        False,
    ),
    (
        (True, True, True),
        dict(
            solvent="H2O",
            ions=IONS_1M_NACL,
            salsa=dict(threshold=1e-11, l_max=1, vdw_scale=0.5),
        ),
        False,
        True,
    ),
    (
        (False, False, False),
        dict(
            solvent="H2O",
            ions=IONS_1M_NACL,
            linear=dict(threshold=1e-12, SS17={}),
            cavity_mask=dict(slab=dict(axis=2, start=0.35, stop=0.65, sigma=0.6)),
        ),
        False,
        True,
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
    ("periodic", "fluid_kwargs", "use_ions", "verify_resolve"),
    _CHECKPOINT_CASES,
    ids=_CHECKPOINT_IDS,
)
def test_fluid_checkpoint_roundtrip(
    periodic: tuple[bool, bool, bool],
    fluid_kwargs: dict[str, Any],
    use_ions: bool,
    verify_resolve: bool,
    tmp_path: Path,
) -> None:
    """Verify Fluid config/parameter attrs and `phi` state save and reload cleanly."""
    grid = make_test_grid(shape=(12, 12, 12), periodic=periodic)
    coulomb = Coulomb(grid=grid)
    f0 = Fluid(grid=grid, coulomb=coulomb, **fluid_kwargs)

    n, rho_tilde, _, _ = make_solute_fields(grid)
    extra_peak = -0.04 if ("CANON" in fluid_kwargs.get("nonlinear", {})) else 0.08
    rho_tilde = rho_tilde + ~(make_gaussian_field(grid, peak=extra_peak, width=0.9)[0])
    ions = (
        MockIons(
            n_ions=1,
            positions=torch.tensor(
                [[0.48, 0.51, 0.49]], dtype=torch.double, device=rc.device
            ),
            symbols=["O"],
            pseudopotentials=[MockPS(atomic_number=8, Z_nuc=8.0, Z=6.0)],
            slices=[slice(0, 1)],
            Z=torch.tensor([8.0], dtype=torch.double, device=rc.device),
        )
        if use_ions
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
    f0.update(
        n,
        rho_tilde,
        phi_o_offset=0.1,
        ions=ions,  # type: ignore[arg-type]
        sigma=sigma,
    )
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

    if verify_resolve:
        f1.update(
            n,
            rho_tilde,
            phi_o_offset=0.1,
            ions=ions,  # type: ignore[arg-type]
            sigma=sigma,
        )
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
    grid0 = make_test_grid(shape=(12, 12, 12))
    coul0 = Coulomb(grid=grid0)
    f0 = Fluid(
        grid=grid0,
        coulomb=coul0,
        solvent="H2O",
        ions=IONS_1M_NACL,
        linear=dict(threshold=1e-10, GLSSA13=dict(nc=5e-4)),
    )
    n0, rho0, _, _ = make_solute_fields(grid0)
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

    # 1. Partial override of child parameter + grid size change resamples phi cleanly:
    grid1 = make_test_grid(shape=(16, 16, 16))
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
    assert tuple(f1.model.phi_tilde.grid.shape) == (16, 16, 16)
    assert float(f1.model.phi_tilde.o.item().real) == pytest.approx(
        float(f0.model.phi_tilde.o.item().real), abs=1e-12
    )

    # 2. Switch model on restart while preserving Fluid-level solvent/T/ions (skips phi):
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
    assert torch.all(f2.model.phi_tilde.data == 0.0)


@pytest.mark.parametrize(
    ("periodic", "fluid_kwargs", "expected_fields"),
    [
        (
            (True, True, True),
            dict(solvent="H2O", ions=IONS_1M_NACL, linear=dict(GLSSA13={})),
            ("shape", "shape_ion", "eps", "rho_bound", "rho_ion", "rho"),
        ),
        (
            (True, True, True),
            dict(
                solvent="H2O",
                ions=IONS_1M_NACL,
                nonlinear=dict(
                    GLSSA13={}, energy_threshold=1e-15, grad_threshold=1e-11
                ),
            ),
            ("shape", "shape_ion", "eps", "rho_bound", "rho_ion", "rho"),
        ),
        (
            (False, False, False),
            dict(solvent="H2O", linear=dict(GLSSA13={})),
            ("shape", "shape_ion", "eps", "rho_bound", "rho"),
        ),
        (
            (True, True, True),
            dict(solvent="H2O", salsa=dict(n_iterations=60, threshold=1e-11)),
            ("shape", "eps", "rho_bound", "rho"),
        ),
    ],
    ids=["linear-ionic", "nonlinear-ionic", "linear-embedded", "salsa"],
)
def test_fluid_diagnostic_outputs(
    periodic: tuple[bool, bool, bool],
    fluid_kwargs: dict[str, Any],
    expected_fields: tuple[str, ...],
    tmp_path: Path,
) -> None:
    """Verify opt-in fluid diagnostic outputs, enlarged embedded grid, and `-phi`."""
    grid = make_test_grid(shape=(12, 12, 12), periodic=periodic)
    embed = not all(periodic)
    coulomb = Coulomb(grid=grid, embed=embed, initialize=False)
    save_cfg = dict(end=["-phi", *expected_fields])
    f0 = Fluid(grid=grid, coulomb=coulomb, save=save_cfg, **fluid_kwargs)
    coulomb.initialize_kernels(f0.enabled)
    f0.initialize_grid()

    n, rho_tilde, _, _ = make_solute_fields(grid)
    f0.update(n, rho_tilde, phi_o_offset=0.0)

    cp_file = str(tmp_path / "fluid_diag.h5")
    if rc.n_procs > 1:
        cp_file = rc.comm.bcast(cp_file, root=0)
        rc.comm.Barrier()
    with Checkpoint(cp_file, writable=True, rotate=False) as cp:
        f0.save_checkpoint(CheckpointPath(cp), CheckpointContext("end"))
    if rc.n_procs > 1:
        rc.comm.Barrier()

    expected_shape = tuple(f0.model.grid.shape)
    if embed:
        assert expected_shape != tuple(grid.shape)
    with Checkpoint(cp_file) as cp:
        assert "phi" not in cp
        for field_name in expected_fields:
            assert field_name in cp
            assert tuple(cp[field_name].shape) == expected_shape
        shape = FieldR.read(
            f0.model.grid, CheckpointPath(cp, "shape"), allow_resample=False
        )
        assert 0.0 <= shape.data.min().item()
        assert shape.data.max().item() <= 1.0 + 1e-12
        rho_tot = FieldR.read(
            f0.model.grid, CheckpointPath(cp, "rho"), allow_resample=False
        )
        rho_bound = FieldR.read(
            f0.model.grid, CheckpointPath(cp, "rho_bound"), allow_resample=False
        )
        if "rho_ion" in expected_fields:
            rho_ion = FieldR.read(
                f0.model.grid, CheckpointPath(cp, "rho_ion"), allow_resample=False
            )
            assert torch.allclose(
                rho_tot.data, rho_bound.data + rho_ion.data, atol=1e-12
            )
        else:
            assert torch.allclose(rho_tot.data, rho_bound.data, atol=1e-12)
        if not embed:
            # Verify Poisson residual: -lap(phi)/(4pi) - (rho_solute + rho_fluid) ~ 0
            # (modulo G=0 for unscreened periodic systems and Nyquist modes when zeroed):
            Gsq = (
                f0.model.grid.get_gradient_operator("H", f0.model.zero_nyquist)
                .imag.square()
                .sum(dim=0)
            )
            rho_sol = rho_tilde.clone()
            if "rho_ion" not in expected_fields:
                assert abs(rho_bound.integral().item()) < 1e-6
                rho_sol.o = 0.0
            else:
                assert abs((rho_tilde.integral() + rho_tot.integral()).item()) < 1e-4
            res = FieldH(
                f0.model.grid,
                data=(Gsq / (4.0 * torch.pi)) * f0.model.phi_tilde.data,
            ) - (rho_sol + (~rho_tot))
            if f0.model.zero_nyquist:
                res.zero_nyquist()
            assert (~res).data.abs().max().item() < 1e-4

    # SaLSA does not expose `shape_ion` or `rho_ion`:
    if "salsa" in fluid_kwargs:
        f_bad = Fluid(
            grid=grid,
            coulomb=Coulomb(grid=grid),
            save=dict(end=["shape_ion"]),
            **fluid_kwargs,
        )
        with pytest.raises(ValueError, match="Unknown or inactive save variable"):
            f_bad.resolve_save(("end",), {"state": ("state",)}, {"end": ["state"]})


@pytest.mark.mpi
@pytest.mark.parametrize("model_key", ["linear", "nonlinear", "salsa"])
def test_fluid_phi_resampled_on_grid_change(model_key: str, tmp_path: Path) -> None:
    """Verify saved fluid potential `phi` resamples cleanly onto a different grid shape."""
    grid_src = make_test_grid(shape=(12, 12, 12))
    coul_src = Coulomb(grid=grid_src)
    kw: dict[str, Any] = {
        "linear": dict(solvent="H2O", linear=dict(GLSSA13={})),
        "nonlinear": dict(solvent="H2O", nonlinear=dict(GLSSA13={}, n_iterations=5)),
        "salsa": dict(solvent="H2O", salsa=dict(n_iterations=5)),
    }[model_key]
    f_src = Fluid(grid=grid_src, coulomb=coul_src, **kw)
    n, rho_tilde, _, _ = make_solute_fields(grid_src)
    f_src.update(n, rho_tilde, phi_o_offset=0.0)

    cp_file = str(tmp_path / f"phi_{model_key}.h5")
    if rc.n_procs > 1:
        cp_file = rc.comm.bcast(cp_file, root=0)
        rc.comm.Barrier()
    with Checkpoint(cp_file, writable=True, rotate=False) as cp:
        f_src.save_checkpoint(CheckpointPath(cp), CheckpointContext("end"))
    if rc.n_procs > 1:
        rc.comm.Barrier()

    grid_dst = make_test_grid(shape=(16, 16, 16))
    coul_dst = Coulomb(grid=grid_dst)
    with Checkpoint(cp_file) as cp:
        f_dst = Fluid(
            grid=grid_dst,
            coulomb=coul_dst,
            checkpoint_in=CheckpointPath(cp),
            **kw,
        )
    assert f_dst.model._phi_loaded
    assert tuple(f_dst.model.phi_tilde.grid.shape) == (16, 16, 16)
    assert (
        abs(
            float(f_dst.model.phi_tilde.integral().item())
            - float(f_src.model.phi_tilde.integral().item())
        )
        < 1e-10
    )
