"""Tests for individual fluid cavity variants, validation, and custom variants."""

from __future__ import annotations
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from qimpy import Energy, rc
from qimpy.grid import FieldR
from qimpy.grid.coulomb import Coulomb
from qimpy.io import (
    Checkpoint,
    CheckpointContext,
    CheckpointPath,
    InvalidInputException,
    Unit,
)
from . import CavityFields, Fluid, Linear, Nonlinear, SaLSA
from ._solvent_properties import (
    DEFAULT_TEMPERATURE,
    ION_PROPERTIES,
    FluidIon,
    resolve_ions,
)
from .conftest import (
    IONS_1M_NACL,
    IONS_MIX,
    N_ION_1M,
    MockIons,
    MockPS,
    make_gaussian_field,
    make_solute_fields,
    make_test_grid,
)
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
    grid = make_test_grid((12, 12, 12))
    variant = variant_cls(solvent="H2O", **variant_kwargs)
    n = make_gaussian_field(grid)
    w = make_gaussian_field(grid, peak=1.0, width=1.8).data[0]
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
        FieldR(grid, data=make_gaussian_field(grid, peak=1e-5, width=2.0).data[0])
        if need_sigma
        else make_gaussian_field(grid, peak=1e-3, width=2.0)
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
    elif isinstance(variant, (GLSSA13, CANON)):
        assert "Acavity" in energy0
    elif isinstance(variant, (CANDLE, SGA13)):
        assert ("Acavity" in energy0) and ("Adisp" in energy0)
    elif isinstance(variant, SCCS):
        assert torch.all(shape_data[n.data[0] <= variant.rho_min] == 1.0)
        assert torch.all(shape_data[n.data[0] >= variant.rho_max] == 0.0)
        assert ("Acavity" in energy0) == bool(variant.cavity_tension)
        assert ("Apressure" in energy0) == bool(variant.cavity_pressure)

    x0 = sigma if need_sigma else n
    assert x0 is not None
    E_zero = eval_fn(x0, need_grad=True)
    assert np.isfinite(E_zero)
    dE_analytic = (x0.grad ^ dn).item()
    delta = 1e-6
    dE_fd = (eval_fn(x0 + delta * dn) - eval_fn(x0 - delta * dn)) / (2.0 * delta)
    assert np.isclose(dE_analytic, dE_fd, rtol=1e-5, atol=1e-10)


def test_fluid_null_and_validation() -> None:
    """Verify `Null` default, explicit parameters without solvent, and validation."""
    grid = make_test_grid((8, 8, 8))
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
            cls()
        with pytest.raises(InvalidInputException):
            cls(solvent="DMF")

    for sol in ("H2O", "CHCl3", "CCl4", "CH3CN"):
        assert SGA13(solvent=sol).vdw_scale > 0.0
        salsa_sol = SaLSA(grid=grid, coulomb=coulomb, solvent=sol)
        assert (salsa_sol.vdw_scale > 0.0) and (salsa_sol.screening_length is None)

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
    for bad_sga in (
        dict(nc=0.0),
        dict(sigma=0.0),
        dict(R_es=0.0),
        dict(R_vdw=1.0),
        dict(vdw_scale=-0.1),
    ):
        with pytest.raises(InvalidInputException):
            SGA13(solvent="H2O", **bad_sga)

    with pytest.raises(InvalidInputException):
        CANON(solvent="CH3CN")
    for bad_canon in (dict(eta_w_diel=0.0), dict(R_vdw=0.4), dict(ion_spacing=-0.1)):
        with pytest.raises(InvalidInputException):
            CANON(solvent="H2O", **bad_canon)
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
    for bad_ss in (
        dict(sigma=0.0),
        dict(cavity_scale=0.0),
        dict(ion_spacing=-0.1),
        dict(radii={"H": -1.0}),
    ):
        with pytest.raises(InvalidInputException):
            SoftSphere(solvent="H2O", **bad_ss)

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
        SS17(solvent="CH3CN")
    with pytest.raises(InvalidInputException):
        GLSSA13(solvent="CCl4", linear=False)

    with pytest.raises(InvalidInputException):
        CANDLE()
    assert CANDLE(solvent="CH3CN").p_cavity == -31.0

    # Non-periodic fluid must fail if embed=False is explicitly forced:
    grid_iso = make_test_grid((8, 8, 8), periodic=(False, False, False))
    coulomb_no_embed = Coulomb(grid=grid_iso, embed=False)
    with pytest.raises(InvalidInputException):
        Fluid(grid=grid_iso, coulomb=coulomb_no_embed, solvent="H2O", linear={})
    with pytest.raises(InvalidInputException):
        Fluid(grid=grid_iso, coulomb=coulomb_no_embed, solvent="H2O", nonlinear={})
    with pytest.raises(InvalidInputException):
        Coulomb(grid=grid_iso, embed=True, embed_scale=1)

    # Concentration units, ion presets, and derived Debye length:
    assert np.isclose(float(Unit.parse("1.0 M")), N_ION_1M)
    assert np.isclose(float(Unit.parse("1.0 mol/L")), N_ION_1M)
    resolved_override = resolve_ions(
        {
            "Na+": dict(
                concentration=Unit.parse("1.0 M"), Rhs=Unit.parse("1.2 Angstrom")
            ),
            "Cl-": Unit.parse("1.0 mol/L"),
        }
    )
    assert resolved_override == [
        FluidIon("Na+", N_ION_1M, +1.0, 1.2 * Unit.MAP["Angstrom"]),
        FluidIon("Cl-", N_ION_1M, -1.0, ION_PROPERTIES["Cl-"].Rhs),
    ]
    assert resolve_ions({"Na+": 0.0, "Cl-": 0.0}) == []

    f_screened = Fluid(
        grid=grid, coulomb=coulomb, solvent="H2O", ions=IONS_1M_NACL, linear={}
    )
    assert f_screened.model.screening_length is not None
    expected_lambda = np.sqrt(78.4 * DEFAULT_TEMPERATURE / (8.0 * np.pi * N_ION_1M))
    assert np.isclose(f_screened.model.screening_length, expected_lambda, rtol=1e-12)

    gl_nl = GLSSA13(solvent="H2O", linear=False)
    assert gl_nl.nc == GLSSA13_NONLINEAR_PARAMS["H2O"].nc
    assert gl_nl.cavity_tension == GLSSA13_NONLINEAR_PARAMS["H2O"].cavity_tension
    with pytest.raises(InvalidInputException):
        Nonlinear(grid=grid, coulomb=coulomb)
    with pytest.raises(InvalidInputException):
        Nonlinear(grid=grid, coulomb=coulomb, solvent="H2O", p_mol=0.0)
    with pytest.raises(InvalidInputException):
        Nonlinear(grid=grid, coulomb=coulomb, solvent="H2O", p_mol=5.0)
    with pytest.raises(InvalidInputException):
        Nonlinear(
            grid=grid,
            coulomb=coulomb,
            solvent="H2O",
            ions={"Na+": 100.0 * N_ION_1M, "Cl-": 100.0 * N_ION_1M},
        )
    with pytest.raises(InvalidInputException):
        Nonlinear(
            grid=grid,
            coulomb=coulomb,
            solvent="H2O",
            ions={
                "Na+": 2.0 * N_ION_1M,
                "X2-": dict(concentration=N_ION_1M, Z=-2.0, Rhs=3.0),
            },
        )
    with pytest.raises(InvalidInputException):
        Nonlinear(grid=grid, coulomb=coulomb, solvent="H2O", ions=IONS_MIX)
    with pytest.raises(InvalidInputException):
        resolve_ions({"Na+": N_ION_1M, "Cl-": 0.5 * N_ION_1M})
    with pytest.raises(InvalidInputException):
        resolve_ions({"Na+": -N_ION_1M, "Cl-": -N_ION_1M})
    with pytest.raises(InvalidInputException):
        resolve_ions({"Mg2+": N_ION_1M, "Cl-": 2.0 * N_ION_1M})
    with pytest.raises(InvalidInputException):
        resolve_ions({"ZeroZ": dict(concentration=N_ION_1M, Z=0.0, Rhs=1.0)})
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
    f_small = make_gaussian_field(grid_iso, peak=0.3, width=1.2)[0]
    g_large = make_gaussian_field(embedder.grid_large, peak=0.7, width=1.5)[0]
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
    grid = make_test_grid(shape=(16, 16, 16), periodic=periodic)
    coulomb = Coulomb(grid=grid, **coulomb_kwargs)
    model_kwargs: dict[str, Any] = dict(
        ions=IONS_1M_NACL,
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
    ions = MockIons(
        n_ions=3,
        positions=pos0.clone(),
        symbols=["O", "H"],
        pseudopotentials=[MockPS(8), MockPS(1)],
        slices=[slice(0, 1), slice(1, 3)],
    )
    n, rho_tilde, _, _ = make_solute_fields(grid)
    rho_tilde = rho_tilde + ~(make_gaussian_field(grid, peak=0.12, width=0.75)[0])

    def eval_energy(pos: torch.Tensor, *, need_grad: bool = False) -> float:
        ions.positions = pos.detach().clone()
        ions.positions.requires_grad_(need_grad)
        if need_grad:
            ions.positions.grad = torch.zeros_like(ions.positions)
        fluid.update(n, rho_tilde, phi_o_offset=0.1, ions=ions)  # type: ignore[arg-type]
        return float(fluid.model.energy)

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

    grid = make_test_grid((12, 12, 12))
    coulomb = Coulomb(grid=grid)
    variant = _CustomSigmoidVariant(n0=1e-2, gamma=5e-4)
    model_kwargs: dict[str, Any] = dict(custom=variant, ions=IONS_1M_NACL)
    if model_key == "linear":
        model_kwargs["threshold"] = 1e-12
    else:
        model_kwargs.update(energy_threshold=1e-13, grad_threshold=1e-7)

    fluid = Fluid(
        grid=grid, coulomb=coulomb, solvent="H2O", **{model_key: model_kwargs}
    )
    assert fluid.model.variant is variant
    assert "variant" not in fluid.model.child_names

    n, rho_tilde, dn, drho_tilde = make_solute_fields(grid)
    rho_tilde = rho_tilde + ~(make_gaussian_field(grid, peak=0.06, width=0.9)[0])
    n.requires_grad_(True, clear=True)
    rho_tilde.requires_grad_(True, clear=True)
    fluid.update(n, rho_tilde, phi_o_offset=0.1)
    dE_analytic = ((n.grad ^ dn) + (rho_tilde.grad ^ drho_tilde)).item()

    delta = 1e-6
    n.requires_grad_(False)
    rho_tilde.requires_grad_(False)
    fluid.update(n + delta * dn, rho_tilde + delta * drho_tilde, phi_o_offset=0.1)
    e_p = float(fluid.model.energy)
    fluid.update(n - delta * dn, rho_tilde - delta * drho_tilde, phi_o_offset=0.1)
    e_m = float(fluid.model.energy)
    dE_fd = (e_p - e_m) / (2.0 * delta)
    assert np.isclose(dE_analytic, dE_fd, rtol=1e-4, atol=1e-9)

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
