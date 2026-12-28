from __future__ import annotations
from collections.abc import Callable

import pytest
import torch

from qimpy.dft import System


def _check_central_diff(
    step_fn: Callable[[float], float],
    delta: float,
    dE_analytic: float,
    label: str,
) -> None:
    """Compare analytic directional derivative against 2nd-order central difference."""
    dE_numerical = (step_fn(delta) - step_fn(-delta)) / (2 * delta)
    dE_ratio = dE_analytic / dE_numerical
    print(f"{label}: dE_ratio: {dE_ratio:.8f}")
    assert abs(dE_ratio - 1.0) < 1e-3


@pytest.mark.parametrize(
    "system_name, check_stress, check_forces",
    [
        ("system_Si", True, False),
        ("system_Si_perturbed", True, True),
        ("system_Si_vdw", True, True),
        ("system_Si_d3", True, True),
        ("system_Si_k_parallel_only", True, False),
        ("system_Si_mgga_U", True, True),
        ("system_Si_uspp_mgga", True, True),
        ("system_Si_exx", True, True),
        ("system_Si_uspp_exx", True, True),
        ("system_H2O", False, True),
        ("system_H2O_fluid", False, True),
        ("system_H2O_isolated_fluid", False, True),
        ("system_H2O_candle", False, True),
        ("system_H2O_nonlinear", False, True),
        ("system_H2O_soft_sphere", False, True),
        ("system_H2O_canon", False, True),
        ("system_H2O_sga13", False, True),
        ("system_H2O_salsa", False, True),
    ],
    ids=[
        "Si",
        "Si_perturbed",
        "Si_vdw",
        "Si_d3",
        "Si_k_parallel_only",
        "Si_mgga_U",
        "Si_uspp_mgga",
        "Si_exx",
        "Si_uspp_exx",
        "H2O",
        "H2O_fluid",
        "H2O_isolated_fluid",
        "H2O_candle",
        "H2O_nonlinear",
        "H2O_soft_sphere",
        "H2O_canon",
        "H2O_sga13",
        "H2O_salsa",
    ],
)
def test_derivatives_grad_geom(
    system_name: str, check_stress: bool, check_forces: bool, request
) -> None:
    """Check SCF forces and stresses against 2nd-order finite differences."""
    # Relax electrons and snapshot geometry at baseline:
    system: System = request.getfixturevalue(system_name)
    lattice = system.lattice
    ions = system.ions
    # Check lattice stresses against 2nd-order central differences:
    if check_stress:
        lattice.compute_stress = True
    system.run()

    C0 = system.electrons.C.clone()
    pos0 = ions.positions.clone()
    Rbasis0 = lattice.Rbasis.clone()
    DELTA = 5.0e-4

    def eval_energy() -> float:
        system.energy.clear()
        system.ions.update(system)
        system.electrons.C = C0.orthonormalize()
        system.electrons.update(system)
        return float(system.energy)

    # Check ionic forces against 2nd-order central differences:
    if check_forces:
        torch.manual_seed(0)
        dr = (
            system.symmetries.symmetrize_forces(
                torch.randn_like(ions.positions) @ lattice.Rbasis
            )
            @ lattice.invRbasis
        )  # Cartesian displacements
        dx = dr @ lattice.invRbasis.T  # Fractional displacements

        def step_pos(scale: float) -> float:
            ions.positions.copy_(pos0 + scale * dx)
            return eval_energy()

        dE_analytic = -float((ions.forces * dr).sum())
        _check_central_diff(step_pos, DELTA, dE_analytic, f"{system_name} forces")
        # Check lattice stresses against 2nd-order central differences:
    if check_stress:
        ions.positions.copy_(pos0)

    # Check lattice stresses against 2nd-order central differences:
    if check_stress:
        assert lattice.grad is not None
        torch.manual_seed(0)
        strain = system.symmetries.symmetrize_matrix(torch.rand_like(lattice.grad))
        dRbasis = strain @ Rbasis0
        print(lattice.grad)

        def step_lat(scale: float) -> float:
            lattice.update(Rbasis0 + scale * dRbasis, report_change=False)
            system.coulomb.update_lattice_dependent()
            return eval_energy()

        dE_analytic = float((lattice.grad.detach() * strain).sum())
        _check_central_diff(step_lat, DELTA, dE_analytic, f"{system_name} stress")
