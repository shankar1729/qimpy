from __future__ import annotations
from collections.abc import Callable

import numpy as np
import pytest
import torch

from qimpy import dft, rc
from qimpy.dft.electrons._scf import Variable
from qimpy.grid import FieldH, Grid
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries


@pytest.mark.mpi_skip
def test_scf_variable_ops() -> None:
    """Verify Optimizable vector-space operations on SCF Variable."""
    lattice = Lattice(system=dict(name="cubic", a=8.0))
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice),
        shape=(6, 6, 6),
        group=None,
    )
    n1 = FieldH(
        grid, data=torch.ones((1, 6, 6, 4), dtype=torch.cdouble, device=rc.device)
    )
    n2 = 2.0 * n1
    t1 = 3.0 * n1
    t2 = 0.5 * n1
    m1 = [torch.tensor([[[[1.0 + 0.5j]]]], device=rc.device)]
    m2 = [torch.tensor([[[[2.0 - 1.0j]]]], device=rc.device)]

    v1 = Variable(n=n1.clone(), tau=t1.clone(), rho_atom=[m1[0].clone()])
    v2 = Variable(n=n2.clone(), tau=t2.clone(), rho_atom=[m2[0].clone()])
    v_sum = 2.0 * v1 - 0.5 * v2
    assert torch.allclose(v_sum.n.data, (2.0 * n1 - 0.5 * n2).data)
    assert v_sum.tau is not None
    assert torch.allclose(v_sum.tau.data, (2.0 * t1 - 0.5 * t2).data)
    assert v_sum.rho_atom is not None
    assert torch.allclose(v_sum.rho_atom[0], 2.0 * m1[0] - 0.5 * m2[0])

    expected_dot = (
        n1.vdot(n2) + t1.vdot(t2) + torch.vdot(m1[0].flatten(), m2[0].flatten()).real
    )
    assert torch.allclose(v1.vdot(v2), expected_dot)

    v_ip = Variable(n=n1.clone())
    v_ip += Variable(n=n2.clone())
    v_ip *= 3.0
    v_ip -= Variable(n=n1.clone())
    assert v_ip.tau is None and v_ip.rho_atom is None
    assert torch.allclose(v_ip.n.data, (3.0 * (n1 + n2) - n1).data)


def _make_scf_system(
    upf_file: str,
    *,
    functional: str = "gga-pbe",
    plus_U: dict[str, float] | None = None,
    mix_density: bool = True,
    scale_kinetic: float = 0.0,
    scale_atomic: float = 0.0,
    spin_polarized: bool = False,
) -> dft.System:
    positions = [[0.0, 0.0, -0.2], [0.0, 0.0, 0.2]]
    coords = (
        [["Si", *p, {"M": 1.0}] for p in positions]
        if spin_polarized
        else [["Si", *p] for p in positions]
    )
    fillings_cfg: dict = dict(n_bands=10, smearing="Gauss", sigma=0.02)
    if spin_polarized:
        fillings_cfg["M"] = 2.0
    return dft.System(
        lattice=dict(system=dict(name="hexagonal", a=8.0, c=10.0)),
        ions=dict(pseudopotentials=upf_file, coordinates=coords),
        electrons=dict(
            k_mesh=dict(size=(1, 1, 1)),
            basis=dict(ke_cutoff=5.0),
            spin_polarized=spin_polarized,
            fillings=fillings_cfg,
            xc=dict(functional=functional, plus_U=plus_U),
            scf=dict(
                energy_threshold=1e-8,
                residual_threshold=1e-7,
                mix_density=mix_density,
                scale_kinetic=scale_kinetic,
                scale_atomic=scale_atomic,
            ),
        ),
    )


@pytest.mark.mpi_skip
@pytest.mark.parametrize("mix_density", [True, False])
def test_scf_kinetic_mixing(
    get_test_pseudo: Callable[..., str], mix_density: bool
) -> None:
    """Verify meta-GGA SCF convergence with and without kinetic mixing."""
    upf_file = get_test_pseudo("Si", relativistic=False, ultrasoft=False)
    energies = []
    for scale_kinetic in (0.5, 0.0):
        system = _make_scf_system(
            upf_file,
            functional="mgga-tpss",
            mix_density=mix_density,
            scale_kinetic=scale_kinetic,
        )
        system.electrons.run(system)
        var = system.electrons.scf.variable
        assert (var.tau is not None) == bool(scale_kinetic)
        assert var.rho_atom is None
        energies.append(float(system.energy))
    assert np.isclose(energies[0], energies[1], rtol=1e-7, atol=1e-7)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("mix_density", [True, False])
def test_scf_atomic_mixing(
    get_test_pseudo: Callable[..., str], mix_density: bool
) -> None:
    """Verify DFT+U SCF convergence with and without atomic matrix mixing."""
    upf_file = get_test_pseudo("Si", relativistic=False, ultrasoft=True)
    energies = []
    for scale_atomic in (0.5, 0.0):
        system = _make_scf_system(
            upf_file,
            plus_U={"Si s": 0.1, "Si p": 0.2},
            mix_density=mix_density,
            scale_atomic=scale_atomic,
            spin_polarized=True,
        )
        system.electrons.run(system)
        var = system.electrons.scf.variable
        assert var.tau is None
        assert (var.rho_atom is not None) == bool(scale_atomic)
        energies.append(float(system.energy))
    assert np.isclose(energies[0], energies[1], rtol=1e-7, atol=1e-7)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("mix_density", [True, False])
def test_scf_unconverged_consistent(
    get_test_pseudo: Callable[..., str], mix_density: bool
) -> None:
    """Verify unconverged SCF does not overwrite variable/energy after final cycle."""
    upf_file = get_test_pseudo("Si", relativistic=False, ultrasoft=True)
    system = _make_scf_system(upf_file, mix_density=mix_density)
    system.electrons.scf.n_iterations = 2
    system.electrons.scf.energy_threshold = 1e-16
    system.electrons.scf.residual_threshold = 1e-16
    system.electrons.run(system)

    E_after_scf = float(system.energy)
    n_tilde_grad_before = system.electrons.n_tilde.grad.data.clone()
    # Recomputing potential and energy from final state should match:
    system.electrons.update_potential(system)
    assert np.isclose(float(system.energy), E_after_scf, rtol=0.0, atol=1e-14)
    assert torch.allclose(system.electrons.n_tilde.grad.data, n_tilde_grad_before)
    system.electrons.update(system)
    assert np.isclose(float(system.energy), E_after_scf, rtol=0.0, atol=1e-9)
