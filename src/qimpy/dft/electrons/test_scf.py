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

    # Test linear combination (+, -, *) on mixed n, tau, and rho_atom:
    v1 = Variable(n=n1.clone(), tau=t1.clone(), rho_atom=[m1[0].clone()])
    v2 = Variable(n=n2.clone(), tau=t2.clone(), rho_atom=[m2[0].clone()])
    v_sum = 2.0 * v1 - 0.5 * v2
    assert torch.allclose(v_sum.n.data, (2.0 * n1 - 0.5 * n2).data)
    assert v_sum.tau is not None
    assert torch.allclose(v_sum.tau.data, (2.0 * t1 - 0.5 * t2).data)
    assert v_sum.rho_atom is not None
    assert torch.allclose(v_sum.rho_atom[0], 2.0 * m1[0] - 0.5 * m2[0])

    # Test inner product (vdot) and in-place operations with optional fields omitted:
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


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    "mix_density", [True, False], ids=["mix_density", "mix_potential"]
)
def test_scf_kinetic_mixing(
    make_dft_system: Callable[..., dft.System], mix_density: bool
) -> None:
    """Verify meta-GGA SCF convergence with and without kinetic mixing."""
    # Compare SCF total energy with and without kinetic density mixing:
    energies = []
    for scale_kinetic in (0.5, 0.0):
        system = make_dft_system(
            "D6h_dimer",
            a=8.0,
            c=10.0,
            ke_cutoff=5.0,
            k_size=(1, 1, 1),
            n_bands=10,
            smearing="Gauss",
            sigma=0.02,
            functional="mgga-tpss",
            scf=dict(
                energy_threshold=1e-8,
                residual_threshold=1e-7,
                mix_density=mix_density,
                scale_kinetic=scale_kinetic,
            ),
        )
        system.electrons.run(system)
        var = system.electrons.scf.variable
        assert (var.tau is not None) == bool(scale_kinetic)
        assert var.rho_atom is None
        energies.append(float(system.energy))
    assert np.isclose(energies[0], energies[1], rtol=1e-7, atol=1e-7)


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    "mix_density", [True, False], ids=["mix_density", "mix_potential"]
)
def test_scf_atomic_mixing(
    make_dft_system: Callable[..., dft.System], mix_density: bool
) -> None:
    """Verify DFT+U SCF convergence with and without atomic matrix mixing."""
    # Compare SCF total energy with and without atomic density-matrix mixing:
    energies = []
    for scale_atomic in (0.5, 0.0):
        system = make_dft_system(
            "D6h_dimer",
            a=8.0,
            c=10.0,
            ultrasoft=True,
            spin_polarized=True,
            fillings_M=2.0,
            ke_cutoff=5.0,
            k_size=(1, 1, 1),
            n_bands=10,
            smearing="Gauss",
            sigma=0.02,
            plus_U={"Si s": 0.1, "Si p": 0.2},
            scf=dict(
                energy_threshold=1e-8,
                residual_threshold=1e-7,
                mix_density=mix_density,
                scale_atomic=scale_atomic,
            ),
        )
        system.electrons.run(system)
        var = system.electrons.scf.variable
        assert var.tau is None
        assert (var.rho_atom is not None) == bool(scale_atomic)
        assert float(system.energy["U"]) > 0.0
        energies.append(float(system.energy))
    assert np.isclose(energies[0], energies[1], rtol=1e-7, atol=1e-7)


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    "mix_density", [True, False], ids=["mix_density", "mix_potential"]
)
def test_scf_unconverged_consistent(
    make_dft_system: Callable[..., dft.System], mix_density: bool
) -> None:
    """Verify unconverged SCF does not overwrite variable/energy after final cycle."""
    system = make_dft_system(
        "D6h_dimer",
        a=8.0,
        c=10.0,
        ultrasoft=True,
        ke_cutoff=5.0,
        k_size=(1, 1, 1),
        n_bands=10,
        smearing="Gauss",
        sigma=0.02,
        scf=dict(
            n_iterations=2,
            energy_threshold=1e-16,
            residual_threshold=1e-16,
            mix_density=mix_density,
        ),
    )
    # Run too few SCF iterations to converge, then snapshot energy and potential:
    system.electrons.run(system)

    E_after_scf = float(system.energy)
    n_tilde_grad_before = system.electrons.n_tilde.grad.data.clone()
    # Recomputing potential and energy from final state should match:
    system.electrons.update_potential(system)
    assert np.isclose(float(system.energy), E_after_scf, rtol=0.0, atol=1e-14)
    assert torch.allclose(system.electrons.n_tilde.grad.data, n_tilde_grad_before)
    system.electrons.update(system)
    assert np.isclose(float(system.energy), E_after_scf, rtol=0.0, atol=1e-9)
