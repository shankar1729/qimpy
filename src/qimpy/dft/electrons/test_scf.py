from __future__ import annotations
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from qimpy import dft, rc
from qimpy.conftest import CrystalGeometry
from qimpy.grid import FieldH, Grid
from qimpy.io import Checkpoint, CheckpointContext, CheckpointPath
from qimpy.lattice import Kmesh, Lattice
from qimpy.symmetries import Symmetries
from qimpy.dft.electrons._scf import Variable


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
        var = system.electrons.optimize.variable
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
        var = system.electrons.optimize.variable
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


def test_fixed_h_kpoints_blocks(
    make_dft_system: Callable[..., dft.System],
    get_test_pseudo: Callable[..., str],
) -> None:
    """Verify fixed_H eigenvalue evaluation using blocks of k_points from Kmesh."""
    sys_scf = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 1, 1),
        ke_cutoff=4.0,
        scf=dict(energy_threshold=1e-9, residual_threshold=1e-8, eig_threshold=1e-8),
    )
    sys_scf.run()
    el_scf = sys_scf.electrons
    n_bands = el_scf.fillings.n_bands

    # Compare eigenvalues against standalone Kmesh evaluated in a fixed-H k_points block:
    kmesh = Kmesh(
        symmetries=sys_scf.symmetries, lattice=sys_scf.lattice, size=(2, 1, 1)
    )
    assert torch.allclose(kmesh.k, el_scf.kpoints.k)
    geom = CrystalGeometry.build("Fd3m_diamond")
    upf_file = get_test_pseudo("Si")
    sys_block = dft.System(
        lattice=dict(Rbasis=rc.to_np(sys_scf.lattice.Rbasis)),
        ions=dict(
            pseudopotentials=upf_file,
            coordinates=[["Si", *pos] for pos in geom.positions],
        ),
        electrons=dict(
            basis=dict(ke_cutoff=4.0),
            fixed_H=sys_scf,
            k_points=dict(k=kmesh.k, wk=kmesh.wk / kmesh.wk.sum()),
            davidson=dict(n_iterations=40, eig_threshold=1e-9),
        ),
    )
    sys_block.run()
    el_blk = sys_block.electrons
    if el_blk.basis.division.i_proc == 0 and el_blk.kpoints.division.n_mine:
        assert el_scf.kpoints.division.i_start == el_blk.kpoints.division.i_start
        assert torch.allclose(
            el_blk.eig[:, :, :n_bands], el_scf.eig[:, :, :n_bands], atol=1e-6
        )


def test_uspp_mgga_scf_and_fixed_h(
    make_dft_system: Callable[..., dft.System], mpi_tmp_path: Path
) -> None:
    """Verify ultrasoft meta-GGA SCF mixing consistency and fixed-H checkpoint reload."""
    energies = []
    sys_ref: dft.System | None = None
    for mix_density in (True, False):
        system = make_dft_system(
            "Fd3m_diamond",
            ultrasoft=True,
            k_size=(2, 1, 1),
            ke_cutoff=6.0,
            functional="mgga-tpss",
            electrons_save=dict(end=["-C"]),
            scf=dict(
                energy_threshold=1e-9,
                residual_threshold=1e-8,
                eig_threshold=1e-8,
                mix_density=mix_density,
            ),
        )
        system.run()
        energies.append(float(system.energy))
        sys_ref = system
    assert np.isclose(energies[0], energies[1], rtol=1e-7, atol=1e-7)
    assert sys_ref is not None

    cp_file = str(mpi_tmp_path / "uspp_mgga.h5")
    with Checkpoint(cp_file, writable=True, rotate=False) as cp:
        sys_ref.save_checkpoint(CheckpointPath(cp), CheckpointContext("end"))
    if rc.n_procs > 1:
        rc.comm.Barrier()

    n_bands = sys_ref.electrons.fillings.n_bands
    for fixed_ref in (sys_ref, cp_file):
        sys_bs = make_dft_system(
            "Fd3m_diamond",
            ultrasoft=True,
            ke_cutoff=6.0,
            n_bands=n_bands + 1,
            functional="mgga-tpss",
            fixed_H=fixed_ref,
            k_path=dict(dk=0.5, points=[[0.0, 0.0, 0.0, "G"], [0.5, 0.0, 0.0, "X"]]),
            davidson=dict(n_iterations=40, eig_threshold=1e-9),
        )
        sys_bs.run()
        if (
            sys_ref.electrons.kpoints.division.i_start == 0
            and sys_bs.electrons.kpoints.division.i_start == 0
            and sys_ref.electrons.basis.division.i_proc == 0
            and sys_bs.electrons.basis.division.i_proc == 0
        ):
            assert torch.allclose(
                sys_bs.electrons.eig[:, 0, :n_bands],
                sys_ref.electrons.eig[:, 0, :n_bands],
                atol=1e-5,
            )


@pytest.mark.mpi_skip
def test_fixed_mu_charge_step_limit(
    get_test_pseudo: Callable[..., str],
) -> None:
    """Verify fixed-mu SCF `charge_step_max` stabilizes swings to the same `Phi`."""
    geom = CrystalGeometry.build("D6h_dimer", a=8.0, c=10.0)
    upf_file = get_test_pseudo("Si")
    coords = [["Si", *pos] for pos in geom.positions]
    results = []
    for charge_step_max in (0.01, np.inf):
        system = dft.System(
            lattice=geom.lattice_kwargs,
            ions=dict(coordinates=coords, pseudopotentials=[upf_file]),
            electrons=dict(
                basis=dict(ke_cutoff=5.0),
                k_mesh=dict(size=(1, 1, 1)),
                fillings=dict(
                    n_bands=10,
                    smearing="Gauss",
                    sigma=0.02,
                    mu=-0.1,
                    mu_constrain=True,
                    charge_step_max=charge_step_max,
                ),
                scf=dict(
                    energy_threshold=1e-10,
                    residual_threshold=1e-8,
                ),
            ),
            checkpoint=None,
        )
        system.electrons.run(system)
        results.append((float(system.energy), system.electrons.fillings.n_electrons))
    assert np.isclose(results[0][0], results[1][0], rtol=1e-7, atol=1e-7)
    assert np.isclose(results[0][1], results[1][1], atol=1e-5)
