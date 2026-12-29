from __future__ import annotations
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from qimpy import dft, rc
from qimpy.io import Checkpoint, CheckpointContext, CheckpointPath
from .conftest import (
    check_functional_grad_elec,
    check_functional_grad_geom,
    randomize_occ_state,
)

_VARIANTS = [
    "real",
    "complex",
    "polarized",
    "spinorial",
    "spinorial-rel",
    "spinorial-polarized",
    "spinorial-polarized-rel",
    "uspp",
    "spinorial-rel-uspp",
    "spinorial-polarized-rel-uspp",
]


@pytest.mark.parametrize("variant", _VARIANTS)
def test_plus_U_grad_elec(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify DFT+U energy matches 4th-order finite difference against add_hamiltonian."""
    tags = variant.split("-")
    spinorial = "spinorial" in tags
    relativistic = "rel" in tags
    system, C0, wf = _make_plus_U_state(make_dft_system, variant)
    el = system.electrons
    plus_U = el.xc.plus_U
    assert plus_U is not None

    # Check electronic FD derivatives, unoccupied invariance, MPI sync, Hermiticity:
    def eval_U(C: dft.electrons.Wavefunction, requires_grad: bool) -> torch.Tensor:
        el.C = C
        plus_U.update_density(system)
        plus_U.update_potential(system, requires_grad=requires_grad)
        return system.energy["U"]

    check_functional_grad_elec(system, plus_U, C0, wf, eval_U)

    # Check rho_atom is Hermitian and equivalent atoms satisfy symmetry invariants:
    D_s = system.symmetries.get_spherical_matrices(
        0, spinor=spinorial, relativistic=relativistic
    )
    D_p = system.symmetries.get_spherical_matrices(
        1, spinor=spinorial, relativistic=relativistic
    )
    for term, D in zip(plus_U.terms, (D_s, D_p)):
        rho = term.rho_atom
        assert rho is not None
        assert torch.allclose(rho, rho.adjoint(), atol=1e-13)
        D = D.to(rho.dtype)
        for s in range(system.symmetries.n_sym):
            mapped = D[s].adjoint() @ rho[:, system.symmetries.position_map[s]] @ D[s]
            assert torch.allclose(mapped, rho, atol=1e-12)


@pytest.mark.parametrize("variant", _VARIANTS)
def test_plus_U_grad_geom(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify fixed-wavefunction DFT+U forces and stresses match 4th-order FD."""
    system, C0, wf = _make_plus_U_state(make_dft_system, variant, compute_stress=True)
    el = system.electrons
    plus_U = el.xc.plus_U
    assert plus_U is not None

    # Check fixed-wavefunction forces and stress against 4th-order FD:
    def eval_U_geom(requires_grad: bool) -> torch.Tensor:
        plus_U._beta_version = -1
        plus_U.update_density(system)
        plus_U.update_potential(system, requires_grad=requires_grad)
        return system.energy["U"]

    def get_tr_U_rho() -> float:
        return sum(
            plus_U._w_spin * float(torch.einsum("samM, saMm ->", U_r, r).real.detach())
            for r, U_r in zip(plus_U.rho_atom, plus_U.U_rho)
        )

    check_functional_grad_geom(
        system,
        plus_U,
        C0,
        wf,
        eval_U_geom,
        get_tr_U_rho,
        stress_step=1e-4,
    )
    plus_U._beta_version = -1


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    "variant", ["complex", "spinorial-rel", "spinorial-polarized-rel"]
)
def test_plus_U_ibz_vs_full_bz(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify IBZ +U (with spatial and k-inversion symmetries) matches full BZ."""
    tags = variant.split("-")
    spinorial = "spinorial" in tags
    spin_polarized = "polarized" in tags
    relativistic = "rel" in tags
    # D3h ring lacks spatial inversion so Kmesh uses T-reversal for SpinNone/SpinOrbit:
    common = dict(
        a=9.6,
        c=11.0,
        relativistic=relativistic,
        spinorial=spinorial,
        spin_polarized=spin_polarized,
        k_size=(2, 2, 2),
        ke_cutoff=3.0,
        n_bands=30 if spinorial else 15,
        smearing="Gauss",
        sigma=0.02,
        lcao_iterations=0,
        plus_U={"Si s": 0.1, "Si p": 0.15},
    )
    sys_ibz = make_dft_system("D3h_ring", **common)
    sys_full = make_dft_system("D3h_ring", sym_override="identity", **common)
    # Converge fixed-potential eigenstates from LCAO initialization on a shared
    # atomic potential (symmetrized so coarse-grid XC aliasing matches identically):
    for sys in (sys_ibz, sys_full):
        el = sys.electrons
        el.initialize_wavefunctions(sys)
        el.n_tilde = sys.ions.get_atomic_density(
            sys.grid, el.fillings.n_electrons, el.fillings.M
        )
        el.update_potential(sys)
        el.xc.plus_U._U_rho.zero_()
    sys_full.electrons.n_tilde.grad.data.copy_(sys_ibz.electrons.n_tilde.grad.data)
    for sys in (sys_ibz, sys_full):
        el = sys.electrons
        el.diagonalize.n_iterations = 40
        el.diagonalize.eig_threshold = 1e-10
        el.diagonalize()
        el.update(sys)

    # Compare IBZ vs full-BZ +U energy and atomic density matrices:
    E_ibz = float(sys_ibz.energy["U"])
    E_full = float(sys_full.energy["U"])
    assert abs(E_ibz) > 1e-4
    assert np.isclose(E_ibz, E_full, rtol=1e-7, atol=1e-8)
    for term_ibz, term_full in zip(
        sys_ibz.electrons.xc.plus_U.terms, sys_full.electrons.xc.plus_U.terms
    ):
        assert term_ibz.rho_atom is not None and term_full.rho_atom is not None
        assert torch.allclose(term_ibz.rho_atom, term_full.rho_atom, atol=1e-7)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("variant", ["uspp", "rel-uspp"])
def test_atomic_orbitals_with_overlap(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify radial Opsi atomic orbitals match plane-wave overlap in large cell."""
    relativistic = "rel" in variant.split("-")
    system = make_dft_system(
        "Oh_atom",
        a=16.0,
        relativistic=relativistic,
        ultrasoft=True,
        spinorial=relativistic,
        k_size=(1, 1, 1),
        ke_cutoff=10.0,
        lcao_iterations=0,
    )
    basis = system.electrons.basis
    psi = system.ions.get_atomic_orbitals(basis)
    Opsi_rad = system.ions.get_atomic_orbitals(basis, with_overlap=True)
    Opsi_pw = psi.overlap()
    assert not torch.allclose(Opsi_rad.coeff, psi.coeff, atol=1e-3)
    assert torch.allclose(Opsi_rad.coeff, Opsi_pw.coeff, atol=1e-6)


def _make_plus_U_state(
    make_dft_system: Callable[..., dft.System],
    variant: str,
    *,
    compute_stress: bool = False,
) -> tuple[dft.System, dft.electrons.Wavefunction, torch.Tensor]:
    tags = variant.split("-")
    real_wfn = "real" in tags
    spinorial = "spinorial" in tags
    spin_polarized = "polarized" in tags
    relativistic = "rel" in tags
    ultrasoft = "uspp" in tags
    system = make_dft_system(
        "D3h_ring",
        a=9.6,
        c=11.0,
        relativistic=relativistic,
        ultrasoft=ultrasoft,
        spinorial=spinorial,
        spin_polarized=spin_polarized,
        compute_stress=compute_stress,
        k_size=(1, 1, 1) if real_wfn else (2, 2, 2),
        ke_cutoff=3.0,
        real_wavefunctions=real_wfn,
        n_bands=30 if spinorial else 15,
        smearing="Gauss",
        sigma=0.02,
        lcao_iterations=0,
        plus_U={"Si s": 0.1, "Si p": 0.15},
    )
    assert system.ions.has_ultrasoft == ultrasoft
    return (system, *randomize_occ_state(system.electrons))


def _save_cp(system: dft.System, cp_file: str) -> None:
    with Checkpoint(cp_file, writable=True, rotate=False) as cp:
        system.save_checkpoint(CheckpointPath(cp), CheckpointContext("end"))
    if rc.n_procs > 1:
        rc.comm.Barrier()


def test_plus_U_band_structure(
    make_dft_system: Callable[..., dft.System], mpi_tmp_path: Path
) -> None:
    """Verify fixed-H Kpath band structure with PlusU from System and checkpoint."""
    plus_U = {"Si s": 0.25, "Si p": 0.40}
    sys_scf = make_dft_system(
        "D3h_ring",
        spin_polarized=True,
        k_size=(2, 2, 2),
        ke_cutoff=4.0,
        smearing="Gauss",
        sigma=0.02,
        plus_U=plus_U,
        electrons_save=dict(end=["-C"]),
        scf=dict(
            n_iterations=35,
            energy_threshold=1e-10,
            residual_threshold=1e-9,
            eig_threshold=1e-9,
        ),
    )
    sys_scf.run()
    n_bands_scf = sys_scf.electrons.fillings.n_bands

    # Direct in-memory System fixed_H (no checkpoint I/O) and checkpoint round-trip:
    cp_file = str(mpi_tmp_path / "plus_U_scf.h5")
    _save_cp(sys_scf, cp_file)
    for fixed_ref in (sys_scf, cp_file):
        sys_bs = make_dft_system(
            "D3h_ring",
            spin_polarized=True,
            ke_cutoff=4.0,
            n_bands=n_bands_scf + 2,
            smearing="Gauss",
            sigma=0.02,
            plus_U=plus_U,
            fixed_H=fixed_ref,
            k_path=dict(dk=0.5, points=[[0.0, 0.0, 0.0, "G"], [0.5, 0.5, 0.0, "M"]]),
            davidson=dict(n_iterations=40, eig_threshold=1e-9),
        )
        sys_bs.run()
        # Check Gamma (ik=0) matches SCF eigenvalues (k-point 0 is [0,0,0] on both):
        if (
            sys_scf.electrons.kpoints.division.i_start == 0
            and sys_bs.electrons.kpoints.division.i_start == 0
        ):
            eig_gamma_scf = sys_scf.electrons.eig[:, 0, :n_bands_scf]
            eig_gamma_bs = sys_bs.electrons.eig[:, 0, :n_bands_scf]
            assert torch.allclose(eig_gamma_bs, eig_gamma_scf, atol=1e-6)
        assert np.isfinite(float(sys_bs.energy))

    # Reject checkpoint missing U_rho (local serial h5py copy on head to avoid mpio):
    cp_no_u = str(mpi_tmp_path / "plus_U_missing.h5")
    if rc.is_head:
        with h5py.File(cp_file, "r") as cp_in, h5py.File(cp_no_u, "w") as cp_out:
            for key in cp_in:
                cp_in.copy(key, cp_out)
            for k_attr, v_attr in cp_in.attrs.items():
                cp_out.attrs[k_attr] = v_attr
            del cp_out["electrons/xc/plus_U/U_rho"]
    if rc.n_procs > 1:
        rc.comm.Barrier()
    sys_bad = make_dft_system(
        "D3h_ring",
        spin_polarized=True,
        ke_cutoff=4.0,
        n_bands=n_bands_scf,
        smearing="Gauss",
        sigma=0.02,
        plus_U=plus_U,
        fixed_H=cp_no_u,
        k_path=dict(dk=0.5, points=[[0.0, 0.0, 0.0, "G"], [0.5, 0.5, 0.0, "M"]]),
    )
    with pytest.raises(ValueError, match="U_rho"):
        sys_bad.run()
