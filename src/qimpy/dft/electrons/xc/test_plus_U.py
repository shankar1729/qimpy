from __future__ import annotations
from collections.abc import Callable

import numpy as np
import pytest
import torch

from qimpy import dft, rc
from qimpy.mpi import globalreduce


@pytest.mark.parametrize(
    "real_wfn, spinorial, spin_polarized, relativistic, ultrasoft",
    [
        (True, False, False, False, False),
        (False, False, False, False, False),
        (False, False, True, False, False),
        (False, True, False, False, False),
        (False, True, True, False, False),
        (False, True, False, True, False),
        (False, True, True, True, False),
        (False, False, False, False, True),
        (False, True, False, True, True),
        (False, True, True, True, True),
    ],
)
def test_plus_U_variational_grad(
    make_dft_system: Callable[..., dft.System],
    real_wfn: bool,
    spinorial: bool,
    spin_polarized: bool,
    relativistic: bool,
    ultrasoft: bool,
) -> None:
    """Verify DFT+U energy matches 4th-order finite difference against rhoAtom_grad."""
    system = make_dft_system(
        "D3h_ring",
        a=9.6,
        c=11.0,
        relativistic=relativistic,
        ultrasoft=ultrasoft,
        spinorial=spinorial,
        spin_polarized=spin_polarized,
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
    el = system.electrons
    plus_U = el.xc.plus_U
    assert plus_U is not None

    C0 = el.C.clone()
    C0.randomize()
    n_bands = el.fillings.n_bands
    assert C0.n_bands() == n_bands
    dC = el.C.clone()
    dC.randomize(seed=99)

    rng = torch.Generator().manual_seed(42)
    el.fillings.f = torch.rand(
        el.fillings.f.shape, dtype=torch.double, generator=rng
    ).to(rc.device)

    E0 = plus_U.rhoAtom_computeU(C0, el.fillings)
    HC0 = plus_U.rhoAtom_grad(C0)
    # Also verify extra unoccupied bands do not alter E0 and C0 is not mutated:
    C_extra = C0.cat(dC[:, :, :2])
    E_extra = plus_U.rhoAtom_computeU(C_extra, el.fillings)
    assert torch.allclose(E_extra, E0, atol=1e-13)
    assert C_extra.n_bands() == n_bands + 2

    # Analytic directional derivative: dE = 2 Re sum_{s, k, b} w_{sk} f_{skb} <dC | HC>
    wf = el.fillings.f * el.basis.w_sk
    dE_analytic = 2.0 * float(
        globalreduce.sum(
            ((dC ^ HC0).wait().diagonal(dim1=-2, dim2=-1) * wf).real,
            el.kpoints.group,
        )
    )

    # 4th-order finite difference along C0 + t * dC:
    h = 1e-3
    dE_fd = 0.0
    for step, weight in ((-2, 1 / 12), (-1, -2 / 3), (1, 2 / 3), (2, -1 / 12)):
        E_t = plus_U.rhoAtom_computeU(C0 + (step * h) * dC, el.fillings)
        dE_fd += weight * float(E_t) / h
    assert np.isclose(dE_analytic, dE_fd, rtol=1e-9, atol=1e-11)
    if rc.n_procs > 1:
        import torch.distributed as dist

        E_val = float(E0.detach())
        ref = torch.tensor([E_val], device=rc.device)
        dist.broadcast(ref, src=0)
        assert np.isclose(E_val, float(ref.item()), rtol=1e-13, atol=1e-14)

    # Check Hermiticity of H_U at fixed potential (evaluated at C0):
    plus_U.rhoAtom_computeU(C0, el.fillings)
    M12 = (dC ^ plus_U.rhoAtom_grad(C0)).wait()
    M21 = (C0 ^ plus_U.rhoAtom_grad(dC)).wait()
    assert torch.allclose(M12, M21.adjoint(), atol=1e-12)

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

    # Check DFT+U forces against 4th-order FD at fixed wavefunctions:
    C_occ = C0[:, :, :n_bands]
    ions = system.ions
    ions.positions.requires_grad_(True)
    ions.positions.grad = torch.zeros_like(ions.positions)
    plus_U.rhoAtom_computeU(C0, el.fillings)
    plus_U.accumulate_geometry_grad(C_occ, wf)
    assert ions.positions.grad is not None
    if rc.n_procs > 1:
        import torch.distributed as dist

        pos_grad_0 = ions.positions.grad.clone()
        dist.broadcast(pos_grad_0, src=0)
        assert torch.allclose(ions.positions.grad, pos_grad_0, atol=1e-12)

    torch.manual_seed(7)
    dx = torch.randn_like(ions.positions)
    dE_f_analytic = float((ions.positions.grad.detach() * dx).sum())
    h_pos = 1e-4
    dE_f_fd = 0.0
    pos0 = ions.positions.clone()
    for step, weight in ((-2, 1 / 12), (-1, -2 / 3), (1, 2 / 3), (2, -1 / 12)):
        ions.positions.data.copy_(pos0 + (step * h_pos) * dx)
        plus_U._beta_version = -1  # invalidate cached O_psi_U for updated positions
        E_t = plus_U.rhoAtom_computeU(C0, el.fillings)
        dE_f_fd += weight * float(E_t.detach()) / h_pos
    ions.positions.data.copy_(pos0)
    ions.positions.requires_grad_(False)
    ions.positions.grad = None
    assert np.isclose(dE_f_analytic, dE_f_fd, rtol=1e-7, atol=1e-9)


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    "spinorial, spin_polarized, relativistic",
    [
        (False, False, False),
        (True, False, True),
        (True, True, True),
    ],
)
def test_plus_U_ibz_vs_full_bz(
    make_dft_system: Callable[..., dft.System],
    spinorial: bool,
    spin_polarized: bool,
    relativistic: bool,
) -> None:
    """Verify IBZ +U (with spatial and k-inversion symmetries) matches full BZ."""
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
@pytest.mark.parametrize("relativistic", [False, True])
def test_atomic_orbitals_with_overlap(
    make_dft_system: Callable[..., dft.System], relativistic: bool
) -> None:
    """Verify radial Opsi atomic orbitals match plane-wave overlap in large cell."""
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


@pytest.mark.parametrize(
    "real_wfn, spinorial, spin_polarized, relativistic, ultrasoft",
    [
        (True, False, False, False, False),
        (False, False, True, False, True),
        (False, True, False, False, True),
        (False, True, True, True, True),
    ],
)
def test_plus_U_forces_stress(
    make_dft_system: Callable[..., dft.System],
    real_wfn: bool,
    spinorial: bool,
    spin_polarized: bool,
    relativistic: bool,
    ultrasoft: bool,
) -> None:
    """Verify DFT+U forces and stresses match central finite differences."""
    system = make_dft_system(
        "C1_triclinic",
        relativistic=relativistic,
        ultrasoft=ultrasoft,
        spinorial=spinorial,
        spin_polarized=spin_polarized,
        compute_stress=True,
        k_size=(1, 1, 1) if real_wfn else (2, 2, 2),
        ke_cutoff=8.0,
        real_wavefunctions=real_wfn,
        n_bands=30 if spinorial else 15,
        smearing="Gauss",
        sigma=0.02,
        plus_U={"Si s": 0.25, "Si p": 0.40},
        scf=dict(energy_threshold=1e-10, residual_threshold=1e-9),
    )
    system.run()
    assert float(system.energy["U"]) > 0.0
    ions = system.ions
    lattice = system.lattice
    forces0 = ions.forces.clone()
    assert lattice.grad is not None
    stress0 = lattice.grad.clone()

    torch.manual_seed(0)
    dr = (
        system.symmetries.symmetrize_forces(
            torch.randn_like(ions.positions) @ lattice.Rbasis
        )
        @ lattice.invRbasis
    )
    dx = dr @ lattice.invRbasis.T

    def step_pos(scale: float) -> float:
        ions.positions += scale * dx
        system.energy.clear()
        ions.update(system)
        system.electrons.C = system.electrons.C.orthonormalize()
        system.electrons.update(system)
        return float(system.energy)

    dE_force_a = -float((forces0 * dr).sum())
    delta = 5.0e-4
    dE_force_n = (step_pos(delta) - step_pos(-2 * delta)) / (2 * delta)
    step_pos(delta)  # restore positions
    assert abs(dE_force_a / dE_force_n - 1.0) < 1e-3

    strain = system.symmetries.symmetrize_matrix(torch.rand_like(stress0))
    dRbasis = strain @ lattice.Rbasis

    def step_lat(scale: float) -> float:
        lattice.update(lattice.Rbasis + scale * dRbasis, report_change=False)
        system.coulomb.update_lattice_dependent()
        system.energy.clear()
        ions.update(system)
        system.electrons.C = system.electrons.C.orthonormalize()
        system.electrons.update(system)
        return float(system.energy)

    dE_stress_a = float((stress0.detach() * strain).sum())
    dE_stress_n = (step_lat(delta) - step_lat(-2 * delta)) / (2 * delta)
    assert abs(dE_stress_a / dE_stress_n - 1.0) < 1e-3
