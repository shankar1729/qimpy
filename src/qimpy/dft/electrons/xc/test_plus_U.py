from __future__ import annotations
from collections.abc import Callable

import numpy as np
import pytest
import torch
import torch.distributed as dist

from qimpy import dft, rc
from qimpy.conftest import check_derivative
from qimpy.mpi import globalreduce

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

    n_bands = el.fillings.n_bands
    assert C0.n_bands() == n_bands
    dC = el.C.clone()
    dC.randomize(seed=99)

    def eval_U(
        C: dft.electrons.Wavefunction, *, requires_grad: bool = False
    ) -> torch.Tensor:
        el.C = C
        plus_U.update_density(system)
        plus_U.update_potential(system, requires_grad=requires_grad)
        return system.energy["U"]

    E0 = eval_U(C0, requires_grad=True)
    HC0 = C0.zeros_like()
    plus_U.add_hamiltonian(C0, HC0)
    # Also verify extra unoccupied bands do not alter E0 and C0 is not mutated:
    C_extra = C0.cat(dC[:, :, :2])
    E_extra = eval_U(C_extra)
    assert torch.allclose(E_extra, E0, atol=1e-13)
    assert C_extra.n_bands() == n_bands + 2

    # Analytic directional derivative: dE = 2 Re sum_{s, k, b} w_{sk} f_{skb} <dC | HC>
    dE_analytic = 2.0 * float(
        globalreduce.sum(
            ((dC ^ HC0).wait().diagonal(dim1=-2, dim2=-1) * wf).real,
            el.kpoints.group,
        )
    )

    # 4th-order finite difference along C0 + t * dC:
    check_derivative(
        lambda delta: eval_U(C0 + delta),
        dC,
        1e-3,
        dE_analytic,
        rtol=1e-9,
        atol=1e-11,
    )
    if rc.n_procs > 1:
        E_val = float(E0.detach())
        ref = torch.tensor([E_val], device=rc.device)
        dist.broadcast(ref, src=0)
        assert np.isclose(E_val, float(ref.item()), rtol=1e-13, atol=1e-14)

    # Check Hermiticity of H_U at fixed potential (evaluated at C0):
    eval_U(C0, requires_grad=True)
    HC0 = C0.zeros_like()
    HdC = dC.zeros_like()
    plus_U.add_hamiltonian(C0, HC0)
    plus_U.add_hamiltonian(dC, HdC)
    M12 = (dC ^ HC0).wait()
    M21 = (C0 ^ HdC).wait()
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


@pytest.mark.parametrize("variant", _VARIANTS)
def test_plus_U_grad_geom(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify fixed-wavefunction DFT+U forces and stresses match 4th-order FD."""
    system, C0, wf = _make_plus_U_state(make_dft_system, variant, compute_stress=True)
    el = system.electrons
    plus_U = el.xc.plus_U
    assert plus_U is not None

    ions = system.ions
    lattice = system.lattice
    ions.positions.requires_grad_(True)
    ions.positions.grad = torch.zeros_like(ions.positions)
    lattice.requires_grad_(True, clear=True)

    el.C = C0
    plus_U.update_density(system)
    plus_U.update_potential(system)
    plus_U.accumulate_geometry_grad(system, C0[:, :, : el.fillings.n_bands], wf)
    assert ions.positions.grad is not None
    assert lattice.grad is not None
    tr_U_rho = sum(
        plus_U._w_spin * float(torch.einsum("samM, saMm ->", U_r, r).real.detach())
        for r, U_r in zip(plus_U.rho_atom, plus_U.U_rho)
    )

    if rc.n_procs > 1:
        for grad in (ions.positions.grad, lattice.grad):
            grad0 = grad.clone()
            dist.broadcast(grad0, src=0)
            assert torch.allclose(grad, grad0, atol=1e-12)

    # Forces vs 4th-order FD:
    torch.manual_seed(7)
    dx = torch.randn_like(ions.positions)
    dE_f_analytic = float((ions.positions.grad.detach() * dx).sum())
    pos0 = ions.positions.clone()

    def eval_pos(delta: torch.Tensor) -> torch.Tensor:
        ions.positions.data.copy_(pos0 + delta)
        plus_U._beta_version = -1
        plus_U.update_density(system)
        plus_U.update_potential(system, requires_grad=False)
        return system.energy["U"]

    check_derivative(eval_pos, dx, 1e-4, dE_f_analytic, rtol=1e-7, atol=1e-9)
    ions.positions.data.copy_(pos0)
    plus_U._beta_version = -1

    # Stress vs 4th-order FD (include 1/sqrt(volume) term handled by eig*I in SCF):
    torch.manual_seed(11)
    strain = torch.randn_like(lattice.grad)
    strain = system.symmetries.symmetrize_matrix(0.5 * (strain + strain.T))
    dRbasis = strain @ lattice.Rbasis
    dE_s_analytic = float((lattice.grad.detach() * strain).sum()) - tr_U_rho * float(
        strain.trace()
    )
    R0 = lattice.Rbasis.clone()

    def eval_lat(delta: torch.Tensor) -> torch.Tensor:
        lattice.update(R0 + delta, report_change=False)
        plus_U._beta_version = -1
        plus_U.update_density(system)
        plus_U.update_potential(system, requires_grad=False)
        return system.energy["U"]

    check_derivative(eval_lat, dRbasis, 1e-4, dE_s_analytic, rtol=1e-7, atol=1e-9)
    lattice.update(R0, report_change=False)
    ions.positions.requires_grad_(False)
    ions.positions.grad = None
    lattice.requires_grad_(False, clear=True)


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
    el = system.electrons
    C0 = el.C.clone()
    C0.randomize()
    rng = torch.Generator().manual_seed(42)
    el.fillings.f = torch.rand(
        el.fillings.f.shape, dtype=torch.double, generator=rng
    ).to(rc.device)
    wf = el.fillings.f * el.basis.w_sk
    return system, C0, wf
