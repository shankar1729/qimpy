from __future__ import annotations
from collections.abc import Callable

import numpy as np
import pytest
import torch

from qimpy import dft, rc
from qimpy.mpi import globalreduce


def _make_system(
    upf_file: str,
    *,
    real_wfn: bool = False,
    spinorial: bool = False,
    spin_polarized: bool = False,
    override: str | None = None,
    k_size: tuple[int, int, int] = (2, 2, 2),
    plus_U: dict | None = None,
    polar_z: bool = False,
) -> dft.System:
    positions = [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [-0.2, -0.2, 0.0]]
    if polar_z:
        # Add an inequivalent apical atom (1 type? Keep z shift to break z->-z & -I):
        positions = [[0.2, 0.0, 0.1], [0.0, 0.2, 0.1], [-0.2, -0.2, 0.1]]
    m_init = (
        [0.0, 0.0, 1.0]
        if (spinorial and spin_polarized)
        else (1.0 if spin_polarized else None)
    )
    coords = [
        ["Si", *pos, {} if m_init is None else {"M": m_init}] for pos in positions
    ]
    n_bands = 30 if spinorial else 15
    fillings_cfg: dict = dict(n_bands=n_bands, smearing="Gauss", sigma=0.02)
    if spin_polarized:
        fillings_cfg["M"] = [0.0, 0.0, 1.0] if spinorial else 1.0
    return dft.System(
        lattice=dict(system=dict(name="hexagonal", a=9.6, c=11.0)),
        ions=dict(pseudopotentials=upf_file, coordinates=coords),
        symmetries=({} if override is None else dict(override=override)),
        electrons=dict(
            k_mesh=dict(size=(1, 1, 1) if real_wfn else k_size),
            basis=dict(ke_cutoff=3.0, real_wavefunctions=real_wfn),
            lcao=dict(n_iterations=0),
            spinorial=spinorial,
            spin_polarized=spin_polarized,
            fillings=fillings_cfg,
            xc=dict(plus_U={"Si s": 0.1, "Si p": 0.15} if plus_U is None else plus_U),
        ),
    )


@pytest.mark.mpi_skip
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
    get_test_pseudo: Callable[..., str],
    real_wfn: bool,
    spinorial: bool,
    spin_polarized: bool,
    relativistic: bool,
    ultrasoft: bool,
) -> None:
    """Verify DFT+U energy matches 4th-order finite difference against rhoAtom_grad."""
    upf_file = get_test_pseudo("Si", relativistic=relativistic, ultrasoft=ultrasoft)
    system = _make_system(
        upf_file,
        real_wfn=real_wfn,
        spinorial=spinorial,
        spin_polarized=spin_polarized,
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
    get_test_pseudo: Callable[..., str],
    spinorial: bool,
    spin_polarized: bool,
    relativistic: bool,
) -> None:
    """Verify IBZ +U (with spatial and k-inversion symmetries) matches full BZ."""
    upf_file = get_test_pseudo("Si", relativistic=relativistic)
    # Polar z-shifted triangle breaks spatial inversion so Kmesh uses T-reversal for SpinNone/SpinOrbit:
    sys_ibz = _make_system(
        upf_file,
        spinorial=spinorial,
        spin_polarized=spin_polarized,
        k_size=(2, 2, 2),
        polar_z=True,
    )
    sys_full = _make_system(
        upf_file,
        spinorial=spinorial,
        spin_polarized=spin_polarized,
        override="identity",
        k_size=(2, 2, 2),
        polar_z=True,
    )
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
    get_test_pseudo: Callable[..., str], relativistic: bool
) -> None:
    """Verify radial Opsi atomic orbitals match plane-wave overlap in large cell."""
    upf_file = get_test_pseudo("Si", relativistic=relativistic, ultrasoft=True)
    system = dft.System(
        lattice=dict(system=dict(name="cubic", a=16.0)),
        ions=dict(pseudopotentials=upf_file, coordinates=[["Si", 0.0, 0.0, 0.0]]),
        electrons=dict(
            k_mesh=dict(size=(1, 1, 1)),
            basis=dict(ke_cutoff=10.0),
            lcao=dict(n_iterations=0),
            spinorial=relativistic,
        ),
    )
    basis = system.electrons.basis
    psi = system.ions.get_atomic_orbitals(basis)
    Opsi_rad = system.ions.get_atomic_orbitals(basis, with_overlap=True)
    Opsi_pw = psi.overlap()
    assert not torch.allclose(Opsi_rad.coeff, psi.coeff, atol=1e-3)
    assert torch.allclose(Opsi_rad.coeff, Opsi_pw.coeff, atol=1e-6)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("ultrasoft", [False, True])
def test_plus_U_scf(get_test_pseudo: Callable[..., str], ultrasoft: bool) -> None:
    """Verify end-to-end SCF convergence with DFT+U enabled."""
    upf_file = get_test_pseudo("Si", relativistic=False, ultrasoft=ultrasoft)
    system = _make_system(
        upf_file,
        spinorial=False,
        spin_polarized=True,
        plus_U={"Si s": 0.1, "Si p": 0.2},
    )
    assert system.ions.has_ultrasoft == ultrasoft
    system.electrons.run(system)
    assert "U" in system.energy
    assert float(system.energy["U"]) > 0.0


@pytest.mark.mpi
@pytest.mark.parametrize("ultrasoft", [False, True])
def test_plus_U_mpi(get_test_pseudo: Callable[..., str], ultrasoft: bool) -> None:
    """Verify MPI-parallel DFT+U energy and gradient match 4th-order FD."""
    import torch.distributed as dist

    upf_file = get_test_pseudo("Si", relativistic=False, ultrasoft=ultrasoft)
    sys_mpi = _make_system(
        upf_file, spinorial=True, spin_polarized=True, k_size=(2, 2, 2)
    )
    el = sys_mpi.electrons
    plus_U = el.xc.plus_U
    assert plus_U is not None

    C0 = el.C.clone()
    C0.randomize(seed=5)
    dC = el.C.clone()
    dC.randomize(seed=13)
    el.fillings.f.fill_(0.5)

    E0 = plus_U.rhoAtom_computeU(C0, el.fillings)
    HC0 = plus_U.rhoAtom_grad(C0)
    wf = el.fillings.f * el.basis.w_sk
    dE_analytic = 2.0 * float(
        globalreduce.sum(
            ((dC ^ HC0).wait().diagonal(dim1=-2, dim2=-1) * wf).real,
            el.kpoints.group,
        )
    )

    h = 1e-3
    dE_fd = 0.0
    for step, weight in ((-2, 1 / 12), (-1, -2 / 3), (1, 2 / 3), (2, -1 / 12)):
        E_t = plus_U.rhoAtom_computeU(C0 + (step * h) * dC, el.fillings)
        dE_fd += weight * float(E_t) / h
    assert np.isclose(dE_analytic, dE_fd, rtol=1e-9, atol=1e-11)

    E_val = float(E0.item())
    ref = torch.tensor([E_val], device=rc.device)
    dist.broadcast(ref, src=0)
    assert np.isclose(E_val, float(ref.item()), rtol=1e-13, atol=1e-14)
    for term in plus_U.terms:
        assert term.rho_atom is not None
        assert torch.allclose(term.rho_atom, term.rho_atom.adjoint(), atol=1e-13)

    # Check MPI-parallel DFT+U forces against 4th-order FD at fixed wavefunctions:
    C_occ = C0[:, :, : el.fillings.n_bands]
    wf = el.fillings.f * el.basis.w_sk
    ions = sys_mpi.ions
    ions.positions.requires_grad_(True)
    ions.positions.grad = torch.zeros_like(ions.positions)
    plus_U.rhoAtom_computeU(C0, el.fillings)
    plus_U.accumulate_geometry_grad(C_occ, wf)
    assert ions.positions.grad is not None
    pos_grad_0 = ions.positions.grad.clone()
    dist.broadcast(pos_grad_0, src=0)
    assert torch.allclose(ions.positions.grad, pos_grad_0, atol=1e-12)

    torch.manual_seed(7)
    dx = torch.randn_like(ions.positions)
    dE_f_analytic = float((ions.positions.grad.detach() * dx).sum())
    dE_f_fd = 0.0
    pos0 = ions.positions.clone()
    for step, weight in ((-2, 1 / 12), (-1, -2 / 3), (1, 2 / 3), (2, -1 / 12)):
        ions.positions.data.copy_(pos0 + (step * h) * dx)
        plus_U._beta_version = -1  # invalidate cached O_psi_U for updated positions
        E_t = plus_U.rhoAtom_computeU(C0, el.fillings)
        dE_f_fd += weight * float(E_t) / h
    ions.positions.data.copy_(pos0)
    ions.positions.requires_grad_(False)
    ions.positions.grad = None
    assert np.isclose(dE_f_analytic, dE_f_fd, rtol=1e-7, atol=1e-9)


@pytest.mark.mpi_skip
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
    get_test_pseudo: Callable[..., str],
    real_wfn: bool,
    spinorial: bool,
    spin_polarized: bool,
    relativistic: bool,
    ultrasoft: bool,
) -> None:
    """Verify DFT+U forces and stresses match central finite differences."""
    upf_file = get_test_pseudo("Si", relativistic=relativistic, ultrasoft=ultrasoft)
    positions = [[0.15, 0.05, 0.02], [-0.08, 0.22, -0.04], [-0.21, -0.17, 0.09]]
    m_init = (
        [0.0, 0.0, 1.0]
        if (spinorial and spin_polarized)
        else (1.0 if spin_polarized else None)
    )
    coords = [["Si", *p, {} if m_init is None else {"M": m_init}] for p in positions]
    n_bands = 30 if spinorial else 15
    fillings_cfg: dict = dict(n_bands=n_bands, smearing="Gauss", sigma=0.02)
    if spin_polarized:
        fillings_cfg["M"] = [0.0, 0.0, 1.0] if spinorial else 1.0
    system = dft.System(
        lattice=dict(
            system=dict(
                name="triclinic",
                a=7.5,
                b=8.0,
                c=8.5,
                alpha=1.45,
                beta=1.60,
                gamma=1.70,
            ),
            compute_stress=True,
        ),
        ions=dict(pseudopotentials=upf_file, coordinates=coords),
        electrons=dict(
            k_mesh=dict(size=(1, 1, 1) if real_wfn else (2, 2, 2)),
            basis=dict(ke_cutoff=8.0, real_wavefunctions=real_wfn),
            spinorial=spinorial,
            spin_polarized=spin_polarized,
            fillings=fillings_cfg,
            xc=dict(plus_U={"Si s": 0.25, "Si p": 0.40}),
            scf=dict(energy_threshold=1e-10, residual_threshold=1e-9),
        ),
    )
    system.run()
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
