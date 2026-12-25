from __future__ import annotations
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist

from qimpy import dft, rc
from qimpy.dft.electrons import WavefunctionTransform
from qimpy.dft.electrons.xc import ExactExchange
from qimpy.dft.electrons.xc.functional import LIBXC_AVAILABLE
from qimpy.grid import FieldG, FieldH
from qimpy.grid.coulomb import Regularization
from qimpy.io import Checkpoint, CheckpointContext, CheckpointPath
from .conftest import (
    check_functional_grad_elec,
    check_functional_grad_geom,
    randomize_occ_state,
)

_GRAD_ELEC_VARIANTS = [
    "real",
    "complex",
    "polarized",
    "spinorial",
    "spinorial-polarized",
    "scaled",
    "wigner-seitz-screened",
    "real-uspp",
    "uspp",
    "polarized-uspp",
    "spinorial-uspp",
    "spinorial-polarized-rel-uspp",
    "uspp-wigner-seitz-screened",
]

_GRAD_GEOM_VARIANTS = [
    "real",
    "polarized",
    "spinorial",
    "spinorial-polarized",
    "scaled",
    "wigner-seitz-screened",
    "auxiliary-screened",
    "probe-charge",
    "unregularized",
    "real-uspp",
    "uspp",
    "spinorial-polarized-rel-uspp",
    "uspp-wigner-seitz-screened",
]


@pytest.mark.parametrize("variant", _GRAD_ELEC_VARIANTS)
def test_exact_exchange_grad_elec(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify exact-exchange energy matches 4th-order FD against add_hamiltonian."""
    system, C0, wf = _make_exx_state(make_dft_system, variant)
    _check_grad_elec(system, C0, wf, check_blocks=variant in ("real", "complex"))


@pytest.mark.parametrize("variant", _GRAD_GEOM_VARIANTS)
def test_exact_exchange_grad_geom(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify fixed-wavefunction EXX forces and stresses match 4th-order FD."""
    system, C0, wf = _make_exx_state(make_dft_system, variant)
    _check_grad_geom(system, C0, wf)


@pytest.mark.parametrize(
    ("real_wfn", "ultrasoft"),
    [
        pytest.param(True, False, id="real"),
        pytest.param(False, False, id="complex"),
        pytest.param(True, True, id="real-uspp"),
        pytest.param(False, True, id="complex-uspp"),
    ],
)
def test_exact_exchange_embedded(
    get_test_pseudo: Callable[..., str], real_wfn: bool, ultrasoft: bool
) -> None:
    """Verify ExactExchange with Embedder on an isolated box (`periodic=(False,)*3`)."""
    # Build isolated box with Coulomb embedding and randomized occupations:
    ions_coord = [["H", 0.05, -0.03, 0.02]] if ultrasoft else [["H", 0.0, 0.0, 0.0]]
    system = dft.System(
        lattice=dict(
            system=dict(name="cubic", a=14.0),
            periodic=(False, False, False),
        ),
        coulomb=dict(embed=True),
        ions=dict(
            pseudopotentials=get_test_pseudo("H", ultrasoft=ultrasoft),
            coordinates=ions_coord,
        ),
        symmetries=dict(override="identity"),
        electrons=dict(
            k_mesh=dict(size=(1, 1, 1), use_inversion=False),
            basis=dict(ke_cutoff=8.0, real_wavefunctions=real_wfn),
            fillings=dict(n_bands=1, smearing="Gauss", sigma=0.02),
            xc=dict(functional="hartree-fock"),
        ),
    )
    # Baseline exact EXX energy and HC on C0 and a rotated 2-band subspace:
    el = system.electrons
    exx = el.xc.exact_exchange
    assert exx is not None
    exx.update_density(system)
    assert exx.occupied.kernel.embedder is not None
    C0, wf = randomize_occ_state(el)
    _check_grad_elec(system, C0, wf, check_blocks=False)
    if not ultrasoft:
        # Use a localized Gaussian orbital for embedded stress so boundary weights stay zero
        # (USPP Q(G) cutoff causes small boundary Gibbs ringing under Embedder):
        C_loc = el.C[:, :, : el.fillings.n_bands].zeros_like()
        n_mine = el.basis.division.n_mine
        C_loc.coeff[..., :n_mine] = torch.exp(-el.basis.get_ke(el.basis.mine))[
            :, None, None, :
        ]
        C_loc = C_loc.orthonormalize()
        wf_loc = el.fillings.f * el.basis.w_sk
        _check_grad_geom(system, C_loc, wf_loc)
    else:
        # Verify embedded USPP forces (both Q and beta pieces) against 4th-order FD:
        _check_grad_geom(system, C0, wf, check_stress=False)


def _check_grad_elec(
    system: dft.System,
    C0: dft.electrons.Wavefunction,
    wf: torch.Tensor,
    *,
    check_blocks: bool,
) -> None:
    """Run 4th-order FD derivative, Hermiticity, and block consistency checks."""
    el = system.electrons
    exx = el.xc.exact_exchange
    assert (exx is not None) and bool(exx)

    def eval_exx(C: dft.electrons.Wavefunction, _requires_grad: bool) -> torch.Tensor:
        el.C = C
        exx.update_density(system)
        exx.update_energy(system)
        return system.energy["EXX"]

    E0, HC0 = check_functional_grad_elec(system, exx, C0, wf, eval_exx)

    # Verify fft_block_size > 1 produces identical EXX energy and HC:
    if check_blocks:
        saved_bs = exx.fft_block_size
        try:
            for test_bs in (1, 2):
                exx.fft_block_size = test_bs
                E_bs = eval_exx(C0, False)
                HC_bs = C0.zeros_like()
                exx.add_hamiltonian(C0, HC_bs)
                assert torch.allclose(E_bs, E0, atol=1e-13)
                assert torch.allclose(HC_bs.coeff, HC0.coeff, atol=1e-12)
        finally:
            exx.fft_block_size = saved_bs


def _check_grad_geom(
    system: dft.System,
    C0: dft.electrons.Wavefunction,
    wf: torch.Tensor,
    *,
    check_stress: bool = True,
) -> None:
    """Run 4th-order FD force and stress checks for fixed `(C0, wf)`."""
    exx = system.electrons.xc.exact_exchange
    assert (exx is not None) and bool(exx)

    def eval_exx_geom(_requires_grad: bool) -> torch.Tensor:
        if system.ions.has_ultrasoft:
            el = system.electrons
            system.ions.beta = system.ions._get_projectors(el.basis)
            if el.need_full_projectors:
                system.ions.beta_full = system.ions._get_projectors(
                    el.basis, full_basis=True
                )
            system.ions.beta_version += 1
        exx.update_density(system)
        exx.update_energy(system)
        return system.energy["EXX"]

    # Wigner-Seitz Ewald truncation floor on 16^3 grid shifts slightly with sigma_opt:
    rtol = 2e-6 if (exx.regularization == "wigner-seitz-truncated") else 1e-7
    check_functional_grad_geom(
        system,
        exx,
        C0,
        wf,
        eval_exx_geom,
        lambda: 2.0 * float(system.energy["EXX"]),
        expect_zero_forces=not system.ions.has_ultrasoft,
        check_stress=check_stress,
        stress_step=1e-5,
        stress_rtol=rtol,
    )


def _converge_pbe_without_xc(system: dft.System) -> None:
    """Converge `gga-pbe` SCF and strip XC density term for one-shot EXX checks."""
    system.run()
    el = system.electrons
    el.density.terms = [t for t in el.density.terms if t is not el.xc]
    system.energy.pop("Exc", None)


def _eval_hf_on_pbe(
    system: dft.System,
    *,
    regularization: Regularization = "spherical-truncated",
    omega: float = 0.0,
) -> ExactExchange:
    """Register unscaled `ExactExchange` on an already-converged system and update."""
    el = system.electrons
    system.energy.pop("EXX", None)
    exx = ExactExchange(scale_factor=1.0, regularization=regularization, omega=omega)
    el.register(exx)
    el.update(system)
    return exx


def test_exact_exchange_h_atom(make_dft_system: Callable[..., dft.System]) -> None:
    """Verify spin-polarized H atom HF SCF energy and 1s eigenvalue ~ -0.5 Ha."""
    system = make_dft_system(
        "Oh_atom",
        a=16.0,
        symbol="H",
        ke_cutoff=6.0,
        k_size=(1, 1, 1),
        use_inversion=False,
        spin_polarized=True,
        fillings_M=1.0,
        n_bands=2,
        functional="hartree-fock",
        scf=dict(energy_threshold=1e-9, eig_threshold=1e-8),
    )
    system.run()
    el = system.electrons
    exx = el.xc.exact_exchange
    assert (exx is not None) and (exx.ace is None)
    assert abs(float(system.energy) - (-0.5)) < 2.5e-2
    assert abs(float(el.eig[0, 0, 0]) - (-0.5)) < 2.5e-2


@pytest.mark.parametrize(
    "variant",
    [
        "real",
        "complex",
        "polarized",
        "spinorial",
        "sym",
        "wigner-seitz",
        "auxiliary-screened",
        "scaled",
        "uspp",
        "sym-uspp",
        "spinorial-polarized-rel-uspp",
    ],
)
def test_exact_exchange_ace(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify ACE matches exact EXX energy and Hamiltonian on its training subspace."""
    system, C0, _wf = _make_exx_state(make_dft_system, variant)
    # Baseline exact EXX energy and HC on C0 and a rotated 2-band subspace:
    el = system.electrons
    exx = el.xc.exact_exchange
    assert exx is not None
    el.C = C0
    exx.update_density(system)
    exx.update_energy(system)
    E_exact = float(system.energy["EXX"])
    HC_exact = C0.zeros_like()
    exx.add_hamiltonian(C0, HC_exact)

    # Rotate and slice within C0's span to ensure ACE reproduces the linear subspace:
    n_bands = C0.n_bands()
    torch.manual_seed(7)
    A = torch.randn(n_bands, n_bands, dtype=torch.double, device=rc.device)
    Q, _ = torch.linalg.qr(A)
    C_sub = (C0 @ Q.to(C0.coeff.dtype))[:, :, :2]
    HC_sub_exact = C_sub.zeros_like()
    exx.add_hamiltonian(C_sub, HC_sub_exact)

    # Enable ACE and verify frozen density, energy, full/subspace & band-split HC:
    exx.update_ace(system)
    assert exx.ace is not None
    exx.update_density(system)  # must not overwrite frozen ACE
    exx.update_energy(system)
    assert np.isclose(float(system.energy["EXX"]), E_exact, rtol=1e-12, atol=1e-12)

    HC_ace = C0.zeros_like()
    exx.add_hamiltonian(C0, HC_ace)
    assert torch.allclose(HC_ace.coeff, HC_exact.coeff, rtol=1e-12, atol=1e-12)

    HC_sub_ace = C_sub.zeros_like()
    exx.add_hamiltonian(C_sub, HC_sub_ace)
    assert torch.allclose(HC_sub_ace.coeff, HC_sub_exact.coeff, rtol=1e-12, atol=1e-12)

    C_split = C0.split_bands().wait()
    HC_split = C_split.zeros_like()
    exx.add_hamiltonian(C_split, HC_split)
    assert torch.allclose(
        HC_split.split_basis().wait().coeff, HC_exact.coeff, rtol=1e-12, atol=1e-12
    )

    exx.clear_ace()
    assert exx.ace is None


def test_exact_exchange_scf_consistency(
    make_dft_system: Callable[..., dft.System],
) -> None:
    """Verify SCF + smeared LCAO with ACE matches exact EXX (`use_ace=False`)."""
    energies = []
    for use_ace in (True, False):
        system = make_dft_system(
            "Fd3m_diamond",
            delta=0.01,
            k_size=(2, 1, 1),
            ke_cutoff=4.0,
            smearing="Gauss",
            sigma=0.02,
            functional="hyb-pbe0",
            exact_exchange=dict(use_ace=use_ace),
            scf=dict(
                energy_threshold=1e-9,
                residual_threshold=1e-8,
                eig_threshold=1e-8,
            ),
        )
        system.run()
        exx = system.electrons.xc.exact_exchange
        assert (exx is not None) and (exx.ace is None)
        assert float(system.energy["EXX"]) < 0.0
        energies.append(float(system.energy))
    assert np.isclose(energies[0], energies[1], rtol=1e-7, atol=1e-7)

    # Verify smeared LCAO uses only 1 initial + 1 update_ace exact `_apply` call:
    sys_lcao = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 1, 1),
        ke_cutoff=4.0,
        smearing="Gauss",
        sigma=0.05,
        functional="hyb-pbe0",
        exact_exchange=dict(use_ace=True),
    )
    exx_lcao = sys_lcao.electrons.xc.exact_exchange
    assert exx_lcao is not None
    orig_apply = exx_lcao._apply
    apply_calls = 0

    def counted_apply(*args, **kwargs):
        nonlocal apply_calls
        apply_calls += 1
        return orig_apply(*args, **kwargs)

    exx_lcao._apply = counted_apply  # type: ignore[method-assign]
    sys_lcao.electrons.initialize_wavefunctions(sys_lcao)
    assert apply_calls == 2  # 1 initial diagonalization + 1 update_ace
    assert exx_lcao.ace is None


@pytest.mark.mpi_skip
def test_hybrid_xc_hooks(make_dft_system: Callable[..., dft.System]) -> None:
    """Verify internal `hyb-pbe0` and LibXC hybrid functional XC hooks."""

    def _build(
        functional: str, exact_exchange: dict | None = None
    ) -> tuple[dft.System, float, float, torch.Tensor]:
        system = make_dft_system(
            "Fd3m_diamond",
            sym_override="identity",
            k_size=(1, 1, 1),
            use_inversion=False,
            ke_cutoff=4.0,
            lcao_iterations=0,
            functional=functional,
            exact_exchange=exact_exchange,
        )
        el = system.electrons
        C0 = el.C.clone()
        C0.randomize(seed=5)
        el.C = C0
        el.update(system)
        assert el.n_tilde.grad is not None
        return (
            system,
            float(system.energy["Exc"]),
            float(system.energy["EXX"]),
            el.n_tilde.grad.data.clone(),
        )

    # Compare internal PBE0/HSE hooks against LibXC hybrids and scaling:
    from qimpy.io import Unit

    hybrid_refs = [
        ("hyb-pbe0", "hyb_gga_xc_pbeh", 0.25, 0.0, 1e-11),
        ("hyb-hse06", "hyb_gga_xc_hse06", 0.25, 0.11, 1e-5),
        ("hyb-hse12", "hyb_gga_xc_hse12", 0.313, 0.185 / Unit.MAP["Angstrom"], 1e-5),
        ("hyb-hse12s", "hyb_gga_xc_hse12s", 0.425, 0.408 / Unit.MAP["Angstrom"], 1e-5),
    ]
    for int_name, lib_name, exx_scale, omega, tol in hybrid_refs:
        sys_int, exc_int, exx_int, v_int = _build(int_name)
        exx = sys_int.electrons.xc.exact_exchange
        assert (exx is not None) and np.isclose(exx.scale_factor, exx_scale)
        assert np.isclose(exx.omega, omega)
        if LIBXC_AVAILABLE:
            sys_lib, exc_lib, exx_lib, v_lib = _build(lib_name)
            exx_l = sys_lib.electrons.xc.exact_exchange
            assert (exx_l is not None) and np.isclose(exx_l.scale_factor, exx_scale)
            assert np.isclose(exx_l.omega, omega, rtol=1e-10, atol=1e-12)
            assert np.isclose(exc_int, exc_lib, rtol=tol, atol=tol)
            assert np.isclose(exx_int, exx_lib, rtol=1e-10, atol=1e-10)
            assert torch.allclose(v_int, v_lib, rtol=tol, atol=tol)

    _, exc_hse_s, exx_hse_s, _ = _build("hyb-hse06*0.5")
    _, exc_hse06, exx_hse06, _ = _build("hyb-hse06")
    assert np.isclose(exc_hse_s, 0.5 * exc_hse06, rtol=1e-12, atol=1e-12)
    assert np.isclose(exx_hse_s, 0.5 * exx_hse06, rtol=1e-12, atol=1e-12)

    if not LIBXC_AVAILABLE:
        return

    _, exc_lib, exx_lib, _ = _build("hyb_gga_xc_pbeh")
    _, exc_half, exx_half, _ = _build("hyb_gga_xc_pbeh*0.5")
    assert np.isclose(exc_half, 0.5 * exc_lib, rtol=1e-12, atol=1e-12)
    assert np.isclose(exx_half, 0.5 * exx_lib, rtol=1e-12, atol=1e-12)

    sys_hse, _, _, _ = _build("hyb_gga_xc_hse06")
    exx_hse = sys_hse.electrons.xc.exact_exchange
    assert (exx_hse is not None) and (exx_hse.scale_factor == 0.25)
    assert np.isclose(exx_hse.omega, 0.11)

    # Reject unsupported CAM hybrids, screened spherical, duplicate overrides, multi-hybrids:
    for bad_func in ("hyb_gga_xc_cam_b3lyp", "hyb_gga_xc_camy_b3lyp"):
        with pytest.raises(NotImplementedError):
            _build(bad_func)
    with pytest.raises(NotImplementedError, match="wigner-seitz-truncated"):
        _build("hyb-hse06", exact_exchange=dict(regularization="spherical-truncated"))
    for bad_cfg in (dict(omega=0.2), dict(scale_factor=0.5)):
        with pytest.raises(TypeError):
            _build("hyb_gga_xc_hse06", exact_exchange=bad_cfg)
    with pytest.raises(ValueError):
        _build("hyb_gga_xc_hse06 hyb-pbe0")


def test_exact_exchange_vs_jdftx(make_dft_system: Callable[..., dft.System]) -> None:
    """Verify full-mesh EXX on PBE wfn matches JDFTx across regularizations."""
    # Converge PBE baseline once and strip semi-local XC:
    system = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 1, 1),
        use_inversion=False,
        sym_override="identity",
        ke_cutoff=5.0,
        functional="gga-pbe",
        scf=dict(n_iterations=25, energy_threshold=1e-9),
    )
    _converge_pbe_without_xc(system)
    el = system.electrons

    # Check one-shot EXX energy against JDFTx across regularization/omega choices:
    jdftx_refs: tuple[tuple[Regularization, float, float], ...] = (
        ("spherical-truncated", 0.0, -2.394036666803),
        ("none", 0.0, -1.0973678031),
        ("none", 0.11, -2.9693019605),
        ("auxiliary-function", 0.0, -2.0099999108),
        ("auxiliary-function", 0.11, -1.5662096017),
        ("probe-charge-ewald", 0.0, -2.3210251304),
        ("probe-charge-ewald", 0.11, -1.8252315973),
    )
    for reg, omega, ref in jdftx_refs:
        exx = _eval_hf_on_pbe(system, regularization=reg, omega=omega)
        assert np.isclose(float(system.energy["EXX"]), ref, rtol=1e-6, atol=1e-6)
        if reg == "spherical-truncated":
            assert np.isclose(
                float(system.energy), -7.328255415003, rtol=1e-6, atol=1e-6
            )
        el.functionals = [f for f in el.functionals if f is not exx]


@pytest.mark.parametrize(
    (
        "geom_name",
        "symbol",
        "spinorial",
        "ultrasoft",
        "k_size",
        "ke_cutoff",
        "reg_cases",
    ),
    [
        pytest.param(
            "Fd3m_diamond",
            "Si",
            False,
            False,
            (2, 2, 2),
            5.0,
            [
                ("spherical-truncated", 0.0),
                ("wigner-seitz-truncated", 0.11),
                ("auxiliary-function", 0.11),
            ],
            id="Fd3m",
        ),
        pytest.param(
            "Fd3m_diamond",
            "Si",
            False,
            True,
            (2, 2, 2),
            5.0,
            [("wigner-seitz-truncated", 0.11)],
            id="Fd3m-uspp",
        ),
        pytest.param(
            "D4h_nonsymmorphic",
            "H",
            False,
            False,
            (2, 2, 2),
            6.0,
            [("spherical-truncated", 0.0)],
            id="D4h-nonsym",
        ),
        pytest.param(
            "D3h_ring",
            "H",
            True,
            False,
            (3, 3, 1),
            5.0,
            [
                ("spherical-truncated", 0.0),
                ("wigner-seitz-truncated", 0.11),
                ("probe-charge-ewald", 0.0),
            ],
            id="D3h-spinorial",
        ),
    ],
)
def test_exact_exchange_symmetries(
    make_dft_system: Callable[..., dft.System],
    geom_name: str,
    symbol: str,
    spinorial: bool,
    ultrasoft: bool,
    k_size: tuple[int, int, int],
    ke_cutoff: float,
    reg_cases: list[tuple[Regularization, float]],
) -> None:
    """Verify symmetry-reduced EXX matches full mesh, stress/forces, Hermiticity, and MPI."""

    def _make_pbe_sys(*, sym_override: str | None, use_inversion: bool) -> dft.System:
        system = make_dft_system(
            geom_name,
            symbol=symbol,
            delta=0.02 if ultrasoft else 0.0,
            ultrasoft=ultrasoft,
            spinorial=spinorial,
            sym_override=sym_override,
            k_size=k_size,
            use_inversion=use_inversion,
            ke_cutoff=ke_cutoff,
            smearing="Gauss",
            sigma=0.02,
            functional="gga-pbe",
            scf=dict(n_iterations=30, energy_threshold=1e-9),
        )
        _converge_pbe_without_xc(system)
        return system

    # Converge reduced and full-mesh PBE states once per geometry:
    sys_red = _make_pbe_sys(sym_override=None, use_inversion=True)
    sys_full = _make_pbe_sys(sym_override="identity", use_inversion=False)

    # Compare EXX energy, MPI sync, and symmetrized stress across regularizations:
    for reg, omega in reg_cases:
        exx = _eval_hf_on_pbe(sys_red, regularization=reg, omega=omega)
        exx_full = _eval_hf_on_pbe(sys_full, regularization=reg, omega=omega)
        exx_red = float(sys_red.energy["EXX"])
        assert np.isclose(exx_red, float(sys_full.energy["EXX"]), rtol=1e-5, atol=1e-5)
        assert np.isclose(
            float(sys_red.energy), float(sys_full.energy), rtol=1e-5, atol=1e-5
        )
        if rc.n_procs > 1:
            ref = torch.tensor([exx_red], device=rc.device)
            dist.broadcast(ref, src=0)
            assert np.isclose(exx_red, float(ref.item()), rtol=1e-13, atol=1e-14)

        for sys_i, exx_i in ((sys_red, exx), (sys_full, exx_full)):
            sys_i.lattice.requires_grad_(True, clear=True)
            sys_i.ions.positions.requires_grad_(True)
            sys_i.ions.positions.grad = torch.zeros_like(sys_i.ions.positions)
            sys_i.ions.beta.requires_grad_(True)
            sys_i.ions.beta.grad = None
            el_i = sys_i.electrons
            C_occ_i = el_i.C[:, :, : el_i.fillings.n_bands]
            exx_i.accumulate_geometry_grad(
                sys_i, C_occ_i, el_i.fillings.f * el_i.basis.w_sk
            )
            if getattr(sys_i.ions.beta, "grad", None) is not None:
                sys_i.ions._projectors_grad(sys_i.ions.beta)
                sys_i.ions.beta.grad = None
            sys_i.ions.beta.requires_grad_(False)
        assert (sys_red.lattice.grad is not None) and (
            sys_full.lattice.grad is not None
        )
        assert (sys_red.ions.positions.grad is not None) and (
            sys_full.ions.positions.grad is not None
        )
        S_red = sys_red.symmetries.symmetrize_matrix(
            0.5 * (sys_red.lattice.grad + sys_red.lattice.grad.T)
        )
        S_full = sys_red.symmetries.symmetrize_matrix(
            0.5 * (sys_full.lattice.grad + sys_full.lattice.grad.T)
        )
        assert torch.allclose(S_red, S_full, rtol=1e-5, atol=1e-5)
        F_red = sys_red.symmetries.symmetrize_forces(sys_red.ions.positions.grad)
        F_full = sys_red.symmetries.symmetrize_forces(sys_full.ions.positions.grad)
        assert torch.allclose(F_red, F_full, rtol=1e-5, atol=1e-5)
        for sys_i, exx_i in ((sys_red, exx), (sys_full, exx_full)):
            sys_i.lattice.requires_grad_(False, clear=True)
            sys_i.ions.positions.requires_grad_(False)
            sys_i.ions.positions.grad = None
            el_i = sys_i.electrons
            el_i.functionals = [f for f in el_i.functionals if f is not exx_i]

    # Check V_x Hermiticity and unoccupied-band invariance on reduced k-mesh:
    exx = _eval_hf_on_pbe(
        sys_red, regularization=reg_cases[0][0], omega=reg_cases[0][1]
    )
    el = sys_red.electrons
    assert bool(exx)
    C0 = el.C[:, :, : el.fillings.n_bands].clone()
    C0._proj_invalidate()
    dC = C0.clone()
    dC.randomize(seed=99)
    el.C = C0
    exx.update_density(sys_red)
    exx.update_energy(sys_red)
    E0 = sys_red.energy["EXX"].clone()
    HC0, HdC = C0.zeros_like(), dC.zeros_like()
    exx.add_hamiltonian(C0, HC0)
    exx.add_hamiltonian(dC, HdC)
    assert torch.allclose((dC ^ HC0).wait(), (C0 ^ HdC).wait().adjoint(), atol=1e-12)

    el.C = C0.cat(dC[:, :, :2])
    exx.update_density(sys_red)
    exx.update_energy(sys_red)
    assert torch.allclose(sys_red.energy["EXX"], E0, atol=1e-13)


def _unfold_to_full_mesh(sys_red: dft.System, sys_full: dft.System) -> dict[int, int]:
    """Unfold reduced-mesh wavefunctions and fillings onto `sys_full`."""
    el_r, el_f = sys_red.electrons, sys_full.electrons
    kp_r, kp_f = el_r.kpoints, el_f.kpoints
    C_f, f_f = el_f.C.zeros_like(), torch.zeros_like(el_f.fillings.f)
    grids1d = [
        (kp_r.offset[d] + torch.arange(kp_r.size[d], device=rc.device)) / kp_r.size[d]
        for d in range(3)
    ]
    k_full = torch.stack(torch.meshgrid(*tuple(grids1d), indexing="ij")).view(3, -1).T
    k_full -= torch.floor(0.5 + k_full)
    i_red = kp_r.i_reduced.flatten()
    i_sym = kp_r.i_sym.flatten()
    inv_arr = kp_r.invert.flatten()
    for ik_full in range(k_full.shape[0]):
        dists = (
            ((kp_f.k - k_full[ik_full]) - torch.round(kp_f.k - k_full[ik_full]))
            .abs()
            .sum(dim=-1)
        )
        ik_f = int(torch.argmin(dists).item())
        ik_r = int(i_red[ik_full].item())
        xform = WavefunctionTransform(
            sys_red.symmetries,
            int(i_sym[ik_full].item()),
            int(inv_arr[ik_full].item()),
            el_r.basis,
            ik_r,
            el_f.basis,
            ik_f,
        )
        C_f.coeff[:, ik_f] = xform.transform_coeff(el_r.C.coeff[:, ik_r])
        f_f[:, ik_f] = el_r.fillings.f[:, ik_r]
    C_f._proj_invalidate()
    el_f.C = C_f
    el_f.fillings.f = f_f

    red_to_full: dict[int, int] = {}
    for ik_r in range(kp_r.k.shape[0]):
        dists = (
            ((kp_f.k - kp_r.k[ik_r]) - torch.round(kp_f.k - kp_r.k[ik_r]))
            .abs()
            .sum(dim=-1)
        )
        red_to_full[ik_r] = int(torch.argmin(dists).item())
    return red_to_full


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    (
        "geom_name",
        "symbol",
        "spinorial",
        "ultrasoft",
        "k_size",
        "regularization",
        "omega",
    ),
    [
        pytest.param(
            "Fd3m_diamond",
            "Si",
            False,
            False,
            (2, 2, 2),
            "spherical-truncated",
            0.0,
            id="Fd3m",
        ),
        pytest.param(
            "D4h_nonsymmorphic",
            "H",
            False,
            False,
            (3, 2, 1),
            "spherical-truncated",
            0.0,
            id="D4h-nonsym",
        ),
        pytest.param(
            "D4h_nonsymmorphic",
            "H",
            False,
            True,
            (3, 2, 1),
            "spherical-truncated",
            0.0,
            id="D4h-nonsym-uspp",
        ),
        pytest.param(
            "D3h_ring",
            "H",
            True,
            False,
            (3, 3, 1),
            "spherical-truncated",
            0.0,
            id="D3h-spinorial",
        ),
        pytest.param(
            "D3h_ring",
            "H",
            True,
            True,
            (3, 3, 1),
            "spherical-truncated",
            0.0,
            id="D3h-spinorial-uspp",
        ),
        pytest.param(
            "D3h_ring",
            "H",
            True,
            False,
            (3, 3, 1),
            "wigner-seitz-truncated",
            0.11,
            id="D3h-ws-spinorial",
        ),
        pytest.param(
            "Fd3m_diamond",
            "Si",
            False,
            False,
            (2, 2, 2),
            "auxiliary-function",
            0.11,
            id="Fd3m-aux",
        ),
    ],
)
def test_exact_exchange_hamiltonian_symmetries(
    make_dft_system: Callable[..., dft.System],
    geom_name: str,
    symbol: str,
    spinorial: bool,
    ultrasoft: bool,
    k_size: tuple[int, int, int],
    regularization: Regularization,
    omega: float,
) -> None:
    """Verify symmetry-reduced `add_hamiltonian` matches unfolded full-mesh `V_x`."""

    def _make_rand_sys(sym_override: str | None, use_inversion: bool) -> dft.System:
        return make_dft_system(
            geom_name,
            symbol=symbol,
            ultrasoft=ultrasoft,
            spinorial=spinorial,
            sym_override=sym_override,
            k_size=k_size,
            use_inversion=use_inversion,
            ke_cutoff=4.0,
            n_bands=6 if spinorial else 4,
            smearing="Gauss",
            sigma=0.02,
            lcao_iterations=0,
            functional="hartree-fock",
            exact_exchange=(
                ExactExchange(
                    scale_factor=1.0, regularization=regularization, omega=omega
                )
                if omega
                else dict(regularization=regularization)
            ),
        )

    # Random reduced-mesh state and its symmetry-reduced V_x C:
    sys_red = _make_rand_sys(None, True)
    el_r = sys_red.electrons
    C_r, _ = randomize_occ_state(el_r)
    el_r.C = C_r
    exx_r = el_r.xc.exact_exchange
    assert exx_r is not None
    exx_r.update_density(sys_red)
    HC_r = C_r.zeros_like()
    exx_r.add_hamiltonian(C_r, HC_r)

    # Unfold state onto full BZ and compute reference full-mesh V_x C:
    sys_full = _make_rand_sys("identity", False)
    el_f = sys_full.electrons
    red_to_full = _unfold_to_full_mesh(sys_red, sys_full)
    exx_f = el_f.xc.exact_exchange
    assert exx_f is not None
    exx_f.update_density(sys_full)

    C_in_f = el_f.C.zeros_like()
    for ik_r, ik_f in red_to_full.items():
        n_r = int(el_r.basis.n[ik_r].item())
        C_in_f.coeff[:, ik_f, :, :, :n_r] = C_r.coeff[:, ik_r, :, :, :n_r]
    C_in_f._proj_invalidate()
    HC_f = el_f.C.zeros_like()
    exx_f.add_hamiltonian(C_in_f, HC_f)

    # Verify reduced-mesh Hamiltonian action matches full mesh at reduced k-points:
    for ik_r, ik_f in red_to_full.items():
        n_r = int(el_r.basis.n[ik_r].item())
        assert torch.allclose(
            HC_r.coeff[:, ik_r, :, :, :n_r],
            HC_f.coeff[:, ik_f, :, :, :n_r],
            atol=1e-12,
        )


def _make_exx_state(
    make_dft_system: Callable[..., dft.System], variant: str
) -> tuple[dft.System, dft.electrons.Wavefunction, torch.Tensor]:
    tags = variant.split("-")
    real_wfn = "real" in tags
    spinorial = "spinorial" in tags
    spin_polarized = "polarized" in tags
    scaled = "scaled" in tags
    ultrasoft = "uspp" in tags
    relativistic = "rel" in tags
    if "wigner" in tags:
        regularization: Regularization = "wigner-seitz-truncated"
    elif "auxiliary" in tags:
        regularization = "auxiliary-function"
    elif "probe" in tags:
        regularization = "probe-charge-ewald"
    elif "unregularized" in tags:
        regularization = "none"
    else:
        regularization = "spherical-truncated"
    omega = 0.2 if "screened" in tags else 0.0
    use_sym = "sym" in tags
    geom_name = "C1_triclinic" if "wigner" in tags else "Fd3m_diamond"
    system = make_dft_system(
        geom_name,
        ultrasoft=ultrasoft,
        relativistic=relativistic,
        spinorial=spinorial,
        spin_polarized=spin_polarized,
        sym_override=None if use_sym else "identity",
        k_size=(1, 1, 1) if real_wfn else (2, 1, 1),
        use_inversion=use_sym and not (spinorial and spin_polarized),
        ke_cutoff=4.0,
        real_wavefunctions=real_wfn,
        n_bands=10 if spinorial else 5,
        smearing="Gauss",
        sigma=0.02,
        lcao_iterations=0,
        functional="hartree-fock*0.25" if scaled else "hartree-fock",
        exact_exchange=(
            ExactExchange(
                scale_factor=0.25 if scaled else 1.0,
                regularization=regularization,
                omega=omega,
            )
            if omega
            else dict(regularization=regularization)
        ),
    )
    C0, wf = randomize_occ_state(system.electrons)
    return system, C0, wf


@pytest.mark.parametrize("variant", ["real-uspp", "spinorial-polarized-rel-uspp"])
def test_pair_augmentation_adjoint(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify `PairAugmentation` forward/adjoint dot identity and unfolded projections."""
    system, C0, _ = _make_exx_state(make_dft_system, variant)
    el = system.electrons
    exx = el.xc.exact_exchange
    assert exx is not None
    el.C = C0
    exx.update_density(system)
    occ = exx.occupied
    aug = occ.augmentation
    assert (
        (aug is not None)
        and (occ.proj_full is not None)
        and (occ.kp_offsets is not None)
    )

    # Verify unfolded `proj_full` matches `beta_kp ^ transform(C)` directly:
    k_div = el.kpoints.division
    for ik_mine in range(k_div.n_mine):
        ik = k_div.i_start + ik_mine
        for i_tr, transform in enumerate(occ.transforms[ik]):
            i_kp = occ.kp_offsets[ik_mine] + i_tr
            C_kp = dft.electrons.Wavefunction(
                transform.basis_dst,
                band_division=occ.C.band_division,
                n_bands=occ.C.n_bands(),
                n_spins=occ.C.coeff.shape[0],
                n_spinor=occ.C.coeff.shape[3],
            )
            transform.transform_coeff(
                occ.C.coeff[:, ik_mine], C_kp.coeff[:, transform.ik_dst]
            )
            beta_kp = system.ions._get_projectors(transform.basis_dst, full_basis=True)
            assert torch.allclose(
                occ.proj_full[i_kp],
                (beta_kp ^ C_kp).wait()[:, transform.ik_dst],
                atol=1e-12,
            )

    # Verify <augment(P_a, P_b) | V> == <P_a | accumulate_proj_grad(V, P_b)>:
    grid = el.basis.grid
    is_complex = not el.basis.real_wavefunctions
    FieldRecip = FieldG if is_complex else FieldH
    torch.manual_seed(17)
    n_a, n_b, n_s = 2, 3, el.n_spins
    n_proj_s = occ.C.proj.shape[2]
    dtype = torch.cdouble
    proj_a = torch.randn((n_s, n_proj_s, n_a), dtype=dtype, device=rc.device)
    proj_b = torch.randn((n_s, n_proj_s, n_b), dtype=dtype, device=rc.device)
    if not is_complex:
        proj_a = proj_a.real.to(dtype)
        proj_b = proj_b.real.to(dtype)
    P_a = aug.prepare_proj(proj_a)
    P_b = aug.prepare_proj(proj_b)

    delta_k = (0.0, 0.0, 0.0) if not is_complex else (0.37, -0.21, 0.15)
    n_aug = FieldRecip(grid, shape_batch=(n_a, n_b, n_s))
    aug.augment(n_aug, P_a, P_b, delta_k)

    V_field = FieldRecip(grid, shape_batch=(n_a, n_b, n_s))
    V_field.randomize(seed=23)
    fp = torch.rand((n_s, n_b), dtype=torch.double, device=rc.device)
    HC_proj = torch.zeros_like(proj_a)
    aug.accumulate_proj_grad(V_field, P_b, fp, 1.0, HC_proj, delta_k)

    lhs_weights = fp.T[:, None, :].expand(n_b, n_a, n_s).swapaxes(0, 1)  # (a, b, s)
    lhs = ((n_aug ^ V_field) * lhs_weights).sum()
    rhs = (proj_a.conj() * HC_proj).sum()
    if not is_complex:
        lhs = lhs.real
        rhs = rhs.real
    assert torch.allclose(lhs, rhs, rtol=1e-12, atol=1e-12)


def _collect_k_eigs(
    system: dft.System, n_bands: int
) -> dict[tuple[float, float, float], np.ndarray]:
    """Gather `{k_mod1: eigs}` across MPI ranks for `n_bands`."""
    el = system.electrons
    k_div = el.kpoints.division
    local_k = rc.to_np(el.kpoints.k[k_div.i_start : k_div.i_stop])
    local_eig = rc.to_np(el.eig[:, :, :n_bands])
    pairs = (
        rc.comm.allgather((local_k, local_eig))
        if rc.n_procs > 1
        else [(local_k, local_eig)]
    )
    result: dict[tuple[float, float, float], np.ndarray] = {}
    for k_arr, eig_arr in pairs:
        for ik, k_vec in enumerate(k_arr):
            k_wrapped = k_vec - np.floor(0.5 + k_vec)
            key_t = tuple((np.round(k_wrapped, 8) + 0.0).tolist())
            assert len(key_t) == 3
            result[key_t] = eig_arr[:, ik]
    return result


@pytest.mark.parametrize(
    "case",
    ["sym-pbe0", "gamma-real-hse06", "uspp-pbe0"],
)
def test_exact_exchange_band_structure(
    make_dft_system: Callable[..., dft.System], mpi_tmp_path: Path, case: str
) -> None:
    """Verify fixed-H Kpath band structure with EXX from System and checkpoint."""
    real_scf = case == "gamma-real-hse06"
    ultrasoft = case == "uspp-pbe0"
    functional = "hyb-hse06" if real_scf else "hyb-pbe0"
    k_size = (1, 1, 1) if real_scf else (2, 1, 1)

    sys_scf = make_dft_system(
        "Fd3m_diamond",
        ultrasoft=ultrasoft,
        k_size=k_size,
        use_inversion=not real_scf,
        real_wavefunctions=real_scf,
        ke_cutoff=4.0,
        functional=functional,
        scf=dict(energy_threshold=1e-9, residual_threshold=1e-8, eig_threshold=1e-8),
    )
    sys_scf.run()
    n_bands_scf = sys_scf.electrons.fillings.n_bands
    scf_eigs = _collect_k_eigs(sys_scf, n_bands_scf)
    # Include both on-mesh points (Gamma / X) and an off-mesh non-commensurate point:
    end_k = [0.25, 0.0, 0.0, "Kmid"] if real_scf else [0.5, 0.0, 0.0, "X"]

    # Test direct System fixed_H (all cases) and checkpoint reload (sym-pbe0):
    fixed_refs: list[str | dft.System] = [sys_scf]
    if not real_scf:
        cp_file = str(mpi_tmp_path / f"exx_{case}.h5")
        with Checkpoint(cp_file, writable=True, rotate=False) as cp:
            sys_scf.save_checkpoint(CheckpointPath(cp), CheckpointContext("end"))
        if rc.n_procs > 1:
            rc.comm.Barrier()
        fixed_refs.append(cp_file)

    for fixed_ref in fixed_refs:
        sys_bs = make_dft_system(
            "Fd3m_diamond",
            ultrasoft=ultrasoft,
            ke_cutoff=4.0,
            n_bands=n_bands_scf + 2,
            functional=functional,
            fixed_H=fixed_ref,
            k_path=dict(dk=0.25, points=[[0.0, 0.0, 0.0, "G"], end_k]),
            davidson=dict(n_iterations=40, eig_threshold=1e-9),
        )
        sys_bs.run()
        bs_eigs = _collect_k_eigs(sys_bs, n_bands_scf)
        for k_key, eig_ref in scf_eigs.items():
            if k_key in bs_eigs:
                assert np.allclose(bs_eigs[k_key], eig_ref, rtol=1e-6, atol=1e-6)
        for eig_vals in bs_eigs.values():
            assert np.all(np.isfinite(eig_vals))
            assert np.all(np.diff(eig_vals, axis=-1) >= -1e-10)

    # Reject SCF checkpoint saved without wavefunctions:
    if case == "sym-pbe0":
        cp_no_c = str(mpi_tmp_path / "exx_no_C.h5")
        sys_noc = make_dft_system(
            "Fd3m_diamond",
            k_size=(2, 1, 1),
            ke_cutoff=4.0,
            functional="hyb-pbe0",
            save_wavefunction=False,
            scf=dict(n_iterations=2),
        )
        sys_noc.run()
        with Checkpoint(cp_no_c, writable=True, rotate=False) as cp:
            sys_noc.save_checkpoint(CheckpointPath(cp), CheckpointContext("end"))
        if rc.n_procs > 1:
            rc.comm.Barrier()
        sys_bad = make_dft_system(
            "Fd3m_diamond",
            ke_cutoff=4.0,
            n_bands=n_bands_scf,
            functional="hyb-pbe0",
            fixed_H=cp_no_c,
            k_path=dict(dk=0.5, points=[[0.0, 0.0, 0.0, "G"], [0.5, 0.0, 0.0, "X"]]),
        )
        with pytest.raises(ValueError, match="save_wavefunction"):
            sys_bad.run()
