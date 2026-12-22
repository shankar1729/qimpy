from __future__ import annotations
from collections.abc import Callable

import numpy as np
import pytest
import torch
import torch.distributed as dist

from qimpy import dft, rc
from qimpy.conftest import check_derivative
from qimpy.dft.electrons import WavefunctionTransform
from qimpy.dft.electrons.xc import ExactExchange
from qimpy.dft.electrons.xc.functional import LIBXC_AVAILABLE
from qimpy.grid.coulomb import Regularization
from qimpy.mpi import globalreduce

_VARIANTS = [
    "real",
    "complex",
    "polarized",
    "spinorial",
    "spinorial-polarized",
    "scaled",
    "wigner-seitz",
    "wigner-seitz-screened",
    "auxiliary",
    "auxiliary-screened",
    "probe-charge",
    "probe-charge-screened",
    "unregularized",
]


@pytest.mark.parametrize("variant", _VARIANTS)
def test_exact_exchange_grad_elec(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify exact-exchange energy matches 4th-order FD against add_hamiltonian."""
    system, C0, wf = _make_exx_state(make_dft_system, variant)
    _check_grad_elec(system, C0, wf, check_blocks=variant in ("real", "complex"))


@pytest.mark.parametrize("variant", _VARIANTS)
def test_exact_exchange_grad_geom(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify fixed-wavefunction EXX forces and stresses match 4th-order FD."""
    system, C0, wf = _make_exx_state(make_dft_system, variant)
    _check_grad_geom(system, C0, wf)


@pytest.mark.parametrize("real_wfn", [True, False], ids=["real", "complex"])
def test_exact_exchange_embedded(
    get_test_pseudo: Callable[..., str], real_wfn: bool
) -> None:
    """Verify ExactExchange with Embedder on an isolated box (`periodic=(False,)*3`)."""
    system = dft.System(
        lattice=dict(
            system=dict(name="cubic", a=14.0),
            periodic=(False, False, False),
        ),
        coulomb=dict(embed=True),
        ions=dict(
            pseudopotentials=get_test_pseudo("H"),
            coordinates=[["H", 0.0, 0.0, 0.0]],
        ),
        symmetries=dict(override="identity"),
        electrons=dict(
            k_mesh=dict(size=(1, 1, 1), use_inversion=False),
            basis=dict(ke_cutoff=8.0, real_wavefunctions=real_wfn),
            fillings=dict(n_bands=1, smearing="Gauss", sigma=0.02),
            xc=dict(functional="hartree-fock"),
        ),
    )
    el = system.electrons
    exx = el.xc.exact_exchange
    assert exx is not None
    exx.update_density(system)
    assert exx.occupied.kernel.embedder is not None
    C0, wf = _randomize_exx_state(el)
    _check_grad_elec(system, C0, wf, check_blocks=False)
    # Use a localized Gaussian orbital for embedded stress so boundary weights stay zero:
    C_loc = el.C[:, :, : el.fillings.n_bands].zeros_like()
    n_mine = el.basis.division.n_mine
    C_loc.coeff[..., :n_mine] = torch.exp(-el.basis.get_ke(el.basis.mine))[
        :, None, None, :
    ]
    C_loc = C_loc.orthonormalize()
    wf_loc = el.fillings.f * el.basis.w_sk
    _check_grad_geom(system, C_loc, wf_loc)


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

    n_bands = el.fillings.n_bands
    assert C0.n_bands() == n_bands
    dC = C0.clone()
    dC.randomize(seed=99)

    def eval_exx(C: dft.electrons.Wavefunction) -> torch.Tensor:
        el.C = C
        exx.update_density(system)
        exx.update_energy(system)
        return system.energy["EXX"]

    E0 = eval_exx(C0)
    HC0 = C0.zeros_like()
    exx.add_hamiltonian(C0, HC0)

    # Extra unoccupied bands beyond fillings.n_bands must not alter E0 or C0:
    n_extra = min(2, n_bands)
    C_extra = C0.cat(dC[:, :, :n_extra])
    E_extra = eval_exx(C_extra)
    assert torch.allclose(E_extra, E0, atol=1e-13)
    assert C_extra.n_bands() == n_bands + n_extra

    # Analytic directional derivative: dE = 2 Re sum_{s, k, b} w_{sk} f_{skb} <dC | HC>
    dE_analytic = 2.0 * float(
        globalreduce.sum(
            ((dC ^ HC0).wait().diagonal(dim1=-2, dim2=-1) * wf).real,
            el.kpoints.group,
        )
    )

    # 4th-order finite difference along C0 + t * dC:
    check_derivative(
        lambda delta: eval_exx(C0 + delta),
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

    # Check Hermiticity of V_x at fixed C0 (applied to distinct dC as well as C0):
    eval_exx(C0)
    HC0 = C0.zeros_like()
    HdC = dC.zeros_like()
    exx.add_hamiltonian(C0, HC0)
    exx.add_hamiltonian(dC, HdC)
    M12 = (dC ^ HC0).wait()
    M21 = (C0 ^ HdC).wait()
    assert torch.allclose(M12, M21.adjoint(), atol=1e-12)

    if check_blocks:
        saved_bs = exx.fft_block_size
        try:
            for test_bs in (1, 2):
                exx.fft_block_size = test_bs
                E_bs = eval_exx(C0)
                HC_bs = C0.zeros_like()
                exx.add_hamiltonian(C0, HC_bs)
                assert torch.allclose(E_bs, E0, atol=1e-13)
                assert torch.allclose(HC_bs.coeff, HC0.coeff, atol=1e-12)
        finally:
            exx.fft_block_size = saved_bs


def _check_grad_geom(
    system: dft.System, C0: dft.electrons.Wavefunction, wf: torch.Tensor
) -> None:
    """Run 4th-order FD stress and zero-force checks for fixed `(C0, wf)`."""
    el = system.electrons
    exx = el.xc.exact_exchange
    assert (exx is not None) and bool(exx)
    ions = system.ions
    lattice = system.lattice
    ions.positions.requires_grad_(True)
    ions.positions.grad = torch.zeros_like(ions.positions)
    lattice.requires_grad_(True, clear=True)

    el.C = C0
    exx.update_density(system)
    exx.update_energy(system)
    EXX0 = float(system.energy["EXX"])
    exx.accumulate_geometry_grad(system, C0[:, :, : el.fillings.n_bands], wf)
    assert ions.positions.grad is not None
    assert torch.allclose(ions.positions.grad, torch.zeros_like(ions.positions.grad))
    assert lattice.grad is not None

    if rc.n_procs > 1:
        grad0 = lattice.grad.clone()
        dist.broadcast(grad0, src=0)
        assert torch.allclose(lattice.grad, grad0, atol=1e-12)

    torch.manual_seed(11)
    strain = torch.randn_like(lattice.grad)
    strain = system.symmetries.symmetrize_matrix(0.5 * (strain + strain.T))
    dRbasis = strain @ lattice.Rbasis
    # Include -2*EXX*tr(strain) from 1/sqrt(volume) normalization handled by -eig*I in SCF:
    dE_analytic = float((lattice.grad.detach() * strain).sum()) - 2.0 * EXX0 * float(
        strain.trace()
    )
    R0 = lattice.Rbasis.clone()

    def eval_lat(delta: torch.Tensor) -> torch.Tensor:
        lattice.update(R0 + delta, report_change=False)
        exx.update_density(system)
        exx.update_energy(system)
        return system.energy["EXX"]

    # Wigner-Seitz Ewald truncation floor on 16^3 grid shifts slightly with sigma_opt:
    rtol = 2e-6 if (exx.regularization == "wigner-seitz-truncated") else 1e-7
    check_derivative(eval_lat, dRbasis, 1e-5, dE_analytic, rtol=rtol, atol=1e-9)
    lattice.update(R0, report_change=False)
    ions.positions.requires_grad_(False)
    ions.positions.grad = None
    lattice.requires_grad_(False, clear=True)


def _eval_hf_on_pbe(
    system: dft.System,
    *,
    regularization: Regularization = "spherical-truncated",
    omega: float = 0.0,
) -> ExactExchange:
    """Converge `gga-pbe` SCF and replace XC by unscaled `ExactExchange` one-shot."""
    system.run()
    el = system.electrons
    el.density.terms = [t for t in el.density.terms if t is not el.xc]
    system.energy.pop("Exc", None)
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
    ],
)
def test_exact_exchange_ace(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify ACE matches exact EXX energy and Hamiltonian on its training subspace."""
    system, C0, _wf = _make_exx_state(make_dft_system, variant)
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
    """Verify SCF with ACE (`use_ace=True`) matches exact EXX SCF (`use_ace=False`)."""
    energies = []
    for use_ace in (True, False):
        system = make_dft_system(
            "Fd3m_diamond",
            delta=0.01,
            k_size=(2, 1, 1),
            ke_cutoff=4.0,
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

    sys_pbe0, exc_pbe0, exx_pbe0, v_pbe0 = _build("hyb-pbe0")
    exx = sys_pbe0.electrons.xc.exact_exchange
    assert (exx is not None) and (exx.scale_factor == 0.25) and (exx.omega == 0.0)

    if not LIBXC_AVAILABLE:
        return

    sys_lib, exc_lib, exx_lib, v_lib = _build("hyb_gga_xc_pbeh")
    exx_l = sys_lib.electrons.xc.exact_exchange
    assert (exx_l is not None) and (exx_l.scale_factor == 0.25) and (exx_l.omega == 0.0)
    assert np.isclose(exc_pbe0, exc_lib, rtol=1e-12, atol=1e-12)
    assert np.isclose(exx_pbe0, exx_lib, rtol=1e-12, atol=1e-12)
    assert torch.allclose(v_pbe0, v_lib, rtol=1e-11, atol=1e-11)

    _, exc_half, exx_half, _ = _build("hyb_gga_xc_pbeh*0.5")
    assert np.isclose(exc_half, 0.5 * exc_lib, rtol=1e-12, atol=1e-12)
    assert np.isclose(exx_half, 0.5 * exx_lib, rtol=1e-12, atol=1e-12)

    sys_hse, _, _, _ = _build(
        "hyb_gga_xc_hse06", exact_exchange=dict(regularization="wigner-seitz-truncated")
    )
    exx_hse = sys_hse.electrons.xc.exact_exchange
    assert (exx_hse is not None) and (exx_hse.scale_factor == 0.25)
    assert np.isclose(exx_hse.omega, 0.11)

    for bad_func in ("hyb_gga_xc_cam_b3lyp", "hyb_gga_xc_camy_b3lyp"):
        with pytest.raises(NotImplementedError):
            _build(bad_func)
    for bad_cfg in (dict(omega=0.2), dict(scale_factor=0.5)):
        with pytest.raises(TypeError):
            _build("hyb_gga_xc_hse06", exact_exchange=bad_cfg)
    with pytest.raises(ValueError):
        _build("hyb_gga_xc_hse06 hyb-pbe0")


def test_exact_exchange_vs_jdftx(make_dft_system: Callable[..., dft.System]) -> None:
    """Verify full-mesh EXX on PBE wfn matches JDFTx across regularizations."""
    system = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 1, 1),
        use_inversion=False,
        sym_override="identity",
        ke_cutoff=5.0,
        functional="gga-pbe",
        scf=dict(n_iterations=25, energy_threshold=1e-9),
    )
    system.run()
    el = system.electrons
    el.density.terms = [t for t in el.density.terms if t is not el.xc]
    system.energy.pop("Exc", None)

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
        system.energy.pop("EXX", None)
        exx = ExactExchange(scale_factor=1.0, regularization=reg, omega=omega)
        el.register(exx)
        el.update(system)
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
        "k_size",
        "ke_cutoff",
        "regularization",
        "omega",
    ),
    [
        pytest.param(
            "Fd3m_diamond",
            "Si",
            False,
            (2, 2, 2),
            5.0,
            "spherical-truncated",
            0.0,
            id="Fd3m",
        ),
        pytest.param(
            "D4h_nonsymmorphic",
            "H",
            False,
            (2, 2, 2),
            6.0,
            "spherical-truncated",
            0.0,
            id="D4h-nonsym",
        ),
        pytest.param(
            "D3h_ring",
            "H",
            True,
            (3, 3, 1),
            5.0,
            "spherical-truncated",
            0.0,
            id="D3h-spinorial",
        ),
        pytest.param(
            "Fd3m_diamond",
            "Si",
            False,
            (2, 2, 2),
            5.0,
            "wigner-seitz-truncated",
            0.11,
            id="Fd3m-ws",
        ),
        pytest.param(
            "D3h_ring",
            "H",
            True,
            (3, 3, 1),
            5.0,
            "wigner-seitz-truncated",
            0.11,
            id="D3h-ws-spinorial",
        ),
        pytest.param(
            "Fd3m_diamond",
            "Si",
            False,
            (2, 2, 2),
            5.0,
            "auxiliary-function",
            0.11,
            id="Fd3m-aux",
        ),
        pytest.param(
            "D3h_ring",
            "H",
            True,
            (3, 3, 1),
            5.0,
            "probe-charge-ewald",
            0.0,
            id="D3h-probe-spinorial",
        ),
    ],
)
def test_exact_exchange_symmetries(
    make_dft_system: Callable[..., dft.System],
    geom_name: str,
    symbol: str,
    spinorial: bool,
    k_size: tuple[int, int, int],
    ke_cutoff: float,
    regularization: Regularization,
    omega: float,
) -> None:
    """Verify symmetry-reduced EXX matches full mesh, Hermiticity, and MPI sync."""

    def _run_case(
        *, sym_override: str | None, use_inversion: bool
    ) -> tuple[dft.System, ExactExchange]:
        system = make_dft_system(
            geom_name,
            symbol=symbol,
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
        return system, _eval_hf_on_pbe(
            system, regularization=regularization, omega=omega
        )

    sys_red, exx = _run_case(sym_override=None, use_inversion=True)
    sys_full, exx_full = _run_case(sym_override="identity", use_inversion=False)
    exx_red = float(sys_red.energy["EXX"])
    etot_red = float(sys_red.energy)
    assert np.isclose(exx_red, float(sys_full.energy["EXX"]), rtol=1e-5, atol=1e-5)
    assert np.isclose(etot_red, float(sys_full.energy), rtol=1e-5, atol=1e-5)

    if rc.n_procs > 1:
        ref = torch.tensor([exx_red], device=rc.device)
        dist.broadcast(ref, src=0)
        assert np.isclose(exx_red, float(ref.item()), rtol=1e-13, atol=1e-14)

    # Check V_x Hermiticity on reduced k-mesh and invariance to unoccupied bands:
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

    # Check symmetry-reduced stress matches full-mesh stress:
    for sys_i, exx_i in ((sys_red, exx), (sys_full, exx_full)):
        sys_i.lattice.requires_grad_(True, clear=True)
        el_i = sys_i.electrons
        C_occ_i = el_i.C[:, :, : el_i.fillings.n_bands]
        wf_i = el_i.fillings.f * el_i.basis.w_sk
        exx_i.accumulate_geometry_grad(sys_i, C_occ_i, wf_i)
    assert (sys_red.lattice.grad is not None) and (sys_full.lattice.grad is not None)
    S_red = sys_red.symmetries.symmetrize_matrix(sys_red.lattice.grad)
    S_full = sys_red.symmetries.symmetrize_matrix(sys_full.lattice.grad)
    assert torch.allclose(S_red, S_full, rtol=1e-5, atol=1e-5)
    sys_red.lattice.requires_grad_(False, clear=True)
    sys_full.lattice.requires_grad_(False, clear=True)

    el.C = C0.cat(dC[:, :, :2])
    exx.update_density(sys_red)
    exx.update_energy(sys_red)
    assert torch.allclose(sys_red.energy["EXX"], E0, atol=1e-13)


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    ("geom_name", "symbol", "spinorial", "k_size", "regularization", "omega"),
    [
        pytest.param(
            "Fd3m_diamond",
            "Si",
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
            (3, 2, 1),
            "spherical-truncated",
            0.0,
            id="D4h-nonsym",
        ),
        pytest.param(
            "D3h_ring",
            "H",
            True,
            (3, 3, 1),
            "spherical-truncated",
            0.0,
            id="D3h-spinorial",
        ),
        pytest.param(
            "Fd3m_diamond",
            "Si",
            False,
            (2, 2, 2),
            "wigner-seitz-truncated",
            0.11,
            id="Fd3m-ws",
        ),
        pytest.param(
            "D3h_ring",
            "H",
            True,
            (3, 3, 1),
            "wigner-seitz-truncated",
            0.11,
            id="D3h-ws-spinorial",
        ),
        pytest.param(
            "Fd3m_diamond",
            "Si",
            False,
            (2, 2, 2),
            "auxiliary-function",
            0.11,
            id="Fd3m-aux",
        ),
        pytest.param(
            "D3h_ring",
            "H",
            True,
            (3, 3, 1),
            "probe-charge-ewald",
            0.0,
            id="D3h-probe-spinorial",
        ),
    ],
)
def test_exact_exchange_hamiltonian_symmetries(
    make_dft_system: Callable[..., dft.System],
    geom_name: str,
    symbol: str,
    spinorial: bool,
    k_size: tuple[int, int, int],
    regularization: Regularization,
    omega: float,
) -> None:
    """Verify symmetry-reduced `add_hamiltonian` matches unfolded full-mesh `V_x`."""

    def _make_rand_sys(sym_override: str | None, use_inversion: bool) -> dft.System:
        return make_dft_system(
            geom_name,
            symbol=symbol,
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

    sys_red = _make_rand_sys(None, True)
    el_r = sys_red.electrons
    C_r = el_r.C.clone()
    C_r.randomize(seed=7)
    el_r.C = C_r
    rng = torch.Generator().manual_seed(42)
    el_r.fillings.f = torch.rand(
        el_r.fillings.f.shape, dtype=torch.double, generator=rng
    ).to(rc.device)
    exx_r = el_r.xc.exact_exchange
    assert exx_r is not None
    exx_r.update_density(sys_red)
    HC_r = C_r.zeros_like()
    exx_r.add_hamiltonian(C_r, HC_r)

    sys_full = _make_rand_sys("identity", False)
    el_f = sys_full.electrons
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
        C_f.coeff[:, ik_f] = xform.transform_coeff(C_r.coeff[:, ik_r])
        f_f[:, ik_f] = el_r.fillings.f[:, ik_r]
    el_f.C = C_f
    el_f.fillings.f = f_f
    exx_f = el_f.xc.exact_exchange
    assert exx_f is not None
    exx_f.update_density(sys_full)

    C_in_f = C_f.zeros_like()
    red_to_full: dict[int, int] = {}
    for ik_r in range(kp_r.k.shape[0]):
        dists = (
            ((kp_f.k - kp_r.k[ik_r]) - torch.round(kp_f.k - kp_r.k[ik_r]))
            .abs()
            .sum(dim=-1)
        )
        ik_f = int(torch.argmin(dists).item())
        n_r = int(el_r.basis.n[ik_r].item())
        C_in_f.coeff[:, ik_f, :, :, :n_r] = C_r.coeff[:, ik_r, :, :, :n_r]
        red_to_full[ik_r] = ik_f
    HC_f = C_f.zeros_like()
    exx_f.add_hamiltonian(C_in_f, HC_f)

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
    C0, wf = _randomize_exx_state(system.electrons)
    return system, C0, wf


def _randomize_exx_state(
    el: dft.electrons.Electrons,
) -> tuple[dft.electrons.Wavefunction, torch.Tensor]:
    C0 = el.C.clone()
    C0.randomize()
    rng = torch.Generator().manual_seed(42)
    el.fillings.f = torch.rand(
        el.fillings.f.shape, dtype=torch.double, generator=rng
    ).to(rc.device)
    wf = el.fillings.f * el.basis.w_sk
    return C0, wf
