from __future__ import annotations
from collections.abc import Callable

import numpy as np
import pytest
import torch
import torch.distributed as dist

from qimpy import dft, rc
from qimpy.conftest import check_derivative
from qimpy.dft.electrons.xc import ExactExchange
from qimpy.mpi import globalreduce

_VARIANTS = [
    "real",
    "complex",
    "polarized",
    "spinorial",
    "spinorial-polarized",
    "scaled",
]


@pytest.mark.parametrize("variant", _VARIANTS)
def test_exact_exchange_grad_elec(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify exact-exchange energy matches 4th-order FD against add_hamiltonian."""
    system, C0, wf = _make_exx_state(make_dft_system, variant)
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
    C_extra = C0.cat(dC[:, :, :2])
    E_extra = eval_exx(C_extra)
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

    if variant in ("real", "complex"):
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


def _eval_hf_on_pbe(system: dft.System) -> None:
    """Converge `gga-pbe` SCF and replace XC by unscaled `ExactExchange` one-shot."""
    system.run()
    el = system.electrons
    el.density.terms = [t for t in el.density.terms if t is not el.xc]
    system.energy.pop("Exc", None)
    el.register(ExactExchange(scale_factor=1.0))
    el.update(system)


def test_exact_exchange_h_atom(make_dft_system: Callable[..., dft.System]) -> None:
    """Verify spin-polarized H atom HF energy and 1s eigenvalue ~ -0.5 Ha on PBE wfn."""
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
        functional="gga-pbe",
        scf=dict(energy_threshold=1e-9),
    )
    _eval_hf_on_pbe(system)
    el = system.electrons
    C0 = el.C[:, :, :1]
    eig_hf = float((C0 ^ el.hamiltonian(C0)).wait()[0, 0, 0, 0].real)
    assert abs(float(system.energy) - (-0.5)) < 2.5e-2
    assert abs(eig_hf - (-0.5)) < 2.5e-2


def test_exact_exchange_vs_jdftx(make_dft_system: Callable[..., dft.System]) -> None:
    """Verify full-mesh EXX and HF energy on PBE wfn match JDFTx SphericalTruncated."""
    system = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 1, 1),
        use_inversion=False,
        sym_override="identity",
        ke_cutoff=5.0,
        functional="gga-pbe",
        scf=dict(n_iterations=25, energy_threshold=1e-9),
    )
    _eval_hf_on_pbe(system)
    # One-shot EXX on PBE orbitals varies linearly (~1e-7) with SCF trajectory:
    assert np.isclose(
        float(system.energy["EXX"]), -2.394036666803, rtol=1e-6, atol=1e-6
    )
    assert np.isclose(float(system.energy), -7.328255415003, rtol=1e-6, atol=1e-6)


def _make_exx_state(
    make_dft_system: Callable[..., dft.System], variant: str
) -> tuple[dft.System, dft.electrons.Wavefunction, torch.Tensor]:
    tags = variant.split("-")
    real_wfn = "real" in tags
    spinorial = "spinorial" in tags
    spin_polarized = "polarized" in tags
    scaled = "scaled" in tags
    system = make_dft_system(
        "Fd3m_diamond",
        spinorial=spinorial,
        spin_polarized=spin_polarized,
        sym_override="identity",
        k_size=(1, 1, 1) if real_wfn else (2, 1, 1),
        use_inversion=False,
        ke_cutoff=4.0,
        real_wavefunctions=real_wfn,
        n_bands=10 if spinorial else 5,
        smearing="Gauss",
        sigma=0.02,
        lcao_iterations=0,
        functional="hartree-fock*0.25" if scaled else "hartree-fock",
    )
    el = system.electrons
    C0 = el.C.clone()
    C0.randomize()
    rng = torch.Generator().manual_seed(42)
    el.fillings.f = torch.rand(
        el.fillings.f.shape, dtype=torch.double, generator=rng
    ).to(rc.device)
    wf = el.fillings.f * el.basis.w_sk
    return system, C0, wf
