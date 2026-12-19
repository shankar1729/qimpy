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


def test_exact_exchange_h_atom(make_dft_system: Callable[..., dft.System]) -> None:
    """Verify spin-polarized Hartree-Fock H atom energy and 1s eigenvalue ~ -0.5 Ha."""
    system = make_dft_system(
        "Oh_atom",
        a=16.0,
        symbol="H",
        ke_cutoff=25.0,
        k_size=(1, 1, 1),
        use_inversion=False,
        spin_polarized=True,
        fillings_M=1.0,
        n_bands=2,
        functional="hartree-fock",
        scf=dict(n_iterations=25),
    )
    system.run()
    assert abs(float(system.energy) - (-0.5)) < 1e-3
    assert abs(float(system.electrons.eig[0, 0, 0]) - (-0.5)) < 3e-3


def test_exact_exchange_vs_jdftx(make_dft_system: Callable[..., dft.System]) -> None:
    """Verify full-mesh Hartree-Fock energy and EXX match JDFTx SphericalTruncated."""
    system = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 1, 1),
        use_inversion=False,
        sym_override="identity",
        ke_cutoff=5.0,
        functional="hartree-fock",
        scf=dict(n_iterations=40, energy_threshold=1e-10, residual_threshold=1e-8),
    )
    system.run()
    assert np.isclose(float(system.energy["EXX"]), -2.452175466527, atol=1e-5)
    assert np.isclose(float(system.energy), -7.370616387972, atol=1e-6)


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
