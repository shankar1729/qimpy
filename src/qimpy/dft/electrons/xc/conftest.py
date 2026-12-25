from __future__ import annotations
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from qimpy import dft, rc
from qimpy.conftest import check_derivative
from qimpy.mpi import globalreduce


def randomize_occ_state(
    el: dft.electrons.Electrons, *, seed_f: int = 42
) -> tuple[dft.electrons.Wavefunction, torch.Tensor]:
    """Return randomized wavefunctions `C0` and weighted occupations `wf`."""
    C0 = el.C.clone()
    C0.randomize()
    rng = torch.Generator().manual_seed(seed_f)
    el.fillings.f = torch.rand(
        el.fillings.f.shape, dtype=torch.double, generator=rng
    ).to(rc.device)
    return C0, el.fillings.f * el.basis.w_sk


def check_functional_grad_elec(
    system: dft.System,
    func: Any,
    C0: dft.electrons.Wavefunction,
    wf: torch.Tensor,
    eval_energy: Callable[[dft.electrons.Wavefunction, bool], torch.Tensor],
) -> tuple[torch.Tensor, dft.electrons.Wavefunction]:
    """Verify electronic gradient, unoccupied invariance, MPI sync, and Hermiticity."""
    el = system.electrons
    n_bands = el.fillings.n_bands
    assert C0.n_bands() == n_bands
    dC = C0.clone()
    dC.randomize(seed=99)

    # Baseline energy and Hamiltonian action on occupied bands:
    E0 = eval_energy(C0, True)
    HC0 = C0.zeros_like()
    func.add_hamiltonian(C0, HC0)

    # Extra unoccupied bands beyond fillings.n_bands must not alter E0 or C0:
    n_extra = min(2, n_bands)
    C_extra = C0.cat(dC[:, :, :n_extra])
    E_extra = eval_energy(C_extra, False)
    assert torch.allclose(E_extra, E0, atol=1e-13)
    assert C_extra.n_bands() == n_bands + n_extra

    # Analytic directional derivative: dE = 2 Re sum_{s, k, b} w_{sk} f_{skb} <dC | HC>
    dE_analytic = 2.0 * float(
        globalreduce.sum(
            ((dC ^ HC0).wait().diagonal(dim1=-2, dim2=-1) * wf).real,
            el.kpoints.group,
        )
    )

    # 4th-order finite difference along C0 + t * dC and MPI rank consistency:
    check_derivative(
        lambda delta: eval_energy(C0 + delta, False),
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

    # Hermiticity of the fixed-potential Hamiltonian operator on distinct C0, dC:
    eval_energy(C0, True)
    HC0_ref = C0.zeros_like()
    HdC = dC.zeros_like()
    func.add_hamiltonian(C0, HC0_ref)
    func.add_hamiltonian(dC, HdC)
    M12 = (dC ^ HC0_ref).wait()
    M21 = (C0 ^ HdC).wait()
    assert torch.allclose(M12, M21.adjoint(), atol=1e-12)
    return E0, HC0_ref


def check_functional_grad_geom(
    system: dft.System,
    func: Any,
    C0: dft.electrons.Wavefunction,
    wf: torch.Tensor,
    eval_energy: Callable[[bool], torch.Tensor],
    get_stress_vol_corr: Callable[[], float],
    *,
    expect_zero_forces: bool = False,
    check_stress: bool = True,
    stress_step: float = 1e-5,
    stress_rtol: float = 1e-7,
) -> None:
    """Verify fixed-wavefunction geometry forces and stresses against 4th-order FD."""
    el = system.electrons
    ions = system.ions
    lattice = system.lattice
    ions.positions.requires_grad_(True)
    ions.positions.grad = torch.zeros_like(ions.positions)
    lattice.requires_grad_(True, clear=True)

    # Analytic geometry gradients at fixed (C0, wf):
    el.C = C0
    eval_energy(True)
    tr_corr = get_stress_vol_corr()
    beta_req_prev = ions.beta.requires_grad
    ions.beta.requires_grad_(True)
    ions.beta.grad = None
    func.accumulate_geometry_grad(system, C0[:, :, : el.fillings.n_bands], wf)
    if getattr(ions.beta, "grad", None) is not None:
        ions._projectors_grad(ions.beta)
        ions.beta.grad = None
    ions.beta.requires_grad_(beta_req_prev)
    assert (ions.positions.grad is not None) and (lattice.grad is not None)

    if rc.n_procs > 1:
        for grad in (ions.positions.grad, lattice.grad):
            grad0 = grad.clone()
            dist.broadcast(grad0, src=0)
            assert torch.allclose(grad, grad0, atol=1e-12)

    # Check atomic forces (exact zero if functional does not depend on ion positions):
    if expect_zero_forces:
        assert torch.allclose(
            ions.positions.grad, torch.zeros_like(ions.positions.grad)
        )
    else:
        torch.manual_seed(7)
        dx = torch.randn_like(ions.positions)
        dE_f_analytic = float((ions.positions.grad.detach() * dx).sum())
        pos0 = ions.positions.clone()

        def eval_pos(delta: torch.Tensor) -> torch.Tensor:
            ions.positions.data.copy_(pos0 + delta)
            return eval_energy(False)

        check_derivative(eval_pos, dx, 1e-4, dE_f_analytic, rtol=1e-7, atol=1e-9)
        ions.positions.data.copy_(pos0)

    if check_stress:
        # Check lattice stress (including 1/sqrt(volume) wave-function normalization term):
        torch.manual_seed(11)
        strain = torch.randn_like(lattice.grad)
        strain = system.symmetries.symmetrize_matrix(0.5 * (strain + strain.T))
        dRbasis = strain @ lattice.Rbasis
        dE_s_analytic = float((lattice.grad.detach() * strain).sum()) - tr_corr * float(
            strain.trace()
        )
        R0 = lattice.Rbasis.clone()

        def eval_lat(delta: torch.Tensor) -> torch.Tensor:
            lattice.update(R0 + delta, report_change=False)
            return eval_energy(False)

        check_derivative(
            eval_lat, dRbasis, stress_step, dE_s_analytic, rtol=stress_rtol, atol=1e-9
        )
        lattice.update(R0, report_change=False)
    ions.positions.requires_grad_(False)
    ions.positions.grad = None
    lattice.requires_grad_(False, clear=True)
