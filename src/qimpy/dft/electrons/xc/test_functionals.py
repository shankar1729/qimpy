from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch

from qimpy import rc
from qimpy.conftest import check_derivative
from qimpy.grid import FieldR
from . import gga, lda, mgga
from .functional import LIBXC_AVAILABLE, Functional

if LIBXC_AVAILABLE:
    import pylibxc


_INTERNAL_FUNCTIONALS: list[tuple[str, Functional, str | None]] = [
    ("ke_tf", lda.ke_tf(), "XC_LDA_K_TF"),
    ("x_slater", lda.x_slater(), "XC_LDA_X"),
    ("c_pz", lda.c_pz(), "XC_LDA_C_PZ"),
    ("c_pw_low", lda.c_pw(False), "XC_LDA_C_PW"),
    ("c_pw_mod", lda.c_pw(True), "XC_LDA_C_PW_MOD"),
    ("c_vwn", lda.c_vwn(), "XC_LDA_C_VWN"),
    ("xc_teter", lda.xc_teter(), None),
    ("x_pbe", gga.x_pbe(False), "XC_GGA_X_PBE"),
    ("x_pbesol", gga.x_pbe(True), "XC_GGA_X_PBE_SOL"),
    ("x_wpbe_0", gga.x_wpbe(0.0), "XC_GGA_X_WPBEH"),
    ("x_wpbe", gga.x_wpbe(0.11), "XC_GGA_X_WPBEH"),
    ("x_wpbe_hse12s", gga.x_wpbe(0.21590430204842398), "XC_GGA_X_WPBEH"),
    ("c_pbe", gga.c_pbe(False), "XC_GGA_C_PBE"),
    ("c_pbesol", gga.c_pbe(True), "XC_GGA_C_PBE_SOL"),
    ("x_tpss", mgga.x_tpss(False), "XC_MGGA_X_TPSS"),
    ("x_revtpss", mgga.x_tpss(True), "XC_MGGA_X_REVTPSS"),
    ("c_tpss", mgga.c_tpss(False), "XC_MGGA_C_TPSS"),
    ("c_revtpss", mgga.c_tpss(True), "XC_MGGA_C_REVTPSS"),
    ("x_scan", mgga.x_scan("scan"), "XC_MGGA_X_SCAN"),
    ("x_rscan", mgga.x_scan("rscan"), "XC_MGGA_X_RSCAN"),
    ("x_r2scan", mgga.x_scan("r2scan"), "XC_MGGA_X_R2SCAN"),
    ("c_scan", mgga.c_scan("scan"), "XC_MGGA_C_SCAN"),
    ("c_rscan", mgga.c_scan("rscan"), "XC_MGGA_C_RSCAN"),
    ("c_r2scan", mgga.c_scan("r2scan"), "XC_MGGA_C_R2SCAN"),
]

_FUNC_PARAMS = [
    pytest.param(fn, pol, id=f"{name}-{'pol' if pol else 'unpol'}")
    for name, fn, _ in _INTERNAL_FUNCTIONALS
    for pol in (False, True)
]

_LIBXC_PARAMS = [
    pytest.param(name, fn, lx_name, pol, id=f"{name}-{'pol' if pol else 'unpol'}")
    for name, fn, lx_name in _INTERNAL_FUNCTIONALS
    if lx_name is not None
    for pol in (False, True)
]

_LIBXC_EXT_PARAMS = {
    "x_wpbe_0": [0.0],
    "x_wpbe": [0.11],
    "x_wpbe_hse12s": [0.21590430204842398],
}


def _make_inputs(
    spin_polarized: bool, n_pts: int = 20, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(seed)
    n_spins = 2 if spin_polarized else 1
    n = (
        torch.rand((n_spins, n_pts, 1, 1), dtype=torch.double, generator=rng) * 2.0
        + 0.05
    ).to(rc.device)
    gn = (
        torch.randn((n_spins, 3, n_pts, 1, 1), dtype=torch.double, generator=rng) * 0.5
    ).to(rc.device)
    sigma = (
        torch.stack(
            [(gn[0] * gn[0]).sum(0), (gn[0] * gn[1]).sum(0), (gn[1] * gn[1]).sum(0)]
        )
        if spin_polarized
        else (gn[0] * gn[0]).sum(0, keepdim=True)
    )
    tau_W = sigma[::2] / (8.0 * n)
    tau = (
        tau_W.cpu()
        + torch.rand(tau_W.shape, dtype=torch.double, generator=rng) * 1.5
        + 0.05
    ).to(rc.device)
    lap = torch.zeros_like(n)
    return n, sigma, lap, tau


@pytest.mark.mpi_skip
@pytest.mark.parametrize("fn, spin_polarized", _FUNC_PARAMS)
def test_functional_gradients(fn: Functional, spin_polarized: bool) -> None:
    """Verify internal XC autograd potentials match 4th-order finite differences."""
    # Analytic autograd energy and potentials:
    n, sigma, lap, tau = _make_inputs(spin_polarized, seed=7)
    n_in, sigma_in, tau_in = n.clone(), sigma.clone(), tau.clone()
    fn(n_in, sigma_in, lap, tau_in, True)

    rng = torch.Generator().manual_seed(11)
    dn = (0.1 * torch.randn(n.shape, dtype=torch.double, generator=rng)).to(rc.device)
    dsig = (
        0.1 * torch.randn(sigma.shape, dtype=torch.double, generator=rng)
        if fn.needs_sigma
        else torch.zeros_like(sigma)
    ).to(rc.device)
    dtau = (
        0.1 * torch.randn(tau.shape, dtype=torch.double, generator=rng)
        if fn.needs_tau
        else torch.zeros_like(tau)
    ).to(rc.device)

    dE_analytic = float((n_in.grad * dn).sum())
    if fn.needs_sigma:
        dE_analytic += float((sigma_in.grad * dsig).sum())
    if fn.needs_tau:
        dE_analytic += float((tau_in.grad * dtau).sum())

    # Check directional derivative against 4th-order finite differences:
    check_derivative(
        lambda t: fn(n + t * dn, sigma + t * dsig, lap, tau + t * dtau, False),
        1.0,
        1e-3,
        dE_analytic,
        rtol=1e-9,
        atol=1e-11,
    )


@pytest.mark.mpi_skip
@pytest.mark.skipif(not LIBXC_AVAILABLE, reason="pylibxc not available")
@pytest.mark.parametrize("name, fn, lx_name, spin_polarized", _LIBXC_PARAMS)
def test_functional_vs_libxc(
    name: str, fn: Functional, lx_name: str, spin_polarized: bool
) -> None:
    """Verify internal XC energies and potentials match Libxc when available."""

    # Evaluate internal functional and gradients:
    n, sigma, lap, tau = _make_inputs(spin_polarized, seed=13)
    nq, sq, tq = n.clone(), sigma.clone(), tau.clone()
    Eq = float(fn(nq, sq, lap, tq, True).detach())

    # Evaluate matching LibXC functional on identical inputs:
    lx = pylibxc.LibXCFunctional(
        lx_name, "polarized" if spin_polarized else "unpolarized"
    )
    if (ext_params := _LIBXC_EXT_PARAMS.get(name)) is not None:
        lx.set_ext_params(ext_params)
    inp = {"rho": n.detach().cpu().flatten(1).T.contiguous().numpy()}
    if fn.needs_sigma:
        inp["sigma"] = sigma.detach().cpu().flatten(1).T.contiguous().numpy()
    if fn.needs_tau:
        inp["tau"] = tau.detach().cpu().flatten(1).T.contiguous().numpy()
    out = lx.compute(inp, do_exc=True, do_vxc=True)

    # Verify energy and all partial derivatives match:
    # (wPBE quadrature matches exact hole integral to ~1e-7; LibXC small-s omega=0
    # series differs in vsigma by ~2e-6)
    rtol = 1e-5 if lx_name == "XC_GGA_X_WPBEH" else 1e-11
    atol = (
        3e-6 if name == "x_wpbe_0" else (1e-6 if lx_name == "XC_GGA_X_WPBEH" else 1e-12)
    )
    n_tot = n.sum(0).detach().cpu().flatten().numpy()
    Elx = float(np.sum(out["zk"][:, 0] * n_tot))
    assert np.isclose(Eq, Elx, rtol=rtol, atol=atol)
    assert np.allclose(
        nq.grad.detach().cpu().numpy(),
        out["vrho"].T.reshape(n.shape),
        rtol=rtol,
        atol=atol,
    )
    if fn.needs_sigma:
        assert np.allclose(
            sq.grad.detach().cpu().numpy(),
            out["vsigma"].T.reshape(sigma.shape),
            rtol=rtol,
            atol=atol,
        )
    if fn.needs_tau:
        assert np.allclose(
            tq.grad.detach().cpu().numpy(),
            out["vtau"].T.reshape(tau.shape),
            rtol=rtol,
            atol=atol,
        )


@pytest.mark.mpi_skip
@pytest.mark.parametrize("fn, spin_polarized", _FUNC_PARAMS)
def test_functional_edge_cases(fn: Functional, spin_polarized: bool) -> None:
    """Verify energies and gradients remain finite at extreme density/tau limits."""
    if spin_polarized:
        cases = [
            ([[2.0], [1e-16]], [[0.1], [0.0], [0.0]], [[0.5], [0.5]]),
            ([[2.0], [0.0]], [[0.1], [0.0], [0.0]], [[0.5], [0.5]]),
            ([[2.0], [1e-16]], [[0.0], [0.0], [0.0]], [[0.5], [0.5]]),
            ([[0.0], [0.0]], [[0.0], [0.0], [0.0]], [[0.0], [0.0]]),
            ([[1.0], [0.5]], [[10.0], [2.0], [1.0]], [[-0.01], [0.1]]),
        ]
    else:
        cases = [
            ([[1.0]], [[0.0]], [[0.5]]),
            ([[0.0]], [[0.0]], [[0.0]]),
            ([[1.0]], [[0.1]], [[-0.01]]),
            ([[1.0]], [[10.0]], [[0.5]]),
        ]

    for n_vals, sig_vals, tau_vals in cases:
        n = torch.tensor(n_vals, dtype=torch.double, device=rc.device)
        sig = torch.tensor(sig_vals, dtype=torch.double, device=rc.device)
        tau = torch.tensor(tau_vals, dtype=torch.double, device=rc.device)
        lap = torch.zeros_like(n)
        E = fn(n, sig, lap, tau, True)
        assert torch.isfinite(E)
        assert n.grad is not None and torch.isfinite(n.grad).all()
        if fn.needs_sigma:
            assert sig.grad is not None and torch.isfinite(sig.grad).all()
        if fn.needs_tau:
            assert tau.grad is not None and torch.isfinite(tau.grad).all()


_XC_TAU_CLAMP_PARAMS = [
    pytest.param(func, pol, id=f"{func}-{'pol' if pol else 'unpol'}")
    for func in (
        ("mgga-tpss", "mgga-scan", "mgga-rscan", "mgga-r2scan", "mgga_x_tpss")
        if LIBXC_AVAILABLE
        else ("mgga-tpss", "mgga-scan", "mgga-rscan", "mgga-r2scan")
    )
    for pol in (False, True)
]


@pytest.mark.parametrize("functional, spin_polarized", _XC_TAU_CLAMP_PARAMS)
def test_xc_tau_clamp(
    make_dft_system: Callable[..., object], functional: str, spin_polarized: bool
) -> None:
    """Verify `XC.update` clamps `tau < TAU_CUT` and zeros its gradient there."""
    from qimpy.dft import System
    from qimpy.dft.electrons import DensityFields

    system: System = make_dft_system(  # type: ignore[assignment]
        "Fd3m_diamond",
        k_size=(1, 1, 1),
        ke_cutoff=5.0,
        spin_polarized=spin_polarized,
        functional=functional,
    )
    # Construct constant n with a sharp negative-tau half-space (MPI-safe along x):
    grid = system.grid
    n_densities = 2 if spin_polarized else 1
    n_r = FieldR(grid, shape_batch=(n_densities,))
    n_r.data[0] = 1.0
    if spin_polarized:
        n_r.data[1] = 0.2
    tau_r = FieldR(grid, shape_batch=(n_densities,))
    tau_r.data[0] = 0.8
    # Flip half the local x-slab negative (valid even under MPI split-z/x grids):
    nx = tau_r.data.shape[1]
    if nx > 1:
        tau_r.data[0, : nx // 2] = -0.02

    # Verify finite energy and zeroed vtau on the clamped negative-tau region:
    n_tilde = ~n_r
    Dn_r = ~(n_tilde.gradient(dim=1))
    n_r.requires_grad_(True, clear=True)
    Dn_r.requires_grad_(True, clear=True)
    tau_r.requires_grad_(True, clear=True)
    fields = DensityFields(n_tilde=n_tilde, n=n_r, Dn=Dn_r, tau=tau_r)
    system.electrons.xc.update(system, fields, requires_grad=True)

    assert np.isfinite(float(system.energy["Exc"]))
    assert tau_r.grad is not None
    vtau_r = tau_r.grad.data
    assert torch.isfinite(vtau_r).all()
    if nx > 1:
        assert torch.allclose(
            vtau_r[:, : nx // 2],
            torch.zeros_like(vtau_r[:, : nx // 2]),
            atol=1e-12,
        )
