from __future__ import annotations

import numpy as np
import torch
import pytest

from qimpy import log, rc
from qimpy.io import log_config
from qimpy.mpi import ProcessGrid
from qimpy.transport.material import FermiCircle, fermi

pytestmark = pytest.mark.mpi_skip  # All tests in this module are serial


def get_fermi_circle(**kwargs) -> FermiCircle:
    """Wrap FermiCircle construction, handling process grid and adding more defaults."""
    kwargs.setdefault("n_theta", 32)
    kwargs.setdefault("kF", 1.5)
    kwargs.setdefault("vF", 0.8)
    kwargs.setdefault("dk_r", 0.1)
    kwargs.setdefault("T", kwargs["vF"] * kwargs["dk_r"])
    return FermiCircle(**kwargs, process_grid=ProcessGrid("rk", (1, 1)))


def test_contact_n_r_equivalence() -> None:
    """Verify that contact distribution at large n_r > 1 matches n_r = 1."""
    log.info("\n")
    t = 0.0
    dmu = 1.0e-6
    n_hat = torch.tensor([[1.0, 0.0]], device=rc.device)
    fc0 = get_fermi_circle(n_r=1)
    n_ref = fc0.measure_observables(fc0.get_contactor(n_hat, dmu=dmu)(t), t)
    for n_r in [2, 4, 8, 16, 32]:
        fc = get_fermi_circle(n_r=n_r)
        n_check = fc.measure_observables(fc.get_contactor(n_hat, dmu=dmu)(t), t)[:, 0]
        relative_error = (n_check / n_ref - 1.0).item()
        log.info(f"{n_r=}: {relative_error=:.3e}")
        assert abs(relative_error) < 2 * np.exp(-0.5 * n_ref.item() / dmu)


@pytest.mark.parametrize("n_r", [1, 4])
@pytest.mark.parametrize(
    "tau_p, scattering_ee, r_c, conserve_p, conserve_E",
    [
        (np.inf, None, np.inf, True, True),
        (np.inf, dict(constant=dict(tau_ee=0.1)), np.inf, True, True),
        (
            np.inf,
            dict(fermi_liquid=dict(c0=88.442, c1=60.576, alpha1=0.8735)),
            np.inf,
            True,
            True,
        ),
        (2.0, dict(constant=dict(tau_ee=0.1)), np.inf, False, False),
        (
            2.0,
            dict(fermi_liquid=dict(c0=88.442, c1=60.576, alpha1=0.8735)),
            np.inf,
            False,
            False,
        ),
        (np.inf, None, 0.5, False, True),
    ],
    ids=[
        "ballistic",
        "hydrodynamic-const",
        "hydrodynamic-fl",
        "diffusive-const",
        "diffusive-fl",
        "magnetic",
    ],
)
def test_scattering_conservation(
    n_r: int,
    tau_p: float,
    scattering_ee: dict | None,
    r_c: float,
    conserve_p: bool,
    conserve_E: bool,
) -> None:
    """Test conservation properties of scattering kernel (and magnetic field)"""
    log.info("\n")
    fc = get_fermi_circle(n_r=n_r, tau_p=tau_p, scattering_ee=scattering_ee, r_c=r_c)
    torch.manual_seed(0)
    # Keep n_r > 1 perturbations bounded so occupations remain physically representable:
    amplitude = 0.25 if n_r > 1 else 1.0
    rho = amplitude * (torch.rand(100, fc.nk_mine, device=rc.device) * 2 - 1)
    t = 0.0
    rho_dot = fc.rho_dot(rho, t)

    # Charge (and energy for n_r > 1):
    obs_dot = fc.measure_observables(rho_dot, t)
    check_conservation("Charge", obs_dot[:, 0], 1.0e-11)
    if (n_r > 1) and conserve_E:
        check_conservation("Energy", obs_dot[:, 1], 1.0e-11)

    # Momentum:
    if conserve_p:
        p_dot = (rho_dot[:, None] * fc.transport_velocity.T) @ fc.wk
        check_conservation("Momentum", p_dot[:, 1], 1.0e-11)


def test_fermi_liquid_model() -> None:
    """Verify FermiLiquid directional rate, steady state, and n_r = 1 equivalence."""
    log.info("\n")
    mu = 0.01
    vF = 0.375
    kF = mu / vF
    T = 1.0e-4
    c0, c1, alpha1 = 88.442, 60.576, 0.8735
    u_ov_vF = 0.05
    fl_cfg = {"fermi-liquid": dict(c0=c0, c1=c1, alpha1=alpha1, mu=mu)}

    # Check drifted steady-state residual and forward/backward asymmetry in n_r = 1 and n_r = 80:
    theta = torch.arange(64, device=rc.device) * (2 * np.pi / 64)
    for n_r in [1, 80]:
        dk_r = 0.5 * T / vF
        fc = FermiCircle(
            kF=kF,
            vF=vF,
            n_theta=64,
            n_r=n_r,
            dk_r=dk_r,
            T=T,
            scattering_ee=fl_cfg,
            process_grid=ProcessGrid("rk", (1, 1)),
        )
        # Use m = 4 harmonic perturbation so (1 + alpha1 * (u/vF) * cos(theta))
        # has zero overlap with m = 0, 1 conserved modes:
        if n_r == 1:
            rho_eq = (kF * u_ov_vF * theta.cos())[None, :]
            delta_pert = (1e-4 * T / vF) * torch.cos(4 * theta)[None, :]
        else:
            mu_eff = (kF * u_ov_vF) * fc.v[:, 0, 0]
            rho_eq = (fermi(fc.E[:, 0], mu_eff, T) - fc.fermi0)[None, :]
            cos4 = torch.cos(4 * theta).repeat_interleave(n_r)[None, :]
            df_dE = (
                fermi(fc.E[:, 0], mu_eff, T) * (1.0 - fermi(fc.E[:, 0], mu_eff, T)) / T
            )
            delta_pert = 1e-4 * T * df_dE * cos4

        # Exact drifted equilibrium must have ~0 collision rate:
        eq_res = fc.rho_dot(rho_eq, 0.0).abs().max().item()
        assert eq_res < 1.0e-12

        # Pure m = 4 perturbation on drifted equilibrium yields local tau_inv_ee(theta):
        rate_ratio = -fc.rho_dot(rho_eq + delta_pert, 0.0) / delta_pert
        rate_theta = rate_ratio[0].unflatten(0, (64, n_r))
        # Compare theta = 0 (+u) vs theta = pi (-u), radially averaged over thermal shell:
        r_fwd = (
            rate_theta[0].mean()
            if n_r == 1
            else (
                (rate_theta[0] * delta_pert[0].unflatten(0, (64, n_r))[0]).sum()
                / delta_pert[0].unflatten(0, (64, n_r))[0].sum()
            )
        )
        r_bwd = (
            rate_theta[32].mean()
            if n_r == 1
            else (
                (rate_theta[32] * delta_pert[0].unflatten(0, (64, n_r))[32]).sum()
                / delta_pert[0].unflatten(0, (64, n_r))[32].sum()
            )
        )
        expected_asym = (1.0 + alpha1 * u_ov_vF) / (1.0 - alpha1 * u_ov_vF)
        assert np.isclose((r_fwd / r_bwd).item(), expected_asym, rtol=1e-3)
        if n_r == 1:
            r_nr1 = r_fwd.item()
        else:
            assert np.isclose(r_nr1, r_fwd.item(), rtol=2e-3)


def check_conservation(
    name: str, value_dot: torch.Tensor, tol: float, check_max: bool = True
) -> None:
    err_mean = value_dot.abs().mean().item()
    err_max = value_dot.abs().max().item()
    log.info(f"{name} conservation error: mean={err_mean:.3e} max={err_max:.3e}")
    err_check = err_max if check_max else err_mean
    if err_check > tol:
        raise AssertionError(f"{name} conservation error {err_check:.3e} > {tol:.3e}")


def main():
    log_config()
    pytest.main([__file__, "-vs"])


if __name__ == "__main__":
    main()
