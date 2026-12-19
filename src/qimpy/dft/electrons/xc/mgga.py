"""Internal MGGA TPSS implementations."""

# List exported symbols for doc generation
__all__ = ["x_tpss", "c_tpss"]

import numpy as np
import torch

from .functional import Functional
from .lda import get_rs, _C_PW, SpinInterpolate3
from .gga import PW91_H0, get_e_slater


def x_tpss(rev: bool, scale_factor: float = 1.0) -> Functional:
    """Create TPSS/revTPSS exchange functional."""
    return Functional(
        name=f'{"rev" if rev else ""}TPSS MGGA exchange',
        has_exchange=True,
        needs_sigma=True,
        needs_tau=True,
        scale_factor=scale_factor,
        _apply=torch.jit.script(SpinScaled(_X_TPSS, rev)),
    )


def c_tpss(rev: bool, scale_factor: float = 1.0) -> Functional:
    """Create TPSS/revTPSS correlation functional."""
    return Functional(
        name=f'{"rev" if rev else ""}TPSS MGGA correlation',
        has_correlation=True,
        needs_sigma=True,
        needs_tau=True,
        scale_factor=scale_factor,
        _apply=torch.jit.script(SpinUnpolarized(_C_TPSS, SpinInterpolate3, rev, False)),
        _apply_spin=torch.jit.script(
            SpinPolarized(_C_TPSS, SpinInterpolate3, rev, True)
        ),
    )


# ----- Internal exchange implementations -----


class SpinScaled(torch.nn.Module):
    """Common wrapper for spin-scaled (exchange-like) TPSS MGGA functionals."""

    def __init__(self, Compute: type, *args) -> None:
        super().__init__()
        self.compute = Compute(*args)

    def forward(
        self,
        n: torch.Tensor,
        sigma: torch.Tensor,
        lap: torch.Tensor,
        tau: torch.Tensor,
        requires_grad: bool,
        scale_factor: float,
    ) -> torch.Tensor:
        n_spins = n.shape[0]
        n.requires_grad_(requires_grad)
        sigma.requires_grad_(requires_grad)
        tau.requires_grad_(requires_grad)
        n_safe = n.clamp(min=1e-20)
        tau_safe = tau.clamp(min=1e-20)
        rs = ((n_spins * 4.0 * np.pi / 3.0) * n_safe) ** (-1.0 / 3)  # rs for each spin
        s2 = ((18.0 * np.pi) ** (-2.0 / 3)) * sigma[::2] * (rs / n_safe).square()
        z = (sigma[::2] / (8.0 * n_safe * tau_safe)).clamp(min=0.0, max=1.0)
        y = 8.0 * ((18.0 * np.pi) ** (-2.0 / 3)) * tau_safe * rs.square() / n_safe
        e = self.compute(rs, s2, z, y)
        E = (e * n).sum() * scale_factor
        if requires_grad:
            E.backward()  # updates n.grad, sigma.grad and tau.grad
        return E


class _X_TPSS(torch.nn.Module):
    """Internal JIT-friendly implementation of TPSS exchange."""

    mu: torch.jit.Final[float]
    c: torch.jit.Final[float]
    e: torch.jit.Final[float]
    sqrt_e: torch.jit.Final[float]
    rev: torch.jit.Final[bool]

    def __init__(self, rev: bool) -> None:
        super().__init__()
        self.mu = 0.14 if rev else 0.21951
        self.c = 2.35203946 if rev else 1.59096
        self.e = 2.16769874 if rev else 1.537
        self.sqrt_e = np.sqrt(self.e)
        self.rev = rev

    def forward(
        self,
        rs: torch.Tensor,
        s2: torch.Tensor,
        z: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        # Eqn. (7) of ref
        b = 0.4
        a = (5.0 / 3) * y * (1.0 - z) - 1.0  # a = alphazmz / z
        qb_den = 1.0 / torch.sqrt(1.0 + b * a * (a + 1))
        qb = 0.45 * a * qb_den + (2.0 / 3) * s2
        # Eqn. (10) of ref
        kappa = 0.804
        z2 = z**2
        s4 = s2**2
        # --- Term 1 of numerator
        x_num_1 = (
            10.0 / 81 + self.c * (z2 * z if self.rev else z2) / ((1.0 + z2) ** 2)
        ) * s2
        x_num_3 = (-73.0 / 405) * z * torch.sqrt(0.18 + 0.5 * y**2) * qb
        # --- Numerator
        x_num = (
            x_num_1
            + (146.0 / 2025) * qb**2
            + x_num_3
            + (100.0 / (6561 * kappa)) * s4
            + (4.0 * self.sqrt_e / 45) * z2
            + (self.e * self.mu) * s4 * s2
        )
        # --- Denominator
        x_den = 1.0 / (1.0 + self.sqrt_e * s2) ** 2
        # --- Eqn (10) for x:
        x = x_num * x_den
        # TPSS Enhancement factor:
        F = 1.0 + kappa - kappa**2 / (kappa + x)
        # TPSS Exchange energy per particle:
        return F * get_e_slater(rs)


# ----- Internal correlation implementations -----


class SpinUnpolarized(torch.nn.Module):
    """Unpolarized TPSS MGGA correlation wrapper."""

    def __init__(self, Get_ec: type, *args) -> None:
        super().__init__()
        self.get_ec = Get_ec(*args)

    def forward(
        self,
        n: torch.Tensor,
        sigma: torch.Tensor,
        lap: torch.Tensor,
        tau: torch.Tensor,
        requires_grad: bool,
        scale_factor: float,
    ) -> torch.Tensor:
        n.requires_grad_(requires_grad)
        sigma.requires_grad_(requires_grad)
        tau.requires_grad_(requires_grad)
        # Compute dimensionless parameters of correlation functionals:
        n_tot = n[0].clamp(min=1e-20)
        tau_tot = tau[0].clamp(min=1e-20)
        sigma_tot = sigma[0]
        rs = get_rs(n_tot)
        zeta = torch.zeros_like(rs)
        zeta_ones = torch.ones_like(rs)
        g = zeta_ones
        t2 = ((np.pi / 96) ** (2.0 / 3)) * sigma_tot * rs / n_tot.square()
        t2_up = 2 * t2
        t2_dn = t2_up
        zi2 = zeta
        z = (sigma_tot / (8.0 * n_tot * tau_tot)).clamp(min=0.0, max=1.0)
        # Compute energy:
        ec = self.get_ec(rs, zeta, zeta_ones, zeta_ones, g, t2, t2_up, t2_dn, zi2, z)
        E = (n[0] * ec).sum() * scale_factor
        if requires_grad:
            E.backward()  # updates n.grad, sigma.grad and tau.grad
        return E


class SpinPolarized(torch.nn.Module):
    """Polarized TPSS MGGA correlation wrapper."""

    def __init__(self, Get_ec: type, *args) -> None:
        super().__init__()
        self.get_ec = Get_ec(*args)

    def forward(
        self,
        n: torch.Tensor,
        sigma: torch.Tensor,
        lap: torch.Tensor,
        tau: torch.Tensor,
        requires_grad: bool,
        scale_factor: float,
    ) -> torch.Tensor:
        n.requires_grad_(requires_grad)
        sigma.requires_grad_(requires_grad)
        tau.requires_grad_(requires_grad)
        # Compute dimensionless parameters of correlation functionals:
        n_up, n_dn = n.clamp(min=1e-20).unbind(0)
        n_tot = n_up + n_dn
        tau_tot = (tau[0] + tau[1]).clamp(min=1e-20)
        sigma_tot = sigma[0] + 2 * sigma[1] + sigma[2]
        rs = get_rs(n_tot)
        rs_up = get_rs(n_up)
        rs_dn = get_rs(n_dn)
        zeta = (n_up - n_dn) / n_tot
        zeta_p = (2.0 * n_up / n_tot).clamp(min=1e-20)
        zeta_m = (2.0 * n_dn / n_tot).clamp(min=1e-20)
        g = 0.5 * (zeta_p ** (2.0 / 3) + zeta_m ** (2.0 / 3))
        t2 = ((np.pi / 96) ** (2.0 / 3)) * sigma_tot * rs / (g * n_tot).square()
        t2_up = ((np.pi / 48) ** (2.0 / 3)) * sigma[0] * rs_up / n_up.square()
        t2_dn = ((np.pi / 48) ** (2.0 / 3)) * sigma[2] * rs_dn / n_dn.square()
        sigma_diff = (
            n_dn.square() * sigma[0]
            - 2.0 * n_up * n_dn * sigma[1]
            + n_up.square() * sigma[2]
        )
        zi2 = ((9.0 * np.pi / 4) ** (-2.0 / 3)) * rs.square() * sigma_diff / n_tot**4
        z = (sigma_tot / (8.0 * n_tot * tau_tot)).clamp(min=0.0, max=1.0)
        # Compute per-particle energy and total:
        ec = self.get_ec(rs, zeta, zeta_p, zeta_m, g, t2, t2_up, t2_dn, zi2, z)
        E = ((n[0] + n[1]) * ec).sum() * scale_factor
        if requires_grad:
            E.backward()  # updates n.grad, sigma.grad and tau.grad
        return E


class _C_TPSS(torch.nn.Module):
    """Internal JIT-friendly implementation of TPSS correlation."""

    gamma: torch.jit.Final[float]
    rev: torch.jit.Final[bool]
    polarized: torch.jit.Final[bool]

    def __init__(self, SpinInterpolate: type, rev: bool, polarized: bool):
        super().__init__()
        self.ec_pw = SpinInterpolate(_C_PW)
        self.gamma = (1.0 - np.log(2.0)) / (np.pi**2)
        self.rev = rev
        self.polarized = polarized

    def _c_pbe(
        self, rs: torch.Tensor, zeta: torch.Tensor, g3: torch.Tensor, t2: torch.Tensor
    ) -> torch.Tensor:
        """Compute PBE correlation energy density with TPSS/revTPSS `beta(rs)`."""
        beta0 = 0.06672455060314922
        beta = (
            beta0 * (1.0 + 0.1 * rs) / (1.0 + 0.1778 * rs)
            if self.rev
            else torch.full_like(rs, beta0)
        )
        ec_unif = self.ec_pw(rs, zeta)
        return ec_unif + PW91_H0(self.gamma, beta, g3, t2, ec_unif)

    def forward(
        self,
        rs: torch.Tensor,
        zeta: torch.Tensor,
        zeta_p: torch.Tensor,
        zeta_m: torch.Tensor,
        g: torch.Tensor,
        t2: torch.Tensor,
        t2_up: torch.Tensor,
        t2_dn: torch.Tensor,
        zi2: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        # Compute C(zeta, zi2) (eqns. (13) and (14)):
        C0 = 0.59 if self.rev else 0.53
        if self.polarized:
            C1 = 0.9269 if self.rev else 0.87
            C2 = 0.6225 if self.rev else 0.50
            C3 = 2.1540 if self.rev else 2.26
            zeta2 = zeta.square()
            C_zeta_0 = C0 + zeta2 * (C1 + zeta2 * (C2 + zeta2 * C3))
            C_num = (zeta_p * zeta_m) ** (4.0 / 3)
            C_den = C_num + 0.5 * zi2 * (zeta_p ** (4.0 / 3) + zeta_m ** (4.0 / 3))
            both_zero = torch.logical_and(C_num == 0.0, C_den == 0.0)
            C_num_den = torch.where(
                both_zero, 1.0, C_num / torch.where(both_zero, 1.0, C_den)
            )
            C = C_zeta_0 * C_num_den**4
        else:
            C = torch.full_like(rs, C0)

        # Ingredients for eqn (12):
        ec = self._c_pbe(rs, zeta, g**3, t2)
        g_pol = 2.0 ** (-1.0 / 3)
        g_pol3 = torch.full_like(g, g_pol**3)
        ones = torch.ones_like(zeta)
        rs_up = rs / (g_pol * zeta_p ** (1.0 / 3))
        ec_up = self._c_pbe(rs_up, ones, g_pol3, t2_up)
        if self.polarized:
            rs_dn = rs / (g_pol * zeta_m ** (1.0 / 3))
            ec_dn = self._c_pbe(rs_dn, ones, g_pol3, t2_dn)
            ec_tilde = 0.5 * zeta_p * torch.maximum(
                ec, ec_up
            ) + 0.5 * zeta_m * torch.maximum(ec, ec_dn)
        else:
            ec_tilde = torch.maximum(ec, ec_up)

        # Put together eqns. (11) and (12):
        ec_PKZB = ec * (1.0 + C * z**2) - ec_tilde * z**2 * (1.0 + C)
        d = 2.8
        return ec_PKZB * (1.0 + d * ec_PKZB * z**3)
