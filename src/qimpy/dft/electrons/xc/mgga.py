"""Internal meta-GGA implementations."""

# List exported symbols for doc generation
__all__ = ["x_tpss", "c_tpss", "x_scan", "c_scan"]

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


_SCAN_LABELS = {"scan": "SCAN", "rscan": "rSCAN", "r2scan": "r2SCAN"}


def x_scan(variant: str = "r2scan", scale_factor: float = 1.0) -> Functional:
    """Create SCAN/rSCAN/r2SCAN exchange functional."""
    label = _SCAN_LABELS[variant]
    return Functional(
        name=f"{label} MGGA exchange",
        has_exchange=True,
        needs_sigma=True,
        needs_tau=True,
        scale_factor=scale_factor,
        _apply=torch.jit.script(SpinScaled(_X_SCAN, variant)),
    )


def c_scan(variant: str = "r2scan", scale_factor: float = 1.0) -> Functional:
    """Create SCAN/rSCAN/r2SCAN correlation functional."""
    label = _SCAN_LABELS[variant]
    return Functional(
        name=f"{label} MGGA correlation",
        has_correlation=True,
        needs_sigma=True,
        needs_tau=True,
        scale_factor=scale_factor,
        _apply=torch.jit.script(_C_SCAN(variant, False)),
        _apply_spin=torch.jit.script(_C_SCAN(variant, True)),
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


# ----- Internal SCAN/rSCAN/r2SCAN implementations -----


_CX_RSCAN = (
    1.0,
    -0.667,
    -0.4445555,
    -0.663086601049,
    1.451297044490,
    -0.887998041597,
    0.234528941479,
    -0.023185843322,
)
_CC_RSCAN = (
    1.0,
    -0.64,
    -0.4352,
    -1.535685604549,
    3.061560252175,
    -1.915710236206,
    0.516884468372,
    -0.051848879792,
)


def _scan_alpha(
    tau_diff_over_tau_unif: torch.Tensor,
    tau_w_over_tau_unif: torch.Tensor,
    tau_unif: torch.Tensor,
    variant: str,
) -> torch.Tensor:
    """Compute SCAN/rSCAN/r2SCAN iso-orbital indicator `alpha`."""
    if variant == "rscan":
        alpha_raw = tau_diff_over_tau_unif / (1.0 + 1e-4 / tau_unif)
        return (alpha_raw**3) / (alpha_raw.square() + 1e-3)
    if variant == "r2scan":
        return tau_diff_over_tau_unif / (1.0 + 1e-3 * tau_w_over_tau_unif)
    return tau_diff_over_tau_unif


def _scan_f(
    alpha: torch.Tensor,
    poly: tuple[float, float, float, float, float, float, float, float],
    c1: float,
    c2: float,
    d: float,
    regularized: bool,
) -> torch.Tensor:
    """Compute SCAN/rSCAN/r2SCAN switching function `f(alpha)`."""
    f_gt = -d * torch.exp(c2 / (1.0 - alpha).clamp(max=-1e-12))
    if regularized:
        f_poly = ((poly[7] * alpha + poly[6]) * alpha + poly[5]) * alpha + poly[4]
        f_poly = ((f_poly * alpha + poly[3]) * alpha + poly[2]) * alpha + poly[1]
        f_poly = f_poly * alpha + poly[0]
        return torch.where(alpha <= 2.5, f_poly, f_gt)
    f_lt = torch.exp(-c1 * alpha / (1.0 - alpha).clamp(min=1e-12))
    return torch.where(
        alpha < 1.0 - 1e-12,
        f_lt,
        torch.where(alpha > 1.0 + 1e-12, f_gt, 0.0),
    )


class _X_SCAN(torch.nn.Module):
    """Internal JIT-friendly implementation of SCAN/rSCAN/r2SCAN exchange."""

    variant: torch.jit.Final[str]
    regularized: torch.jit.Final[bool]
    poly: torch.jit.Final[tuple[float, float, float, float, float, float, float, float]]
    dfx1: torch.jit.Final[float]

    def __init__(self, variant: str) -> None:
        super().__init__()
        self.variant = variant
        self.regularized = variant != "scan"
        self.poly = _CX_RSCAN
        self.dfx1 = sum(k * c for k, c in enumerate(_CX_RSCAN) if k >= 1)

    def forward(
        self,
        rs: torch.Tensor,
        s2: torch.Tensor,
        z: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        p = s2.clamp(min=0.0)
        tau_unif = (
            (0.3 * ((3.0 * np.pi**2) ** (2.0 / 3)) * ((0.75 / np.pi) ** (5.0 / 3)))
            / (rs**5)
            if self.variant == "rscan"
            else rs
        )
        alpha = _scan_alpha(
            (5.0 / 3) * y * (1.0 - z), (5.0 / 3) * y * z, tau_unif, self.variant
        )
        fx = _scan_f(alpha, self.poly, 0.667, 0.8, 1.24, self.regularized)

        mu_AK = 10.0 / 81
        k1 = 0.065
        k0 = 0.174
        if self.variant == "r2scan":
            C_eta = 20.0 / 27 + 1e-3 * (5.0 / 3)
            C2 = k0 * self.dfx1
            dp2 = 0.361
            x = (C_eta * C2 * torch.exp(-p.square() / (dp2**4)) + mu_AK) * p
        else:
            b2 = (5913.0 / 405000) ** 0.5
            b1 = (511.0 / 13500) / (2.0 * b2)
            b3 = 0.5
            b4 = (mu_AK**2) / k1 - 1606.0 / 18225 - b1**2
            one_m_a = 1.0 - alpha
            x = (
                mu_AK * p
                + b4 * p.square() * torch.exp(-abs(b4) * p / mu_AK)
                + (b1 * p + b2 * one_m_a * torch.exp(-b3 * one_m_a.square())).square()
            )

        hx0 = 1.0 + k0
        hx1 = 1.0 + k1 - k1 / (1.0 + x / k1)
        gx = torch.where(
            p > 1e-16,
            1.0 - torch.exp(-4.9479 * p.clamp(min=1e-16) ** (-0.25)),
            1.0,
        )
        Fx = (hx1 + fx * (hx0 - hx1)) * gx
        return Fx * get_e_slater(rs)


class _C_SCAN(torch.nn.Module):
    """Internal JIT-friendly implementation of SCAN/rSCAN/r2SCAN correlation."""

    variant: torch.jit.Final[str]
    regularized: torch.jit.Final[bool]
    polarized: torch.jit.Final[bool]
    gamma: torch.jit.Final[float]
    poly: torch.jit.Final[tuple[float, float, float, float, float, float, float, float]]
    dfc1: torch.jit.Final[float]

    def __init__(self, variant: str, polarized: bool) -> None:
        super().__init__()
        self.ec_pw = SpinInterpolate3(_C_PW)
        self.variant = variant
        self.regularized = variant != "scan"
        self.polarized = polarized
        self.gamma = (1.0 - np.log(2.0)) / (np.pi**2)
        self.poly = _CC_RSCAN
        self.dfc1 = sum(k * c for k, c in enumerate(_CC_RSCAN) if k >= 1)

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
        if self.polarized:
            n_up, n_dn = n.clamp(min=1e-20).unbind(0)
            n_tot = n_up + n_dn
            zeta = (n_up - n_dn) / n_tot
            zeta_p = (2.0 * n_up / n_tot).clamp(min=1e-20)
            zeta_m = (2.0 * n_dn / n_tot).clamp(min=1e-20)
            sigma_tot = sigma[0] + 2.0 * sigma[1] + sigma[2]
            tau_tot = (tau[0] + tau[1]).clamp(min=1e-20)
            ds = 0.5 * (zeta_p ** (5.0 / 3) + zeta_m ** (5.0 / 3))
            dx = 0.5 * (zeta_p ** (4.0 / 3) + zeta_m ** (4.0 / 3))
            phi = 0.5 * (zeta_p ** (2.0 / 3) + zeta_m ** (2.0 / 3))
        else:
            n_tot = n[0].clamp(min=1e-20)
            zeta = torch.zeros_like(n_tot)
            sigma_tot = sigma[0]
            tau_tot = tau[0].clamp(min=1e-20)
            ds = torch.ones_like(n_tot)
            dx = ds
            phi = ds

        rs = get_rs(n_tot)
        p = (
            sigma_tot / (4.0 * ((3.0 * np.pi**2) ** (2.0 / 3)) * (n_tot ** (8.0 / 3)))
        ).clamp(min=0.0)
        tau_w = (sigma_tot / (8.0 * n_tot)).clamp(min=0.0)
        tau_unif0 = (0.3 * ((3.0 * np.pi**2) ** (2.0 / 3))) * (n_tot ** (5.0 / 3))
        tau_unif = ds * tau_unif0
        alpha = _scan_alpha(
            (tau_tot - tau_w).clamp(min=0.0) / tau_unif,
            tau_w / tau_unif,
            tau_unif0,
            self.variant,
        )
        fc = _scan_f(alpha, self.poly, 0.64, 1.5, 0.7, self.regularized)

        # Single-orbital correlation limit ec0:
        b1c = 0.0285764
        b2c = 0.0889
        b3c = 0.125541
        sqrt_rs = torch.sqrt(rs)
        den0 = 1.0 + b2c * sqrt_rs + b3c * rs
        ec_lda0 = -b1c / den0
        gc = (1.0 - 2.363 * (dx - 1.0)) * (1.0 - zeta**12) if self.polarized else ds
        chi_inf = 0.12802585262625815
        w0 = torch.expm1(-ec_lda0 / b1c)
        g_inf = (1.0 + 4.0 * chi_inf * p) ** (-0.25)
        H0 = b1c * torch.log1p(w0 * (1.0 - g_inf))
        ec0 = (ec_lda0 + H0) * gc

        # Uniform-gas / slowly varying correlation limit ec1:
        if self.variant == "r2scan":
            ec_p, rs_p = self.ec_pw.compute_para.with_deriv(rs)
            ec_f, rs_f = self.ec_pw.compute_ferro.with_deriv(rs)
            ec_s, rs_s = self.ec_pw.compute_stiff.with_deriv(rs)
            ec_lsda1 = self.ec_pw._interp(zeta, ec_p, ec_f, ec_s)
            rs_dec_lsda1 = self.ec_pw._interp(zeta, rs_p, rs_f, rs_s)
        else:
            ec_lsda1 = self.ec_pw(rs, zeta)
            rs_dec_lsda1 = rs  # unused

        beta_mb = 0.06672455060314922
        beta = beta_mb * (1.0 + 0.1 * rs) / (1.0 + 0.1778 * rs)
        phi3 = phi**3
        w1 = torch.expm1(-ec_lsda1 / (self.gamma * phi3))
        A = beta / (self.gamma * w1)
        t2 = (
            ((np.pi / 96.0) ** (2.0 / 3))
            * sigma_tot.clamp(min=0.0)
            * rs
            / (phi * n_tot).square()
        )
        y = A * t2
        if self.variant == "r2scan":
            rs_dec_lda0 = b1c * (0.5 * b2c * sqrt_rs + b3c * rs) / den0.square()
            diff_e = ec_lda0 * gc - ec_lsda1
            rs_ddiff_e = rs_dec_lda0 * gc - rs_dec_lsda1
            dp2 = 0.361
            y = y + (
                (self.dfc1 / (27.0 * self.gamma * ds * phi3 * w1))
                * (45.0 * 1e-3 * diff_e - 20.0 * rs_ddiff_e)
                * p
                * torch.exp(-p.square() / (dp2**4))
            )

        g_at2 = (1.0 + 4.0 * y).clamp(min=1e-12) ** (-0.25)
        H1 = self.gamma * phi3 * torch.log1p(w1 * (1.0 - g_at2))
        ec1 = ec_lsda1 + H1

        ec = ec1 + fc * (ec0 - ec1)
        E = ((n[0] + n[1]) * ec if self.polarized else n[0] * ec).sum() * scale_factor
        if requires_grad:
            E.backward()  # updates n.grad, sigma.grad and tau.grad
        return E
