"""Internal GGA implementations."""

# List exported symbols for doc generation
__all__ = ["x_pbe", "x_wpbe", "c_pbe"]

import numpy as np
import torch

from qimpy import rc
from .functional import Functional
from .lda import get_rs, _C_PW, SpinInterpolate1, SpinInterpolate3


def x_pbe(sol: bool, scale_factor: float = 1.0) -> Functional:
    """Create PBE/PBEsol exchange functional."""
    return Functional(
        name=f'PBE{"sol" if sol else ""} GGA exchange',
        has_exchange=True,
        needs_sigma=True,
        scale_factor=scale_factor,
        _apply=rc.compile(SpinScaled(_X_PBE, sol)),
    )


def x_wpbe(omega: float = 0.11, scale_factor: float = 1.0) -> Functional:
    """Create short-ranged omega-PBE GGA exchange functional."""
    return Functional(
        name=f"wPBE (omega={omega:g}) short-range GGA exchange",
        has_exchange=True,
        needs_sigma=True,
        scale_factor=scale_factor,
        _apply=rc.compile(SpinScaled(_X_wPBE, omega)),
    )


def c_pbe(sol: bool, scale_factor: float = 1.0) -> Functional:
    """Create PBE/PBEsol correlation functional."""
    return Functional(
        name=f'PBE{"sol" if sol else ""} GGA correlation',
        has_correlation=True,
        needs_sigma=True,
        scale_factor=scale_factor,
        _apply=rc.compile(SpinUnpolarized(_C_PBE, SpinInterpolate1, sol)),
        _apply_spin=rc.compile(SpinPolarized(_C_PBE, SpinInterpolate3, sol)),
    )


# ----- Internal exchange/kinetic implementations -----


class SpinScaled(torch.nn.Module):
    """Common wrapper for spin-scaled (exchange-like) GGA functionals."""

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
        n_safe = n.clamp(min=1e-20)
        rs = ((n_spins * 4.0 * np.pi / 3.0) * n_safe) ** (-1.0 / 3)  # rs for each spin
        s2 = ((18.0 * np.pi) ** (-2.0 / 3)) * sigma[::2] * (rs / n_safe).square()
        e = self.compute(rs, s2)
        E = (e * n).sum() * scale_factor
        if requires_grad:
            E.backward()  # updates n.grad and sigma.grad
        return E


def get_e_slater(rs: torch.Tensor) -> torch.Tensor:
    """Compute per-particle slater exchange energy."""
    return (-0.75 * ((1.5 / np.pi) ** (2.0 / 3))) / rs


class _X_PBE(torch.nn.Module):
    """Internal JIT-friendly implementation of PBE/PBEsol exchange."""

    mu: torch.jit.Final[float]

    def __init__(self, sol: bool) -> None:
        super().__init__()
        self.mu = 10.0 / 81 if sol else 0.2195149727645171

    def forward(self, rs: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        kappa = 0.804
        F = (1.0 + kappa) - kappa / (1.0 + (self.mu / kappa) * s2)  # GGA enhancement
        return F * get_e_slater(rs)


class _X_wPBE(torch.nn.Module):
    """Short-ranged omega-PBE exchange using the Perdew-Ernzerhof (1998) hole."""

    omega: torch.jit.Final[float]
    _A: torch.jit.Final[float]
    _B: torch.jit.Final[float]
    _C: torch.jit.Final[float]
    _D: torch.jit.Final[float]
    _ERFC_ARG_PREFAC: torch.jit.Final[float]
    _G_SQRT_ARG: torch.jit.Final[float]
    _G_SQRT_PI_COEFF: torch.jit.Final[float]
    _SQRT_A: torch.jit.Final[float]
    _CHUNK_SIZE: torch.jit.Final[int]

    def __init__(self, omega: float = 0.11) -> None:
        super().__init__()
        self.omega = omega
        # Parametrization of the PBE exchange hole (J. Chem. Phys. 109, 3313 (1998)):
        self._A = 1.0161144
        self._B = -0.37170836
        self._C = -0.077215461
        self._D = 0.57786348
        self._ERFC_ARG_PREFAC = omega * ((4.0 / (9.0 * np.pi)) ** (1.0 / 3))
        self._G_SQRT_ARG = float(np.sqrt(2.25 / self._A))
        self._G_SQRT_PI_COEFF = float(0.8 * np.sqrt(np.pi))
        self._SQRT_A = float(np.sqrt(self._A))
        self._CHUNK_SIZE = 16384

        # Log-space trapezoidal quadrature for the 1/y hole integral
        # int_0^inf A * (exp(-D y^2) - 1/(1 + c y^2)) / y * exp(-h y^2) * erfc(nu y) dy:
        c = (4.0 / 9.0) * self._A
        t = torch.linspace(-6.5, 8.5, 56, dtype=torch.double)
        dt = 15.0 / 55
        y = torch.exp(t)
        y2 = y.square()
        w = (
            dt
            * self._A
            * (
                (c * torch.exp(-self._D * y2) + torch.expm1(-self._D * y2) / y2)
                / (1.0 + c * y2)
                * y2
            )
        )
        w[0] *= 0.5
        w[-1] *= 0.5
        self.register_buffer("_y", y)
        self.register_buffer("_y2", y2)
        self.register_buffer("_w_quad", w)

    def forward(self, rs: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        # Smoothly cap dimensionless gradient s above 1 at s_max (matching Heyd / LibXC):
        s_in = s2.clamp(min=1e-30).sqrt()
        s_max = 8.572844
        s_smooth = s_max - torch.nn.functional.softplus(s_max - s_in)
        s = torch.where(s2 > 1.0, s_smooth, s_in)
        s2_c = torch.where(s2 > 1.0, s.square(), s2)

        # Evaluate PBE hole shape parameters h(s), sqrt(h(s)), f(s), and g(s):
        H_a1, H_a2, H_a3, H_a4, H_a5 = (
            0.00979681,
            0.0410834,
            0.187440,
            0.00120824,
            0.0347188,
        )
        h_num_factor = H_a1 + s2_c * H_a2
        h_den = 1.0 + s2_c.square() * (H_a3 + s * H_a4 + s2_c * H_a5)
        h = s2_c.square() * h_num_factor / h_den
        sqrt_h = s2_c * (h_num_factor / h_den).sqrt()  # zero singularity at s2 == 0
        f = self._C - 0.5 * h - s2_c / 27.0
        Dph = self._D + h
        g_erfcx = torch.special.erfcx(self._G_SQRT_ARG * sqrt_h)
        g = -Dph * (
            0.4 * f
            + Dph
            * (
                (4.0 / 15) * self._B
                + Dph
                * (
                    (8.0 / 15) * self._A
                    + Dph.sqrt()
                    * self._G_SQRT_PI_COEFF
                    * (1.0 - self._SQRT_A * g_erfcx)
                )
            )
        )

        # Closed-form polynomial * Gaussian * erfc(nu * y) integrals (cancellation-free):
        nu = self._ERFC_ARG_PREFAC * rs
        S = (Dph + nu.square()).sqrt()
        BpS = nu + S
        I1_gauss = 0.5 / (S * BpS)
        I3_gauss = (nu + 2.0 * S) / (4.0 * S.pow(3) * BpS.square())
        I5_gauss = (3.0 * nu.square() + 9.0 * nu * S + 8.0 * S.square()) / (
            8.0 * S.pow(5) * BpS.pow(3)
        )

        # Quadrature for the non-Gaussian 1/y hole component in bounded memory chunks:
        h_flat = h.reshape(-1)
        nu_flat = nu.reshape(-1)
        y = self._y.to(rs.device)
        y2 = self._y2.to(rs.device)
        w_quad = self._w_quad.to(rs.device)
        I1_parts: list[torch.Tensor] = []
        for i_start in range(0, h_flat.shape[0], self._CHUNK_SIZE):
            i_stop = i_start + self._CHUNK_SIZE
            hc = h_flat[i_start:i_stop, None]
            nuc = nu_flat[i_start:i_stop, None]
            I1_parts.append(
                (w_quad * torch.exp(-hc * y2) * torch.erfc(nuc * y)).sum(dim=-1)
            )
        I_1y = torch.cat(I1_parts).reshape(rs.shape)

        I_tot = I_1y + self._B * I1_gauss + f * I3_gauss + g * I5_gauss
        return (-8.0 / 9) * get_e_slater(rs) * I_tot


# ----- Internal correlation implementations -----


class SpinUnpolarized(torch.nn.Module):
    """Unpolarized GGA correlation wrapper."""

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
        # Compute dimensionless parameters of correlation functionals:
        n_tot = n[0].clamp(min=1e-20)
        rs = get_rs(n_tot)
        zeta = torch.zeros_like(rs)
        g = torch.ones_like(rs)
        sigma_tot = sigma[0]
        t2 = ((np.pi / 96) ** (2.0 / 3)) * sigma_tot * rs / n_tot.square()
        # Compute energy:
        E = (n[0] * self.get_ec(rs, zeta, g, t2)).sum() * scale_factor
        if requires_grad:
            E.backward()  # updates n.grad and sigma.grad
        return E


class SpinPolarized(torch.nn.Module):
    """Polarized GGA correlation wrapper."""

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
        # Compute dimensionless parameters of correlation functionals:
        n_up, n_dn = n.clamp(min=1e-20).unbind(0)
        n_tot = n_up + n_dn
        rs = get_rs(n_tot)
        zeta = (n_up - n_dn) / n_tot
        zeta_p = (2.0 * n_up / n_tot).clamp(min=1e-20)
        zeta_m = (2.0 * n_dn / n_tot).clamp(min=1e-20)
        g = 0.5 * (zeta_p ** (2.0 / 3) + zeta_m ** (2.0 / 3))
        sigma_tot = sigma[0] + 2 * sigma[1] + sigma[2]
        t2 = ((np.pi / 96) ** (2.0 / 3)) * sigma_tot * rs / (g * n_tot).square()
        # Compute per-particle energy and total:
        E = ((n[0] + n[1]) * self.get_ec(rs, zeta, g, t2)).sum() * scale_factor
        if requires_grad:
            E.backward()  # updates n.grad and sigma.grad
        return E


def PW91_H0(
    gamma: float,
    beta: float | torch.Tensor,
    g3: torch.Tensor,
    t2: torch.Tensor,
    ec_unif: torch.Tensor,
) -> torch.Tensor:
    """H0 function (equations 13, 14) of PW91.
    Same as the H function (equations 7, 8) of PBE.
    Using a mixed notation, picking the shortest of both references: using g
    from PW91 (phi in PBE) and gamma from PBE (beta^2/(2*alpha) in PW91).
    """
    beta_by_gamma = (
        beta / gamma
        if isinstance(beta, torch.Tensor)
        else torch.full((), beta / gamma, dtype=ec_unif.dtype, device=ec_unif.device)
    )
    At2 = t2 * beta_by_gamma / torch.expm1(-ec_unif / (gamma * g3))
    frac = (1.0 + At2) / (1.0 + At2 * (1.0 + At2))
    return gamma * g3 * (1.0 + beta_by_gamma * t2 * frac).log()


class _C_PBE(torch.nn.Module):
    """Internal JIT-friendly implementation of PBE/PBEsol correlation."""

    beta: torch.jit.Final[float]
    gamma: torch.jit.Final[float]

    def __init__(self, SpinInterpolate: type, sol: bool):
        super().__init__()
        self.ec_pw = SpinInterpolate(_C_PW)
        self.beta = 0.046 if sol else 0.06672455060314922
        self.gamma = (1.0 - np.log(2.0)) / (np.pi**2)

    def forward(
        self, rs: torch.Tensor, zeta: torch.Tensor, g: torch.Tensor, t2: torch.Tensor
    ) -> torch.Tensor:
        ec_unif = self.ec_pw(rs, zeta)  # underlying LDA correlation
        return ec_unif + PW91_H0(self.gamma, self.beta, g**3, t2, ec_unif)
