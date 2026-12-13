"""Calculate special functions (beyond those in `torch.special`)."""

# List exported symbols for doc generation
__all__ = [
    "jl_by_xl",
    "TWO_BY_SQRT_PI",
    "erf_by_x",
    "erf_by_x_prime_by_x",
    "expm1_by_x",
    "expm1_by_x_prime",
]

import torch
from torch.special import erf
import numpy as np


def jl_by_xl(l_max: int, x: torch.Tensor) -> torch.Tensor:
    """Compute spherical bessel functions j_l(x)/x^l for each l <= l_max.
    This is optimized to calculate j_l up to l = 6 efficiently combining
    recursion relations and Taylor expansions to achieve both absolute
    and relative errors < 1e-15 for all x. (The errors will grow beyond
    l = 6 due to instability of the efficient recursion relation chosen,
    so do not use this routine for higher l without testing.)
    """
    result = torch.empty((l_max + 1,) + x.shape, dtype=x.dtype, device=x.device)
    taylor_prefac = 1.0
    for l in range(l_max + 1):
        result_l = result[l]
        x_cut = 1.0 + 0.7 * l  # cutoff for Taylor expansion

        # Taylor series for small x:
        sel = torch.where(x <= x_cut)
        x_sel = x[sel]
        taylor_prefac /= 2 * l + 1
        term = torch.full_like(x_sel, taylor_prefac)  # first non-zero term
        series = term.clone().detach()
        x_sq_sel = x_sel.square()
        for i in range(1, 9 + 2 * l):
            term *= x_sq_sel * (-0.25 / (i * (i + l + 0.5)))
            series += term
        result_l[sel] = series

        # Trigonometric formula for larger x:
        sel = torch.where(x > x_cut)
        x_sel = x[sel]
        if l == 0:
            result_l[sel] = torch.sin(x_sel) / x_sel  # j_0(x)
        elif l == 1:
            result_l[sel] = (result[0][sel] - torch.cos(x_sel)) / x_sel.square()
        else:
            result_l[sel] = ((2 * l - 1) * result[l - 1][sel] - result[l - 2][sel]) / (
                x_sel.square()
            )  # j_l/x^l by recursion for l>1
    return result


TWO_BY_SQRT_PI = 2 / np.sqrt(np.pi)


def erf_by_x(x: torch.Tensor) -> torch.Tensor:
    """Compute erf(x)/x with x ~ 0 handled properly."""
    return torch.where(x == 0.0, TWO_BY_SQRT_PI, erf(x) / x)


def erf_by_x_prime_by_x(x: torch.Tensor) -> torch.Tensor:
    """Compute (1/x) d(erf(x)/x)/dx with x ~ 0 handled properly."""
    x_sq = x.square()
    result = (TWO_BY_SQRT_PI * x * torch.exp(-x_sq) - erf(x)) / (x * x_sq)

    # Replace by Taylor series for small x:
    sel = torch.where(x_sq < 1.0e-8)
    result[sel] = TWO_BY_SQRT_PI * (-2 / 3)
    return result


def expm1_by_x(x: torch.Tensor) -> torch.Tensor:
    """Compute (exp(x) - 1)/x with x ~ 0 handled properly."""
    return torch.where(x == 0.0, 1.0, torch.expm1(x) / x)


def expm1_by_x_prime(x: torch.Tensor) -> torch.Tensor:
    """Compute d((exp(x) - 1)/x)/dx with x ~ 0 handled properly."""
    result = (1 + expm1_by_x(x) * (x - 1)) / x

    # Replace by Taylor series for small x:
    sel = torch.where(x.abs() < 1.0e-4)
    x_sel = x[sel]
    result[sel] = 0.5 + x_sel * (1 / 3 + x_sel * (1 / 8))
    return result
