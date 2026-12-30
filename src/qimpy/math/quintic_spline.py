"""Generate and evaluate quintic (fifth-order) splines."""

# List exported symbols for doc generation
__all__ = ["get_coeff", "get_poly_coeff", "evaluate", "Interpolator"]

from collections.abc import Sequence
from functools import cache
import math
from typing import overload

import numpy as np
import torch


def get_coeff(samples: torch.Tensor, odd: bool = False) -> torch.Tensor:
    """Compute spline coefficients from uniformly-spaced `samples`.
    By default (`odd=False`), this 1D spline assumes an even mirror-symmetry
    boundary condition at the left end (`x = 0`), as used for radial functions
    of even angular momentum. Pass `odd=True` for an odd (antisymmetric) left
    extension (`samples[..., 0] = 0`). At the right end, natural boundary
    conditions (zero third and fourth derivatives) are used.

    The output are coefficients to localized 5th order 'blip' functions,
    and will have two extra coefficients on each end since the blip functions
    have a range of two intervals. Any preceding dimensions in `samples`
    are batched over. Specifically, a (..., N) input will result in a
    coefficient output with dimensions (N+4, ...) suitable for use with
    :class:`Interpolator`.
    """
    N = samples.shape[-1]
    from scipy.linalg import solve_banded

    # Set up pentadiagonal system for quintic blip coefficients:
    off1 = 13.0 / 33  # value of quintic blip function one grid point away
    off2 = 1.0 / 66  # value of quintic blip function two grid points away
    band = np.tile(np.array([[off2, off1, 1.0, off1, off2]]).T, (1, N))
    # --- Mirror (even or odd) boundary condition at left end:
    sign = -1.0 if odd else 1.0
    band[2, 1] += sign * off2
    band[1, 1] += sign * off1
    band[0, 2] += sign * off2
    # --- Natural boundary conditions at right end:
    extrap = np.array(((1.0, -3.0, 3.0), (3.0, -8.0, 6.0)))
    band[(3, 2, 1), (-3, -2, -1)] += off2 * extrap[0]
    band[(4, 3, 2), (-3, -2, -1)] += (off1, off2) @ extrap

    # Solve system (flatten any batch dims here):
    samples_np = samples.view(-1, N).to(torch.device("cpu")).numpy()
    if odd:
        samples_np = samples_np.copy()
        samples_np[:, 0] = 0.0
    coeff_np = solve_banded((2, 2), band, samples_np.T)

    # Pad boundaries:
    coeff_np = np.vstack(
        (
            sign * coeff_np[2:0:-1],  # even/odd mirror B.C.
            coeff_np,
            extrap @ coeff_np[-3:],  # extrapolation with natural B.C.
        )
    ).reshape(
        (N + 4,) + samples.shape[:-1]
    )  # un-flatten any batch dims
    return torch.tensor(coeff_np).to(samples.device)


def _poly_powers(t: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return `(1, t, t^2, t^3, t^4, t^5)` using multiplications (avoids `pow`)."""
    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    t5 = t4 * t
    return (torch.ones_like(t), t, t2, t3, t4, t5)


def _blip_weights(
    x: torch.Tensor, dx: float, deriv: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(interval_index, offsets, blip_poly)` for flattened coordinates `x`."""
    inv_dx = 1.0 / dx
    t = x.reshape(-1) * inv_dx  # dimensionless coordinate (flattened)
    i = torch.floor(t).to(torch.long)  # interval index
    t = t - i  # fractional coordinate within interval
    BLIP_TO_POLY = _get_blip_to_poly(x.device).to(t.dtype)
    powers = torch.arange(6, device=x.device, dtype=torch.long)[None, :]
    t_pows = _poly_powers(t)
    if deriv:
        assert 0 < deriv < 5
        inv_dx_d = inv_dx**deriv
        cols = [
            (math.perm(k, deriv) * inv_dx_d) * t_pows[k - deriv]
            for k in range(deriv, 6)
        ]
        f = torch.stack(cols, dim=-1) @ BLIP_TO_POLY[deriv:]
    else:
        f = torch.stack(t_pows, dim=-1) @ BLIP_TO_POLY
    return i[:, None], powers, f


def get_poly_coeff(coeff: torch.Tensor) -> torch.Tensor:
    """Convert quintic blip `coeff` into per-interval polynomial coefficients ``(..., 6)``."""
    BLIP_TO_POLY = _get_blip_to_poly(coeff.device).to(coeff.dtype)
    return coeff.unfold(0, 6, 1) @ BLIP_TO_POLY.T


@overload
def evaluate(
    x: torch.Tensor, dx: float, coeff: torch.Tensor, deriv: int = 0
) -> torch.Tensor: ...


@overload
def evaluate(
    x: torch.Tensor, dx: float, coeff: torch.Tensor, deriv: Sequence[int]
) -> tuple[torch.Tensor, ...]: ...


def evaluate(
    x: torch.Tensor,
    dx: float,
    coeff: torch.Tensor,
    deriv: int | Sequence[int] = 0,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Evaluate quintic spline directly at dynamic `x` without sparse matrix setup.

    When `deriv` is a sequence of derivative orders (each in ``0..4``), shared index
    arithmetic and polynomial coefficient gathers are reused across all orders.
    """
    single = isinstance(deriv, int)
    derivs = (deriv,) if single else tuple(deriv)
    for d in derivs:
        assert 0 <= d < 5

    inv_dx = 1.0 / dx
    t = x.reshape(-1) * inv_dx
    i = torch.floor(t).to(torch.long)
    t = t - i

    poly = get_poly_coeff(coeff)  # (n_intervals, *batch, 6)
    is_1d = coeff.ndim == 1
    if is_1d:
        p_cols = poly[i].unbind(dim=-1)
        t_eval = t
    else:
        p_cols = poly.flatten(1, -2)[i].unbind(dim=-1)
        t_eval = t[:, None]

    out_shape = x.shape if is_1d else (coeff.shape[1:] + x.shape)
    results: list[torch.Tensor] = []
    for d in derivs:
        acc = math.perm(5, d) * p_cols[5]
        for k in range(4, d - 1, -1):
            acc = acc * t_eval + math.perm(k, d) * p_cols[k]
        if d:
            acc = acc * (inv_dx**d)
        results.append((acc if is_1d else acc.T).reshape(out_shape))
    return results[0] if single else tuple(results)


class Interpolator:
    """Interpolate by evaluating quintic blip functions.
    Create Interpolator object for a set of points to calculate for,
    and then use it with any blip coefficients generated with same spacing.
    Typical usage:

    .. code-block:: python

        y_coeff = get_coeff(y_samples)  # convert samples to blip coefficients
        interp = Interpolator(x, dx)  # create interpolator for points x
        y = interp(y_coeff)  # interpolate y_samples at locations x
    """

    _shape: tuple[int, ...]  #: Dimensions of x to reproduced at output
    _mat: torch.Tensor  #: internal sparse matrix used for interpolation

    def __init__(
        self, x: torch.Tensor, dx: float, deriv: int = 0, need_grad=False
    ) -> None:
        """Initialize interpolator for evaluating at points `x`. Here `dx` is
        the spacing between coefficients that this will be used with later.
        Optionally, initialize to calculate derivative of order `deriv`
        (must be <= 4, since quintic splines are :math:`C^4` continuous).
        If gradient propagation with respect to the interpolation is required,
        set `need_grad` to True in order to initialize the transpose transformation.
        """
        self._shape = x.shape  # remember shape before flattening below
        i, powers, f = _blip_weights(x, dx, deriv)
        # Construct the sparse matrix interpolator:
        n_x = i.shape[0]
        indices = torch.empty((2, n_x, 6), dtype=torch.long, device=x.device)
        indices[0] = torch.arange(n_x, device=x.device)[:, None]
        indices[1] = i + powers  # fetch 6 adjacent coefficients for each
        mat = torch.sparse_coo_tensor(indices.flatten(1), f.flatten(), device=x.device)
        self._mat = mat.to_sparse_csr()
        if need_grad:
            self._mat_T = mat.t().to_sparse_csr()

    def __call__(self, coeff: torch.Tensor) -> torch.Tensor:
        """Apply interpolation to specified coefficients."""
        n_coeff_needed = self._mat.shape[1]
        assert n_coeff_needed <= coeff.shape[0]
        if len(coeff.shape) == 1:
            return (self._mat @ coeff[:n_coeff_needed]).view(self._shape)
        else:
            result = (self._mat @ coeff[:n_coeff_needed].flatten(1).contiguous()).T
            return result.view(coeff.shape[1:] + self._shape)

    def grad(self, values: torch.Tensor) -> torch.Tensor:
        """Gradient propagation corresponding to the interpolation."""
        n_x, n_coeff_needed = self._mat.shape
        batch_shape = values.shape[: values.dim() - len(self._shape)]
        n_batch = int(np.prod(batch_shape))
        result = self._mat_T @ values.reshape(n_batch, n_x).T.contiguous()
        return result.view((n_coeff_needed,) + batch_shape)


@cache
def _get_blip_to_poly(device: torch.device) -> torch.Tensor:
    return (1.0 / 66) * torch.tensor(
        [
            [+1.0, 26.0, 66.0, 26.0, 1.0, 0.0],
            [-5.0, -50.0, 0.0, 50.0, 5.0, 0.0],
            [+10.0, 20.0, -60.0, 20.0, 10.0, 0.0],
            [-10.0, 20.0, 0.0, -20.0, 10.0, 0.0],
            [+5.0, -20.0, 30.0, -20.0, 5.0, 0.0],
            [-1.0, 5.0, -10.0, 10.0, -5.0, 1.0],
        ],
        device=device,
        dtype=torch.double,
    )
