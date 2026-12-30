from __future__ import annotations
from typing import Any, Literal, get_args
from collections.abc import Sequence
import math

import numpy as np
import torch

from qimpy import log, rc
from qimpy.grid import Embedder, FieldC, FieldG, FieldH, FieldR, FieldType, Grid
from qimpy.lattice import Lattice
from qimpy.math import special
from ._cached import KernelCached
from ._isolated import KernelIsolated, KernelSpherical
from ._periodic import EwaldPeriodic, KernelPeriodic, get_mesh
from ._slab import EwaldSlab, KernelSlab
from ._wire import EwaldWire, KernelCylindrical, KernelWire

Regularization = Literal[
    "wigner-seitz-truncated",
    "spherical-truncated",
    "auxiliary-function",
    "probe-charge-ewald",
    "none",
]

_AUX_LEG_X, _AUX_LEG_W = np.polynomial.legendre.leggauss(15)


class ExchangeKernel:
    """Regularized Coulomb kernel for exact-exchange pair densities."""

    grid: Grid  #: Wavefunction grid (before any embedding)
    k_size: tuple[int, int, int]  #: Full k-mesh dimensions
    regularization: Regularization  #: Regularization or truncation scheme
    omega: float  #: Range-separation parameter (0 for unscreened)
    embed: bool  #: Whether to embed non-periodic directions
    analytic: bool  #: Whether Coulomb uses analytic truncation
    radius: float  #: Explicit truncation radius if non-zero
    embedder: Embedder | None  #: Optional embedding to expanded grid
    kernel: KernelCached  #: Underlying reciprocal-space kernel
    _cached_Gbasis: torch.Tensor | None
    _v0_Gbasis: torch.Tensor | None
    _v0_corr: float
    _v0_stress_corr: torch.Tensor | None

    def __init__(
        self,
        *,
        grid: Grid,
        k_size: Sequence[int] = (1, 1, 1),
        regularization: Regularization = "wigner-seitz-truncated",
        omega: float = 0.0,
        embed: bool = False,
        analytic: bool = False,
        radius: float = 0.0,
    ) -> None:
        """Initialize regularized exchange kernel for `grid` and `k_size`."""
        valid = get_args(Regularization)
        if regularization not in valid:
            raise ValueError(
                f"Invalid exchange regularization {regularization!r}; expected one of {valid}"
            )
        self.grid = grid
        self.k_size = (int(k_size[0]), int(k_size[1]), int(k_size[2]))
        self.regularization = regularization
        self.omega = float(omega)
        self.embed = bool(embed)
        self.analytic = bool(analytic)
        self.radius = float(radius)
        self._v0_corr = 0.0
        self._v0_stress_corr = None
        omega_str = f", omega: {self.omega:g}" if self.omega else ""
        log.info(
            f"\nInitializing Exact-Exchange kernel"
            f" (regularization: {self.regularization}{omega_str}, embed: {self.embed}):"
        )
        self.update_lattice_dependent(verbose=True)

    def update_lattice_dependent(self, *, verbose: bool = False) -> None:
        """Rebuild embedding and kernel when lattice vectors change."""
        grid = self.grid
        lattice = grid.lattice
        i_periodic = [i for i, p in enumerate(lattice.periodic) if p]
        n_periodic = len(i_periodic)
        if self.regularization == "auxiliary-function" and n_periodic == 0:
            raise ValueError(
                "Auxiliary function regularization requires at least 1 periodic direction."
            )
        if (n_periodic < 3) and (
            self.embed
            or self.regularization
            in ("none", "auxiliary-function", "probe-charge-ewald")
        ):
            for periodic_d, nk_d in zip(lattice.periodic, self.k_size):
                if (not periodic_d) and (nk_d != 1):
                    raise ValueError(
                        "Cannot use k-mesh sampling (>1) along non-periodic axis"
                    )

        if self.embed and (n_periodic < 3):
            self.embedder = Embedder(grid, verbose=verbose, log_prefix="  ")
            grid_kernel = self.embedder.grid_large
        else:
            self.embedder = None
            grid_kernel = grid

        # Truncated cases use spherical/isolated kernels regardless of n_periodic,
        # whereas regularizations use periodic/truncated kernels matching n_periodic:
        if self.regularization == "spherical-truncated":
            self.kernel = KernelSpherical(
                grid_kernel, k_size=self.k_size, match_volume=True, verbose=verbose
            )
        elif self.regularization == "wigner-seitz-truncated":
            self.kernel = KernelIsolated(
                grid_kernel, k_size=self.k_size, verbose=verbose
            )
        elif n_periodic == 3:
            self.kernel = KernelPeriodic(grid_kernel, verbose=verbose)
        elif n_periodic == 2:
            i_dir = 3 - sum(i_periodic)
            self.kernel = KernelSlab(grid_kernel, i_dir, verbose=verbose)
        elif n_periodic == 1:
            i_dir = i_periodic[0]
            if self.analytic and self.regularization == "none" and (not self.omega):
                self.kernel = KernelCylindrical(
                    grid_kernel, i_dir, self.radius, verbose=verbose
                )
            else:
                self.kernel = KernelWire(grid_kernel, i_dir, verbose=verbose)
        else:
            if self.analytic and (not self.omega):
                self.kernel = KernelSpherical(grid_kernel, self.radius, verbose=verbose)
            else:
                self.kernel = KernelIsolated(grid_kernel, verbose=verbose)

        self._v0_corr = 0.0
        self._v0_stress_corr = None
        self._v0_Gbasis = None
        self._cached_Gbasis = lattice.Gbasis

    def get_kernel(
        self,
        *,
        is_complex: bool = False,
        delta_k: Sequence[float] | torch.Tensor | None = None,
        omega: float | None = None,
    ) -> torch.Tensor:
        """Return reciprocal-space kernel including `q=0` regularization."""
        self._sync_lattice()
        omega_val = self.omega if (omega is None) else float(omega)
        kernel = self.kernel.get_kernel(
            is_complex=is_complex, delta_k=delta_k, omega=omega_val
        )
        if self.regularization in ("auxiliary-function", "probe-charge-ewald"):
            _, dk_tensor = KernelCached._normalize_dk(delta_k)
            if (q0_mask := self.kernel._get_q0_mask(dk_tensor, is_complex)) is not None:
                self._ensure_v0(need_stress=False)
                kernel = kernel.clone()
                kernel[q0_mask] += self._v0_corr
        return kernel

    def get_stress_kernel(
        self,
        *,
        is_complex: bool = False,
        delta_k: Sequence[float] | torch.Tensor | None = None,
        omega: float | None = None,
    ) -> torch.Tensor:
        """Return stress kernel including `q=0` regularization derivative."""
        self._sync_lattice()
        omega_val = self.omega if (omega is None) else float(omega)
        stress_kernel = self.kernel.get_stress_kernel(
            is_complex=is_complex, delta_k=delta_k, omega=omega_val
        )
        if self.regularization in ("auxiliary-function", "probe-charge-ewald"):
            _, dk_tensor = KernelCached._normalize_dk(delta_k)
            if (q0_mask := self.kernel._get_q0_mask(dk_tensor, is_complex)) is not None:
                self._ensure_v0(need_stress=True)
                assert self._v0_stress_corr is not None
                stress_kernel = stress_kernel.clone()
                stress_kernel[:, :, q0_mask] += self._v0_stress_corr[:, :, None]
        return stress_kernel

    def __call__(
        self,
        n_pair: FieldType,
        delta_k: Sequence[float] | torch.Tensor | None = None,
    ) -> FieldType:
        """Apply regularized exchange kernel to `n_pair` at wavevector `delta_k`."""
        assert self.grid is n_pair.grid
        self._sync_lattice()
        if self.embedder is not None:
            if n_pair.is_tilde:
                return ~self(~n_pair, delta_k)  # type: ignore
            n_pair_kernel = self.embedder.expand(n_pair)
            kernel_tilde = self.get_kernel(
                is_complex=n_pair_kernel.is_complex, delta_k=delta_k
            )
            return self.embedder.shrink(n_pair_kernel.convolve(kernel_tilde))
        kernel_tilde = self.get_kernel(is_complex=n_pair.is_complex, delta_k=delta_k)
        return n_pair.convolve(kernel_tilde)

    def stress(
        self,
        n_pair1: FieldR | FieldC | FieldH | FieldG,
        n_pair2: FieldR | FieldC | FieldH | FieldG,
        delta_k: Sequence[float] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return kernel-derivative stress tensor `(3, 3, *batch)` for `n_pair1` and `n_pair2`."""
        assert (self.grid is n_pair1.grid) and (self.grid is n_pair2.grid)
        self._sync_lattice()
        if self.embedder is not None:
            n2_real = (~n_pair2) if n_pair2.is_tilde else n_pair2
            n1_real = (
                n2_real
                if (n_pair1 is n_pair2)
                else ((~n_pair1) if n_pair1.is_tilde else n_pair1)
            )
            n2_tilde = ~(self.embedder.expand(n2_real))
            n1_tilde = (
                n2_tilde if (n1_real is n2_real) else ~(self.embedder.expand(n1_real))
            )
        else:
            n2_tilde = n_pair2 if n_pair2.is_tilde else (~n_pair2)
            n1_tilde = (
                n2_tilde
                if (n_pair1 is n_pair2)
                else (n_pair1 if n_pair1.is_tilde else (~n_pair1))
            )
        stress_kernel = self.get_stress_kernel(
            is_complex=n2_tilde.is_complex, delta_k=delta_k
        )
        sk_view = stress_kernel.view(
            3, 3, *((1,) * (n2_tilde.data.ndim - 3)), *stress_kernel.shape[-3:]
        )
        V_stress_tilde = n2_tilde.__class__(n2_tilde.grid, data=n2_tilde.data * sk_view)
        return (n1_tilde ^ V_stress_tilde).real

    def _sync_lattice(self) -> None:
        """Rebuild embedding/kernel if the lattice vectors changed."""
        if self.grid.lattice.Gbasis is not self._cached_Gbasis:
            self.update_lattice_dependent()

    def _ensure_v0(self, need_stress: bool) -> None:
        """Compute `q=0` regularization correction and optional stress lazily."""
        lattice = self.kernel.grid.lattice
        if (lattice.Gbasis is not self._v0_Gbasis) or (
            need_stress and (self._v0_stress_corr is None)
        ):
            if self.regularization == "auxiliary-function":
                self._v0_corr, self._v0_stress_corr = _auxiliary_function_v0(
                    lattice, self.k_size, self.omega, need_stress
                )
            elif self.regularization == "probe-charge-ewald":
                self._v0_corr, self._v0_stress_corr = _probe_charge_ewald_v0(
                    lattice, self.k_size, self.omega, need_stress
                )
            else:
                self._v0_corr = 0.0
                self._v0_stress_corr = (
                    torch.zeros((3, 3), dtype=torch.double, device=rc.device)
                    if need_stress
                    else None
                )
            self._v0_Gbasis = lattice.Gbasis


class _Expi(torch.autograd.Function):
    """Differentiable exponential integral Ei(x) for negative real `x`."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        from scipy.special import expi

        ctx.save_for_backward(x)
        return rc.from_np(expi(rc.to_np(x))).to(dtype=x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad_out * (torch.exp(x) / x)


def _eval_f_singular(
    g: torch.Tensor,
    GGT: torch.Tensor,
    omega_sq: float,
    n_periodic: int,
) -> torch.Tensor:
    """Evaluate Carrier-Rohra-Gorling auxiliary function in 1D/2D/3D."""
    sin_pi = torch.sin(np.pi * g)
    sin_2pi = torch.sin(2.0 * np.pi * g)
    Gsq = (1.0 / (np.pi**2)) * (
        sin_pi[..., 0].square() * GGT[0, 0]
        + sin_pi[..., 1].square() * GGT[1, 1]
        + sin_pi[..., 2].square() * GGT[2, 2]
        + 0.5
        * (
            sin_2pi[..., 0] * sin_2pi[..., 1] * GGT[0, 1]
            + sin_2pi[..., 1] * sin_2pi[..., 2] * GGT[1, 2]
            + sin_2pi[..., 2] * sin_2pi[..., 0] * GGT[2, 0]
        )
    )
    pos = Gsq > 0.0
    Gsq_safe = torch.where(pos, Gsq, 1.0)
    if n_periodic == 3:
        if omega_sq:
            a = 0.25 / omega_sq
            val = (4.0 * np.pi * a) * special.expm1_by_x(-a * Gsq_safe)
            return torch.where(pos, val, np.pi / omega_sq)
        return torch.where(pos, (4.0 * np.pi) / Gsq_safe, 0.0)
    if n_periodic == 2:
        G_safe = Gsq_safe.sqrt()
        if omega_sq:
            hlf_omega_inv = 0.5 / math.sqrt(omega_sq)
            val = (2.0 * np.pi * hlf_omega_inv) * special.erf_by_x(
                hlf_omega_inv * G_safe
            )
            return torch.where(
                pos, val, (2.0 * np.pi * hlf_omega_inv) * special.TWO_BY_SQRT_PI
            )
        return torch.where(pos, (2.0 * np.pi) / G_safe, 0.0)
    if omega_sq:
        ei = _Expi.apply((-0.25 / omega_sq) * Gsq_safe) - torch.log(Gsq_safe)
        return torch.where(pos, ei, np.euler_gamma - math.log(4.0 * omega_sq))
    return torch.where(
        pos, math.log(4.0) - 2.0 * np.euler_gamma - torch.log(Gsq_safe), 0.0
    )


def _auxiliary_function_v0(
    lattice: Lattice,
    k_size: tuple[int, int, int],
    omega: float,
    need_stress: bool,
) -> tuple[float, torch.Tensor | None]:
    """Compute Carrier-Rohra-Gorling `V0` offset and optional stress derivative."""
    periodic = lattice.periodic
    i_periodic = [i for i, p in enumerate(periodic) if p]
    n_periodic = len(i_periodic)
    omega_sq = omega * omega
    nk_tot = math.prod(k_size)

    # Sub-box centers (3^n_periodic - 1) and 15-pt Gauss-Legendre quadrature per dim:
    nodes_1d = torch.from_numpy(0.5 * _AUX_LEG_X).to(
        dtype=torch.double, device=rc.device
    )
    weights_1d = torch.from_numpy(0.5 * _AUX_LEG_W).to(
        dtype=torch.double, device=rc.device
    )
    zero_1d = torch.zeros(1, dtype=torch.double, device=rc.device)
    one_1d = torch.ones(1, dtype=torch.double, device=rc.device)
    quad_nodes = [nodes_1d if p else zero_1d for p in periodic]
    quad_weights = [weights_1d if p else one_1d for p in periodic]
    g_rel = torch.stack(torch.meshgrid(*quad_nodes, indexing="ij"), dim=-1).reshape(
        -1, 3
    )
    w_grid = torch.meshgrid(*quad_weights, indexing="ij")
    w_rel = (w_grid[0] * w_grid[1] * w_grid[2]).reshape(-1)

    shift_axes = [
        (
            torch.tensor([-1.0, 0.0, 1.0], dtype=torch.double, device=rc.device)
            if p
            else zero_1d
        )
        for p in periodic
    ]
    shifts = torch.stack(torch.meshgrid(*shift_axes, indexing="ij"), dim=-1).reshape(
        -1, 3
    )
    shifts = shifts[shifts.abs().sum(dim=-1) > 0.0]

    k_axes = [
        torch.arange(nk, dtype=torch.double, device=rc.device) / nk for nk in k_size
    ]
    k_mesh = torch.stack(torch.meshgrid(*k_axes, indexing="ij"), dim=-1).reshape(-1, 3)

    R0 = lattice.Rbasis.detach()
    R_var = R0.clone().requires_grad_(need_stress)
    R_grad = torch.zeros_like(R0)

    def _prefactor(R: torch.Tensor) -> torch.Tensor:
        if n_periodic == 3:
            return torch.ones((), dtype=torch.double, device=rc.device)
        if n_periodic == 2:
            i_dir = 3 - sum(i_periodic)
            return R[:, i_dir].norm()
        i_dir = i_periodic[0]
        return R.det().abs() / R[:, i_dir].norm()

    v0_total = 0.0
    with torch.enable_grad():
        scale = 1.0
        while scale > 1.0e-16:
            scale_by_3 = scale / 3.0
            g_pts = scale_by_3 * (shifts[:, None, :] + g_rel[None, :, :])
            Gbasis = (2.0 * np.pi) * torch.linalg.inv(R_var).T
            GGT = Gbasis.T @ Gbasis
            integral_scale = (
                _prefactor(R_var)
                * (nk_tot * (scale_by_3**n_periodic))
                * (
                    _eval_f_singular(g_pts, GGT, omega_sq, n_periodic) * w_rel[None, :]
                ).sum()
            )
            v0_total += float(integral_scale.detach())
            if need_stress:
                (g_scale,) = torch.autograd.grad(integral_scale, R_var)
                R_grad += g_scale
            scale = scale_by_3

        Gbasis = (2.0 * np.pi) * torch.linalg.inv(R_var).T
        GGT = Gbasis.T @ Gbasis
        sum_term = (
            -_prefactor(R_var)
            * _eval_f_singular(k_mesh, GGT, omega_sq, n_periodic).sum()
        )
        v0_total += float(sum_term.detach())
        if need_stress:
            (g_sum,) = torch.autograd.grad(sum_term, R_var)
            R_grad += g_sum

    if not need_stress:
        return v0_total, None
    stress = R_grad @ R0.T
    return v0_total, 0.5 * (stress + stress.T)


def _probe_charge_ewald_v0(
    lattice: Lattice,
    k_size: tuple[int, int, int],
    omega: float,
    need_stress: bool,
) -> tuple[float, torch.Tensor | None]:
    """Compute probe-charge Ewald `V0` offset and optional stress derivative."""
    periodic = lattice.periodic
    i_periodic = [i for i, p in enumerate(periodic) if p]
    n_periodic = len(i_periodic)
    if n_periodic == 0:
        zero_stress = (
            torch.zeros((3, 3), dtype=torch.double, device=rc.device)
            if need_stress
            else None
        )
        return 0.0, zero_stress

    k_scale = torch.tensor(k_size, dtype=torch.double, device=rc.device)
    lat_super = Lattice(
        Rbasis=lattice.Rbasis.detach() * k_scale,
        periodic=periodic,
        compute_stress=need_stress,
    )
    vol_super = float(lat_super.volume)

    if omega:
        sigma_eff = math.sqrt(0.5) / omega
        iR = get_mesh(
            sigma_eff,
            lat_super.Rbasis,
            lat_super.Gbasis,
            periodic,
            include_margin=False,
            exclude_zero=True,
        )
        if not iR.numel():
            zero_stress = (
                torch.zeros((3, 3), dtype=torch.double, device=rc.device)
                if need_stress
                else None
            )
            return 0.0, zero_stress
        r_vec = iR @ lat_super.Rbasis.T
        r = r_vec.norm(dim=-1)
        E_term = 0.5 * torch.erfc(omega * r) / r
        E_per = float(E_term.sum())
        if not need_stress:
            return -2.0 * vol_super * E_per, None
        minus_E_r_by_r = (
            E_term
            + 0.5 * special.TWO_BY_SQRT_PI * omega * torch.exp(-(omega**2) * r.square())
        ) / r.square()
        E_per_RRT = -torch.einsum("m, ma, mb -> ab", minus_E_r_by_r, r_vec, r_vec)
        eye3 = torch.eye(3, dtype=torch.double, device=rc.device)
        return -2.0 * vol_super * E_per, -2.0 * vol_super * (E_per_RRT + E_per * eye3)

    pos = torch.zeros((1, 3), dtype=torch.double, device=rc.device)
    Z = torch.ones((1,), dtype=torch.double, device=rc.device)
    if n_periodic == 3:
        ewald: EwaldPeriodic | EwaldSlab | EwaldWire = EwaldPeriodic(lat_super, 1)
    elif n_periodic == 2:
        ewald = EwaldSlab(lat_super, 3 - sum(i_periodic))
    else:
        ewald = EwaldWire(lat_super, i_periodic[0], rho0=1.0)

    if need_stress:
        lat_super.requires_grad_(True, clear=True)
    E_per = float(ewald(pos, Z))
    if not need_stress:
        return -2.0 * vol_super * E_per, None
    eye3 = torch.eye(3, dtype=torch.double, device=rc.device)
    return -2.0 * vol_super * E_per, -2.0 * vol_super * (lat_super.grad + E_per * eye3)
