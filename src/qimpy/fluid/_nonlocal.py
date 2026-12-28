"""Reusable nonlocal cavitation, full-core, and dispersion helpers for fluids."""

from __future__ import annotations
from collections.abc import Sequence
import math
from typing import NamedTuple

import numpy as np
import torch
import torch.distributed as dist

import qimpy
from qimpy import Energy, rc
from qimpy.grid import Embedder, FieldH, FieldR, Grid
from qimpy.math import RadialFunction, special
from qimpy.math.quintic_spline import Interpolator
from ._solvent_properties import DEFAULT_TEMPERATURE

# Cache of transformed D2 pair potentials `(Z_lo, Z_hi, device_key) -> RadialFunction`.
_VDW_KERNEL_CACHE: dict[tuple[int, int, str], RadialFunction] = {}


def get_fluid_G(grid: Grid) -> tuple[torch.Tensor, torch.Tensor]:
    """Return reciprocal-space wavevectors `G` and magnitudes `|G|` on half-space `H`."""
    iG = grid.get_mesh("H").to(torch.double)
    G_cart = iG @ grid.lattice.Gbasis.T
    return G_cart, G_cart.norm(dim=-1)


def get_fluid_Gmag(grid: Grid) -> torch.Tensor:
    """Return reciprocal-space wavevector magnitudes `|G|` on half-space `H`."""
    return get_fluid_G(grid)[1]


def vector_field_stress(grad_v: FieldR, v: FieldR) -> torch.Tensor:
    """Return `(3, 3)` strain gradient `-(grad_v ^ v)` from `v = grad(scalar)`."""
    return -(grad_v[:, None] ^ v[None, :])


def convolve_stress(
    G_cart: torch.Tensor,
    w_prime_by_G: torch.Tensor,
    X_tilde: FieldH,
    Y_tilde: FieldH,
) -> torch.Tensor:
    """Return `(3, 3)` strain gradient from `(X_tilde ^ (w(|G|) * Y_tilde))`."""
    grid = X_tilde.grid
    G_flat = G_cart.permute(3, 0, 1, 2)  # (3, nx, ny, nzH)
    stress_kernel = (-w_prime_by_G) * G_flat[None, :] * G_flat[:, None]
    return X_tilde ^ FieldH(grid, data=stress_kernel * Y_tilde.data)


def spherical_shell_kernel(Gmag: torch.Tensor, radius: float) -> torch.Tensor:
    """Return `j_0(G * radius)`, FT of unit-weight delta shell at `radius`."""
    return torch.sinc((radius / np.pi) * Gmag)


def spherical_shell_kernel_prime_by_G(
    Gmag: torch.Tensor, radius: float
) -> torch.Tensor:
    """Return `(d/dG j_0(G * radius)) / G` safely at all `G` including `0`."""
    return (-(radius * radius)) * special.jl_by_xl(1, Gmag * radius)[1]


def _normalized_ball_kernel(Gmag: torch.Tensor, radius: float) -> torch.Tensor:
    """Return `j_0(G*radius) + j_2(G*radius)`, normalized ball FT (`1` at `G=0`)."""
    x = Gmag * radius
    x_sq = x * x
    small = x < 0.1
    x_safe = torch.where(small, 1.0, x)
    ball_large = (
        3.0
        * (torch.sin(x_safe) - x_safe * torch.cos(x_safe))
        / (x_safe * x_safe * x_safe)
    )
    ball_small = 1.0 + x_sq * (-0.1 + x_sq * (1.0 / 280.0 - x_sq / 15120.0))
    return torch.where(small, ball_small, ball_large)


def smoothed_ball_kernel(
    Gmag: torch.Tensor, radius: float, sigma: float
) -> torch.Tensor:
    """Return FT of Gaussian-smoothed indicator ball of `radius` and width `sigma`."""
    prefac = (4.0 * math.pi / 3.0) * (radius**3)
    return (
        prefac
        * _normalized_ball_kernel(Gmag, radius)
        * torch.exp((-0.5 * (sigma**2)) * Gmag.square())
    )


def smoothed_ball_kernel_prime_by_G(
    Gmag: torch.Tensor, w_smooth: torch.Tensor, radius: float, sigma: float
) -> torch.Tensor:
    """Return `(d w_smooth / dG) / G` for :func:`smoothed_ball_kernel`."""
    prefac = (4.0 * math.pi / 3.0) * (radius**3)
    gaussian = torch.exp((-0.5 * (sigma**2)) * Gmag.square())
    return (
        -(sigma * sigma) * w_smooth
        - (3.0 * prefac * radius * radius)
        * gaussian
        * special.jl_by_xl(2, Gmag * radius)[2]
    )


def ball_expansion_kernel(Gmag: torch.Tensor, radius: float) -> torch.Tensor:
    """Return `(2/3) * (j_0(G*radius) + j_2(G*radius))`, FT of `theta(R-r)/(2*pi*R^3)`."""
    return (2.0 / 3.0) * _normalized_ball_kernel(Gmag, radius)


def ball_expansion_kernel_prime_by_G(Gmag: torch.Tensor, radius: float) -> torch.Tensor:
    """Return `(d w_expand / dG) / G` for :func:`ball_expansion_kernel`."""
    return (-2.0 * (radius * radius)) * special.jl_by_xl(2, Gmag * radius)[2]


def gaussian_kernel(Gmag: torch.Tensor, sigma: float) -> torch.Tensor:
    """Return `exp(-0.5 * (sigma * G)^2)`, FT of normalized Gaussian of width `sigma`."""
    return torch.exp((-0.5 * (sigma**2)) * Gmag.square())


def gaussian_kernel_prime_by_G(w_gauss: torch.Tensor, sigma: float) -> torch.Tensor:
    """Return `(d w_gauss / dG) / G` for :func:`gaussian_kernel`."""
    return (-(sigma * sigma)) * w_gauss


def wda_cavitation(
    s_vdw: FieldR,
    *,
    N_bulk: float,
    R_vdw: float,
    P_vap: float,
    sigma_bulk: float,
    T: float = DEFAULT_TEMPERATURE,
    energy: Energy | None = None,
    w_cavity: torch.Tensor | None = None,
    lattice_grad: torch.Tensor | None = None,
    G_cart: torch.Tensor | None = None,
    w_cavity_prime_by_G: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted-density cavitation free energy (CANDLE, SaLSA, SGA13).

    Accumulates gradient into `s_vdw.grad` when `s_vdw.requires_grad` is True,
    adds strain stress into `lattice_grad` when provided, and optionally records
    `energy["Acavity"]`.
    """
    grid = s_vdw.grid
    if (w_cavity is None) or (
        (lattice_grad is not None)
        and ((G_cart is None) or (w_cavity_prime_by_G is None))
    ):
        G_cart_cur, Gmag_cur = get_fluid_G(grid)
        if w_cavity is None:
            w_cavity = spherical_shell_kernel(Gmag_cur, 2.0 * R_vdw)
        if G_cart is None:
            G_cart = G_cart_cur
        if (lattice_grad is not None) and (w_cavity_prime_by_G is None):
            w_cavity_prime_by_G = spherical_shell_kernel_prime_by_G(
                Gmag_cur, 2.0 * R_vdw
            )

    nlT = N_bulk * T
    Gamma = math.log(nlT / P_vap) - 1.0
    Cp = 15.0 * (sigma_bulk / (2.0 * R_vdw * nlT) - (1.0 + Gamma) / 6.0)
    coeff2 = 1.0 + Cp - 2.0 * Gamma
    coeff3 = Gamma - 1.0 - 2.0 * Cp

    s_tilde = ~s_vdw
    s_bar = ~(s_tilde.convolve(w_cavity))
    sb = s_bar.data
    E_cav = (
        nlT
        * FieldR(grid, data=sb * (Gamma + sb * (coeff2 + sb * (coeff3 + sb * Cp))))
        .integral()
        .detach()
    )
    if energy is not None:
        energy["Acavity"] = E_cav

    need_sbar_grad = s_vdw.requires_grad or (lattice_grad is not None)
    if need_sbar_grad:
        A_s_bar = FieldR(
            grid,
            data=nlT
            * (Gamma + sb * (2.0 * coeff2 + sb * (3.0 * coeff3 + sb * (4.0 * Cp)))),
        )
        if s_vdw.requires_grad:
            assert s_vdw.grad is not None
            s_vdw.grad += A_s_bar.convolve(w_cavity)
        if lattice_grad is not None:
            assert (G_cart is not None) and (w_cavity_prime_by_G is not None)
            lattice_grad += E_cav * torch.eye(3, dtype=torch.double, device=rc.device)
            lattice_grad += convolve_stress(
                G_cart, w_cavity_prime_by_G, ~A_s_bar, s_tilde
            )
    return E_cav


def fluid_ion_positions(
    ions: qimpy.dft.ions.Ions, grid_fluid: Grid, embedder: Embedder | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Map `ions.positions` to `grid_fluid` fractional coordinates and return `1 / dim_scale`."""
    pos = ions.positions.detach()
    if embedder is None:
        return pos, None
    lattice_small = embedder.grid_small.lattice
    r_rel = pos @ lattice_small.Rbasis.T - embedder.r_center
    r_ws = lattice_small.wigner_seitz_cell.wrap(r_rel)
    pos_fluid = r_ws @ grid_fluid.lattice.invRbasis.T
    inv_dim_scale = 1.0 / torch.tensor(
        embedder.dim_scale, dtype=torch.double, device=rc.device
    )
    return pos_fluid, inv_dim_scale


class IonSFCache(NamedTuple):
    """Cached ionic structure factors and full-core counts on `grid_fluid`."""

    iG: torch.Tensor
    sf_list: list[torch.Tensor]
    phases: list[torch.Tensor]
    z_fc: list[float]
    inv_dim_scale: torch.Tensor | None


def structure_factors(
    ions: qimpy.dft.ions.Ions, grid_fluid: Grid, pos_fluid: torch.Tensor
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Return `(iG, SF_list, phase_list)` per ion type on `grid_fluid` (`H` space)."""
    iG = grid_fluid.get_mesh("H").to(torch.double)
    inv_volume = 1.0 / grid_fluid.lattice.volume
    sf_list: list[torch.Tensor] = []
    phase_list: list[torch.Tensor] = []
    for sl in ions.slices:
        phase = torch.exp((-2j * np.pi) * (iG @ pos_fluid[sl].T))
        phase_list.append(phase)
        sf_list.append(phase.sum(dim=-1) * inv_volume)
    return iG, sf_list, phase_list


def accumulate_sf_forces(
    ions: qimpy.dft.ions.Ions,
    grid_fluid: Grid,
    iG: torch.Tensor,
    phases: Sequence[torch.Tensor],
    sf_grads: Sequence[torch.Tensor | None],
    inv_dim_scale: torch.Tensor | None,
) -> None:
    """Propagate per-species `SF` gradients into `ions.positions.grad`."""
    pos_grad = ions.positions.grad
    assert pos_grad is not None
    d_by_dpos = iG.permute(3, 0, 1, 2)[None] * (-2j * np.pi / grid_fluid.lattice.volume)
    for sl, phase, sf_grad in zip(ions.slices, phases, sf_grads):
        if sf_grad is None:
            continue
        dphase = FieldH(grid_fluid, data=d_by_dpos * phase.permute(3, 0, 1, 2)[:, None])
        grad_i = FieldH(grid_fluid, data=sf_grad) ^ dphase
        if inv_dim_scale is not None:
            grad_i = grad_i * inv_dim_scale
        pos_grad[sl] += grad_i


def z_full_core(ions: qimpy.dft.ions.Ions) -> list[float]:
    """Return unrepresented core electron count `Z_atom - Z - integral(n_core)` per type."""
    result: list[float] = []
    for ps in ions.pseudopotentials:
        n_core_int = float((ps.n_core.f[0] * ps.n_core.wr).sum().item())
        result.append(float(ps.atomic_number - ps.Z - n_core_int))
    return result


def _get_vdw_pair_rf(
    Z1: int, Z2: int, Gmax: float, device: torch.device, group: dist.ProcessGroup | None
) -> RadialFunction:
    """Return cached transformed D2 pair :class:`RadialFunction` between `Z1` and `Z2`."""
    pair_key = (min(Z1, Z2), max(Z1, Z2), str(device))
    rf = _VDW_KERNEL_CACHE.get(pair_key)
    if rf is None:
        from qimpy.dft.ions.vdw import D2

        p1 = D2.get_params(Z1)
        p2 = D2.get_params(Z2)
        C6 = math.sqrt(p1.C6 * p2.C6)
        R0 = p1.R0 + p2.R0
        r_min, r_max, dlogr = 1e-2, 1e3, 0.01
        n_samples = math.ceil(math.log(r_max / r_min) / dlogr)
        r = r_min * torch.exp(
            dlogr * torch.arange(n_samples, dtype=torch.double, device=device)
        )
        dr = r * dlogr
        v, _ = D2.pair_potential(r, C6, R0)
        rf = RadialFunction(r, dr, v)
        _VDW_KERNEL_CACHE[pair_key] = rf
    if Gmax > rf.Gmax:
        mpi_group = dist.group.WORLD if group is None else group
        assert mpi_group is not None
        RadialFunction.transform([rf], Gmax, mpi_group)
    return rf


def get_vdw_pair_kernel(
    Z1: int, Z2: int, Gmag: torch.Tensor, Gmax: float, group: dist.ProcessGroup | None
) -> torch.Tensor:
    """Return FT of D2 pair potential between atomic numbers `Z1` and `Z2` (`-1` = unit site)."""
    rf = _get_vdw_pair_rf(Z1, Z2, Gmax, Gmag.device, group)
    return Interpolator(Gmag, RadialFunction.DG)(rf.f_tilde_coeff)[0]


def fluid_dispersion(
    s_vdw: FieldR,
    ions: qimpy.dft.ions.Ions | None,
    *,
    site_weights: Sequence[tuple[int, torch.Tensor]],
    scale: float,
    N_bulk: float,
    embedder: Embedder | None = None,
    energy: Energy | None = None,
    Gmag: torch.Tensor | None = None,
    lattice_grad: torch.Tensor | None = None,
    G_cart: torch.Tensor | None = None,
    site_weight_derivs: Sequence[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Nonlocal DFT-D2 dispersion energy between fluid sites and `ions`.

    Reusable across single-site (`CANDLE`, `Z_site = -1`) and explicit-site
    (`SaLSA`, `SGA13`) fluid models. Accumulates gradients into `s_vdw.grad`
    when `s_vdw.requires_grad`, `ions.positions.grad` when
    `ions.positions.requires_grad`, and strain stress into `lattice_grad` when provided.
    """
    grid = s_vdw.grid
    if (ions is None) or (not ions.n_ions) or (not scale):
        zero = torch.tensor(0.0, dtype=torch.double, device=rc.device)
        if energy is not None:
            energy["Adisp"] = zero
        return zero

    if (Gmag is None) or ((lattice_grad is not None) and (G_cart is None)):
        G_cart_cur, Gmag_cur = get_fluid_G(grid)
        if Gmag is None:
            Gmag = Gmag_cur
        if G_cart is None:
            G_cart = G_cart_cur
    Gmax = grid.get_Gmax()
    pos_fluid, inv_dim_scale = fluid_ion_positions(ions, grid, embedder)
    iG, sf_list, phases = structure_factors(ions, grid, pos_fluid)

    need_shape_grad = s_vdw.requires_grad
    need_forces = ions.positions.requires_grad
    need_stress = lattice_grad is not None
    s_tilde_data = (~s_vdw).data
    A_s_tilde_data = torch.zeros_like(s_tilde_data) if need_shape_grad else None
    sf_grads: list[torch.Tensor | None] = [
        torch.zeros_like(sf_list[i]) if need_forces else None
        for i in range(ions.n_types)
    ]

    interp = Interpolator(Gmag, RadialFunction.DG)
    interp_prime = (
        Interpolator(Gmag, RadialFunction.DG, deriv=1) if need_stress else None
    )
    inv_Gmag = torch.where(Gmag > 0.0, 1.0 / Gmag, 0.0) if need_stress else None

    E_disp = torch.zeros((), dtype=torch.double, device=rc.device)
    for idx_site, (Z_site, w_site) in enumerate(site_weights):
        if Z_site == 0:
            continue
        N_tilde_j = FieldH(grid, data=N_bulk * (w_site * s_tilde_data))
        A_N_tilde_j_data = torch.zeros_like(s_tilde_data)
        for i_sp, ps in enumerate(ions.pseudopotentials):
            rf = _get_vdw_pair_rf(
                ps.atomic_number, Z_site, Gmax, Gmag.device, grid.group
            )
            K_ij = interp(rf.f_tilde_coeff)[0]
            contrib = -scale * (K_ij * sf_list[i_sp])
            A_N_tilde_j_data += contrib
            if need_forces:
                sf_grad_i = sf_grads[i_sp]
                assert sf_grad_i is not None
                sf_grad_i += -scale * (K_ij * N_tilde_j.data)
            if need_stress:
                assert (
                    (lattice_grad is not None)
                    and (G_cart is not None)
                    and (interp_prime is not None)
                    and (inv_Gmag is not None)
                )
                K_ij_prime_by_G = interp_prime(rf.f_tilde_coeff)[0] * inv_Gmag
                lattice_grad += convolve_stress(
                    G_cart,
                    -scale * K_ij_prime_by_G,
                    N_tilde_j,
                    FieldH(grid, data=sf_list[i_sp]),
                )
        A_N_tilde_j = FieldH(grid, data=A_N_tilde_j_data)
        E_disp += (N_tilde_j ^ A_N_tilde_j).detach()
        if A_s_tilde_data is not None:
            A_s_tilde_data += N_bulk * (w_site * A_N_tilde_j_data)
        if need_stress and (site_weight_derivs is not None):
            assert (lattice_grad is not None) and (G_cart is not None)
            lattice_grad += N_bulk * convolve_stress(
                G_cart,
                site_weight_derivs[idx_site],
                A_N_tilde_j,
                FieldH(grid, data=s_tilde_data),
            )

    if energy is not None:
        energy["Adisp"] = E_disp
    if A_s_tilde_data is not None:
        assert s_vdw.grad is not None
        s_vdw.grad += ~FieldH(grid, data=A_s_tilde_data)
    if need_forces:
        accumulate_sf_forces(ions, grid, iG, phases, sf_grads, inv_dim_scale)
    return E_disp
