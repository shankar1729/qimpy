"""CANDLE (charge-asymmetric nonlocally-determined local-electric) solvation variant."""

from __future__ import annotations
import math
from typing import NamedTuple

import torch

import qimpy
from qimpy import Energy, TreeNode
from qimpy.grid import Embedder, FieldH, FieldR, Grid
from qimpy.grid.coulomb import Coulomb
from qimpy.io import CheckpointPath
from .._solvent_properties import (
    CAVITATION_PROPERTIES,
    DEFAULT_TEMPERATURE,
    set_solvent_properties,
)
from .._nonlocal import (
    accumulate_sf_forces,
    fluid_dispersion,
    fluid_ion_positions,
    gaussian_kernel,
    get_fluid_Gmag,
    spherical_shell_kernel,
    structure_factors,
    wda_cavitation,
    z_full_core,
)


class CANDLE(TreeNode):
    """Charge-asymmetric nonlocally-determined local-electric (CANDLE) variant:

    R. Sundararaman and W. A. Goddard III,
    J. Chem. Phys. 142, 064107 (2015).
    """

    nc: float  #: threshold electron density for vdW cavity
    sigma: float  #: transition width in log(n)
    eta_w_diel: float  #: radial expansion width [a0] from vdW to dielectric cavity
    p_cavity: float  #: sensitivity of cavity to surface electric field [e*a0/Eh]
    Z_tot: float  #: total valence electrons per solvent molecule
    sqrt_c6_eff: float  #: sqrt(effective solvent C6) [sqrt(J/mol)*nm^3]
    N_bulk: float  #: bulk molecular number density of solvent [a0^-3]
    R_vdw: float  #: solvent vdW radius [a0]
    P_vap: float  #: solvent vapor pressure [Eh/a0^3]
    sigma_bulk: float  #: bulk liquid surface tension [Eh/a0^2]
    T: float  #: temperature [Eh]
    sigma_vdw: float  #: Gaussian width of unified solvent density [a0]
    zero_nyquist: bool  #: whether to zero Nyquist frequencies in gradient/divergence

    shape: FieldR  #: dielectric cavity shape function
    _shape_vdw: FieldR  #: vdW/cavitation cavity shape function
    _kernels: tuple[Grid, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None

    def __init__(
        self,
        *,
        nc: float | None = None,
        sigma: float | None = None,
        eta_w_diel: float | None = None,
        p_cavity: float | None = None,
        Z_tot: float | None = None,
        sqrt_c6_eff: float | None = None,
        N_bulk: float | None = None,
        R_vdw: float | None = None,
        P_vap: float | None = None,
        sigma_bulk: float | None = None,
        T: float = DEFAULT_TEMPERATURE,
        zero_nyquist: bool = True,
        solvent: str = "",
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize CANDLE cavity variant.

        Parameters
        ----------
        nc
            :yaml:`Threshold electron density for the vdW cavity.`
        sigma
            :yaml:`Width of the cavity transition in log(n).`
        eta_w_diel
            :yaml:`Spherical-shell expansion width (Bohr) from vdW to dielectric cavity.`
        p_cavity
            :yaml:`Field sensitivity controlling charge asymmetry (in e*a0/Eh).`
        Z_tot
            :yaml:`Total valence charge per solvent molecule for cavity density weight.`
        sqrt_c6_eff
            :yaml:`Square root of effective solvent C6 coefficient (SI: sqrt(J/mol)*nm^3).`
        N_bulk
            :yaml:`Bulk solvent molecular density (in Bohr^-3).`
        R_vdw
            :yaml:`Solvent van der Waals radius (in Bohr).`
        P_vap
            :yaml:`Solvent vapor pressure (in atomic units).`
        sigma_bulk
            :yaml:`Bulk solvent surface tension (in Eh/a0^2).`
        T
            :yaml:`Temperature (in Hartree).`
        zero_nyquist
            :yaml:`Whether to zero Nyquist frequencies in gradient/divergence.`
        """
        super().__init__()
        set_solvent_properties(
            solvent,
            CANDLE_PARAMS,
            dict(
                nc=nc,
                sigma=sigma,
                eta_w_diel=eta_w_diel,
                p_cavity=p_cavity,
                Z_tot=Z_tot,
                sqrt_c6_eff=sqrt_c6_eff,
            ),
            self,
        )
        set_solvent_properties(
            solvent,
            CAVITATION_PROPERTIES,
            dict(N_bulk=N_bulk, R_vdw=R_vdw, P_vap=P_vap, sigma_bulk=sigma_bulk),
            self,
        )
        self.T = float(T)
        self.zero_nyquist = zero_nyquist
        self.sigma_vdw = _compute_sigma_vdw(self.Z_tot, self.R_vdw, self.nc)
        self._kernels = None

    def _get_kernels(
        self, grid: Grid
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cached `(Gmag, w_vdw, w_eta, w_cavity)` on `grid`."""
        if (self._kernels is None) or (self._kernels[0] is not grid):
            Gmag = get_fluid_Gmag(grid)
            w_vdw = gaussian_kernel(Gmag, self.sigma_vdw)
            w_eta = spherical_shell_kernel(Gmag, self.eta_w_diel)
            w_cavity = spherical_shell_kernel(Gmag, 2.0 * self.R_vdw)
            self._kernels = (grid, Gmag, w_vdw, w_eta, w_cavity)
        return self._kernels[1:]

    def update_shape(
        self,
        n_in: FieldR,
        *,
        phi_ext_tilde: FieldH | None = None,
        ions: qimpy.dft.ions.Ions | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        grid = n_in.grid
        _, w_vdw, w_eta, _ = self._get_kernels(grid)

        # Convolve n (+ deep-core delta charges if present) with Gaussian solvent model:
        n_cav_tilde = (~FieldR(grid, data=n_in.data[0])).data.clone()
        if (ions is not None) and ions.n_ions:
            pos_fluid, inv_dim_scale = fluid_ion_positions(ions, grid, embedder)
            iG, sf_list, phases = structure_factors(ions, grid, pos_fluid)
            z_fc = z_full_core(ions)
            for sf, zf in zip(sf_list, z_fc):
                if zf:
                    n_cav_tilde += zf * sf
            self._ion_sf_cache: tuple | None = (iG, phases, z_fc, inv_dim_scale)
        else:
            self._ion_sf_cache = None

        n_cav_ex = ~FieldH(grid, data=self.Z_tot * (w_vdw * n_cav_tilde))
        phi_vdw = (
            ~(phi_ext_tilde.convolve(w_vdw))
            if (phi_ext_tilde is not None)
            else FieldR(grid)
        )

        # Evaluate asymmetric vdW cavity and cache intermediates for gradient propagation:
        n_data = n_cav_ex.data
        active = n_data >= 1e-8
        n_safe = torch.where(active, n_data, 1.0)
        Dn = n_cav_ex.gradient(zero_nyquist=self.zero_nyquist).data
        Dphi = phi_vdw.gradient(zero_nyquist=self.zero_nyquist).data
        norm_fac = (Dn.square().sum(dim=0) + (1e-4 * self.nc * self.nc)).rsqrt()
        e = Dn * norm_fac
        E_field = -Dphi
        e_dot_E = (e * E_field).sum(dim=0)
        x_e_dot_E = -abs(self.p_cavity)
        x = x_e_dot_E * e_dot_E
        x_pos = x > 0.0
        # tanh(x^2) saturates cleanly at 1 without exp() overflow:
        x_p = torch.where(x_pos, x, 0.0)
        asymm = torch.where(x_pos, torch.tanh(x_p * x_p), 0.0)
        asymm_x = torch.where(x_pos, 2.0 * x_p * (1.0 - asymm * asymm), 0.0)
        dlogn_max = math.copysign(3.0, self.p_cavity)
        comb = torch.log(n_safe / self.nc) - dlogn_max * asymm
        inv_sigma_sqrt2 = math.sqrt(0.5) / self.sigma
        shape_vdw_data = torch.where(
            active, 0.5 * torch.erfc(inv_sigma_sqrt2 * comb), 1.0
        )

        self._shape_vdw = FieldR(grid, data=shape_vdw_data)
        self._grad_cache = (
            active,
            n_safe,
            norm_fac,
            e,
            E_field,
            e_dot_E,
            x_e_dot_E,
            asymm_x,
            dlogn_max,
            comb,
            inv_sigma_sqrt2,
        )
        # Expand vdW cavity by spherical shell w_eta to obtain dielectric cavity:
        self.shape = self._shape_vdw.convolve(w_eta)

    def update_energy(
        self,
        energy: Energy,
        *,
        ions: qimpy.dft.ions.Ions | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        grid = self._shape_vdw.grid
        Gmag, w_vdw, _, w_cavity = self._get_kernels(grid)
        need_forces = (ions is not None) and ions.positions.requires_grad
        need_grad = self.shape.requires_grad or need_forces
        self._shape_vdw.requires_grad_(need_grad, clear=True)

        wda_cavitation(
            self._shape_vdw,
            N_bulk=self.N_bulk,
            R_vdw=self.R_vdw,
            P_vap=self.P_vap,
            sigma_bulk=self.sigma_bulk,
            T=self.T,
            energy=energy,
            w_cavity=w_cavity,
        )
        fluid_dispersion(
            self._shape_vdw,
            ions,
            site_weights=[(-1, w_vdw)],
            scale=self.sqrt_c6_eff,
            N_bulk=self.N_bulk,
            embedder=embedder,
            energy=energy,
            Gmag=Gmag,
        )

    def propagate_shape_grad(
        self,
        n_in: FieldR,
        *,
        rho_tilde_grad: FieldH | None = None,
        coulomb: Coulomb | None = None,
        ions: qimpy.dft.ions.Ions | None = None,
    ) -> None:
        grid = self._shape_vdw.grid
        _, w_vdw, w_eta, _ = self._get_kernels(grid)

        A_shape_vdw = (
            self._shape_vdw.grad.data.clone()
            if (self._shape_vdw.grad is not None)
            else torch.zeros_like(self._shape_vdw.data)
        )
        if self.shape.grad is not None:
            A_shape_vdw += self.shape.grad.convolve(w_eta).data
        self._shape_vdw.requires_grad_(False, clear=True)

        (
            active,
            n_safe,
            norm_fac,
            e,
            E_field,
            e_dot_E,
            x_e_dot_E,
            asymm_x,
            dlogn_max,
            comb,
            inv_sigma_sqrt2,
        ) = self._grad_cache

        A_comb = (
            (-inv_sigma_sqrt2 / math.sqrt(math.pi))
            * A_shape_vdw
            * torch.exp(-((inv_sigma_sqrt2 * comb) ** 2))
        )
        A_n_ex = FieldR(grid, data=torch.where(active, A_comb / n_safe, 0.0))
        A_x = torch.where(active, A_comb * (-dlogn_max) * asymm_x, 0.0)
        A_Dn = FieldR(grid, data=(A_x * x_e_dot_E * norm_fac) * (E_field - e * e_dot_E))
        A_n_ex_tot = A_n_ex - A_Dn.divergence(zero_nyquist=self.zero_nyquist)
        A_n_tilde = FieldH(grid, data=self.Z_tot * w_vdw * (~A_n_ex_tot).data)

        if n_in.grad is not None:
            n_in.grad.data[0] += (~A_n_tilde).data
        if (
            (ions is not None)
            and ions.positions.requires_grad
            and (self._ion_sf_cache is not None)
        ):
            iG, phases, z_fc, inv_dim_scale = self._ion_sf_cache
            sf_grads = [(zf * A_n_tilde.data) if zf else None for zf in z_fc]
            accumulate_sf_forces(ions, grid, iG, phases, sf_grads, inv_dim_scale)

        if (rho_tilde_grad is not None) and (coulomb is not None):
            A_Dphi = FieldR(grid, data=(-A_x * x_e_dot_E) * e)
            A_phi_vdw_tilde = ~(-A_Dphi.divergence(zero_nyquist=self.zero_nyquist))
            A_phi_ext_tilde = FieldH(grid, data=w_vdw * A_phi_vdw_tilde.data)
            grad_rho = coulomb.kernel_fluid(A_phi_ext_tilde)
            if self.zero_nyquist:
                grad_rho.zero_nyquist()
            rho_tilde_grad += grad_rho


def _compute_sigma_vdw(Z_tot: float, R_vdw: float, nc: float) -> float:
    """Solve Gaussian overlap `(Z_tot g) * (Z_tot g)(2 R_vdw) == nc` for width."""
    sigma_vdw = 1.0
    for _ in range(50):
        arg = -4.0 * math.log(
            nc * ((2.0 * math.sqrt(math.pi) * sigma_vdw) ** 3) / (Z_tot * Z_tot)
        )
        sigma_new = (2.0 * R_vdw) / math.sqrt(arg)
        if abs(sigma_new / sigma_vdw - 1.0) < 1e-12:
            return sigma_new
        sigma_vdw = sigma_new
    return sigma_vdw


class CANDLE_Params(NamedTuple):
    """Parameters for the CANDLE model (Sundararaman & Goddard, JCP 2015)."""

    nc: float  #: Threshold electron density for vdW cavity
    sigma: float  #: Transition width in log(n)
    eta_w_diel: float  #: Radial expansion from vdW to dielectric cavity [a0]
    p_cavity: float  #: Electric-field asymmetry sensitivity [e*a0/Eh]
    Z_tot: float  #: Total valence electrons per solvent molecule
    sqrt_c6_eff: float  #: sqrt(effective solvent C6) [sqrt(J/mol)*nm^3]


CANDLE_PARAMS: dict[str, CANDLE_Params] = {
    "H2O": CANDLE_Params(
        nc=1.42e-3,
        sigma=0.5**0.5,
        eta_w_diel=1.46,
        p_cavity=36.5,
        Z_tot=8.0,
        sqrt_c6_eff=0.770,
    ),
    "CH3CN": CANDLE_Params(
        nc=1.42e-3,
        sigma=0.5**0.5,
        eta_w_diel=3.15,
        p_cavity=-31.0,
        Z_tot=16.0,
        sqrt_c6_eff=2.21,
    ),
}
