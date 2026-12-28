"""SGA13 nonlocal weighted-density cavitation + dispersion solvation variant."""

from __future__ import annotations
from collections.abc import Sequence
import math
from typing import NamedTuple

import torch

from qimpy import Energy, TreeNode
from qimpy.grid import FieldH, FieldR, Grid
from qimpy.io import CheckpointPath, InvalidInputException
from .._cavity import CavityFields
from .._nonlocal import (
    ball_expansion_kernel,
    ball_expansion_kernel_prime_by_G,
    convolve_stress,
    fluid_dispersion,
    get_fluid_G,
    spherical_shell_kernel,
    spherical_shell_kernel_prime_by_G,
    vector_field_stress,
    wda_cavitation,
)
from .._solvent_properties import (
    CAVITATION_PROPERTIES,
    DEFAULT_TEMPERATURE,
    SOLVENT_SITES,
    set_component_properties,
)


class SGA13(TreeNode):
    """Nonlocal weighted-density cavitation + atomic-site dispersion variant:

    R. Sundararaman, D. Gunceler, and T. A. Arias,
    J. Chem. Phys. 141, 134105 (2014).
    """

    nc: float  #: Threshold expanded density for dielectric/vdW cavities
    sigma: float  #: Transition width of cavities in log(n_ex)
    vdw_scale: float  #: Dispersion scaling factor (D2 s6) for atomic fluid sites
    R_es: float  #: Electrostatic solvent radius [a0] (electrostatic expansion = R_vdw - R_es)
    N_bulk: float  #: Bulk molecular number density of solvent [a0^-3]
    R_vdw: float  #: Solvent vdW radius [a0]
    P_vap: float  #: Solvent vapor pressure [Eh/a0^3]
    sigma_bulk: float  #: Bulk liquid surface tension [Eh/a0^2]
    T: float  #: Fluid temperature [Eh] (set internally by Linear / Nonlinear)
    sites: tuple[
        tuple[int, tuple[float, ...]], ...
    ]  #: Solvent atomic sites `(Z, (r, ...))`
    zero_nyquist: bool  #: Whether to zero Nyquist frequencies in gradient/divergence

    shape: FieldR  #: Dielectric cavity shape function
    _shape_vdw: FieldR  #: Nonlocal cavitation and dispersion cavity shape function
    _kernels: (
        tuple[
            Grid,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            list[tuple[int, torch.Tensor]],
        ]
        | None
    )

    def __init__(
        self,
        *,
        nc: float = 1e-2,
        sigma: float = 0.6,
        vdw_scale: float | None = None,
        R_es: float | None = None,
        N_bulk: float | None = None,
        R_vdw: float | None = None,
        P_vap: float | None = None,
        sigma_bulk: float | None = None,
        sites: Sequence[tuple[int, Sequence[float]]] | None = None,
        T: float = DEFAULT_TEMPERATURE,
        zero_nyquist: bool = True,
        solvent: str = "",
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize SGA13 cavity variant.

        Parameters
        ----------
        nc
            :yaml:`Threshold expanded electron density for dielectric/vdW cavities.`
        sigma
            :yaml:`Transition width of cavities in log(n_ex).`
        vdw_scale
            :yaml:`Dispersion scaling factor for fluid-solute D2 interactions.`
        R_es
            :yaml:`Solvent electrostatic radius (Bohr) setting cavity offset R_vdw - R_es.`
        N_bulk
            :yaml:`Bulk solvent molecular density (in Bohr^-3).`
        R_vdw
            :yaml:`Solvent van der Waals radius (in Bohr).`
        P_vap
            :yaml:`Solvent vapor pressure (in atomic units).`
        sigma_bulk
            :yaml:`Bulk solvent surface tension (in Eh/a0^2).`
        zero_nyquist
            :yaml:`Whether to zero Nyquist frequencies in gradient/divergence.`
        """
        super().__init__()
        self.nc = float(nc)
        self.sigma = float(sigma)
        self.T = float(T)
        self.zero_nyquist = bool(zero_nyquist)
        set_component_properties(
            solvent,
            SGA13_PARAMS,
            dict(vdw_scale=vdw_scale, R_es=R_es),
            self,
        )
        if sites is None:
            sites = (
                [
                    (
                        site.atomic_number,
                        tuple(math.hypot(*pos) for pos in site.positions),
                    )
                    for site in SOLVENT_SITES[solvent]
                    if site.atomic_number != 0
                ]
                if (solvent in SOLVENT_SITES)
                else ()
            )
        set_component_properties(
            solvent,
            CAVITATION_PROPERTIES,
            dict(N_bulk=N_bulk, R_vdw=R_vdw, P_vap=P_vap, sigma_bulk=sigma_bulk),
            self,
        )
        self.vdw_scale = float(self.vdw_scale)
        self.R_es = float(self.R_es)
        self.N_bulk = float(self.N_bulk)
        self.R_vdw = float(self.R_vdw)
        self.P_vap = float(self.P_vap)
        self.sigma_bulk = float(self.sigma_bulk)
        self.sites = tuple(
            (int(Z), tuple(float(r) for r in radii)) for Z, radii in sites
        )

        if self.nc <= 0.0:
            raise InvalidInputException("SGA13 `nc` must be positive.")
        if self.sigma <= 0.0:
            raise InvalidInputException("SGA13 `sigma` must be positive.")
        if self.vdw_scale < 0.0:
            raise InvalidInputException("SGA13 `vdw_scale` must be non-negative.")
        if self.R_es <= 0.0:
            raise InvalidInputException("SGA13 `R_es` must be positive.")
        if self.R_vdw <= self.R_es:
            raise InvalidInputException("SGA13 requires `R_vdw > R_es`.")
        if self.N_bulk <= 0.0:
            raise InvalidInputException("SGA13 `N_bulk` must be positive.")
        if self.P_vap <= 0.0:
            raise InvalidInputException("SGA13 `P_vap` must be positive.")

        self._rex = (self.R_vdw - self.R_es, self.R_vdw)
        self._kernels = None

    def _get_kernels(self, grid: Grid) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[tuple[int, torch.Tensor]],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[torch.Tensor],
    ]:
        """Return cached `(G_cart, Gmag, w_ex0, w_ex1, w_cavity, site_weights, primes...)` on `grid`."""
        if (
            (self._kernels is None)
            or (self._kernels[0] is not grid)
            or (self._kernels[1] is not grid.lattice.Gbasis)
        ):
            G_cart, Gmag = get_fluid_G(grid)
            w_ex0 = ball_expansion_kernel(Gmag, self._rex[0])
            w_ex1 = ball_expansion_kernel(Gmag, self._rex[1])
            w_cavity = spherical_shell_kernel(Gmag, 2.0 * self.R_vdw)
            w_ex0_p = ball_expansion_kernel_prime_by_G(Gmag, self._rex[0])
            w_ex1_p = ball_expansion_kernel_prime_by_G(Gmag, self._rex[1])
            w_cavity_p = spherical_shell_kernel_prime_by_G(Gmag, 2.0 * self.R_vdw)
            active_sites = [(Z, radii) for Z, radii in self.sites if (Z != 0) and radii]
            site_weights = [
                (
                    Z,
                    torch.stack(
                        [spherical_shell_kernel(Gmag, r) for r in radii], dim=0
                    ).sum(dim=0),
                )
                for Z, radii in active_sites
            ]
            site_weight_primes = [
                torch.stack(
                    [spherical_shell_kernel_prime_by_G(Gmag, r) for r in radii], dim=0
                ).sum(dim=0)
                for _, radii in active_sites
            ]
            self._kernels = (
                grid,
                grid.lattice.Gbasis,
                G_cart,
                Gmag,
                w_ex0,
                w_ex1,
                w_cavity,
                site_weights,
                w_ex0_p,
                w_ex1_p,
                w_cavity_p,
                site_weight_primes,
            )
        return self._kernels[2:]

    def _expand_density(
        self, n_tilde: torch.Tensor, grid: Grid, w_ex: torch.Tensor, R: float
    ) -> tuple[
        FieldR,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        """Evaluate expanded density `R^3 * n_bar + R^2 * |grad n_bar|^2 / n_bar` and shape."""
        n_bar_tilde = FieldH(grid, data=w_ex * n_tilde)
        n_bar = (~n_bar_tilde).data
        Dn_bar_R = (~n_bar_tilde.gradient(zero_nyquist=self.zero_nyquist)).data * R
        D2 = Dn_bar_R.square().sum(dim=0)

        active = n_bar >= 1e-9
        n_inv = torch.where(active, 1.0 / torch.where(active, n_bar, 1.0), 0.0)
        n_ex = torch.where(active, (R**3) * n_bar + D2 * n_inv, 1e-9)

        eta = math.sqrt(0.5) / self.sigma
        erfc_arg = eta * torch.log(n_ex / self.nc)
        shape = FieldR(grid, data=0.5 * torch.erfc(erfc_arg))
        cache = (active, n_inv, Dn_bar_R, D2, erfc_arg)
        return shape, cache

    def _propagate_expanded_grad(
        self,
        A_shape: torch.Tensor,
        grid: Grid,
        w_ex: torch.Tensor,
        R: float,
        cache: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ],
        *,
        lattice_grad: torch.Tensor | None = None,
        G_cart: torch.Tensor | None = None,
        w_ex_p: torch.Tensor | None = None,
        n_tilde: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return `A_n` (and accumulate strain stress if requested) from `A_shape`."""
        active, n_inv, Dn_bar_R, D2, erfc_arg = cache
        eta = math.sqrt(0.5) / self.sigma
        A_n_ex = (
            (-eta / (self.nc * math.sqrt(math.pi)))
            * A_shape
            * torch.exp(-erfc_arg * (erfc_arg + 1.0 / eta))
        )
        A_n_bar = torch.where(active, A_n_ex * (R**3 - D2 * n_inv * n_inv), 0.0)
        A_D2 = torch.where(active, A_n_ex * n_inv, 0.0)
        A_Dn_bar_R = FieldR(grid, data=(2.0 * A_D2) * Dn_bar_R)
        A_n_bar_tot = FieldR(grid, data=A_n_bar) - R * A_Dn_bar_R.divergence(
            zero_nyquist=self.zero_nyquist
        )
        if lattice_grad is not None:
            assert (
                (G_cart is not None) and (w_ex_p is not None) and (n_tilde is not None)
            )
            lattice_grad += vector_field_stress(
                A_Dn_bar_R, FieldR(grid, data=Dn_bar_R)
            ) + convolve_stress(
                G_cart, w_ex_p, ~A_n_bar_tot, FieldH(grid, data=n_tilde)
            )
        return (~FieldH(grid, data=w_ex * (~A_n_bar_tot).data)).data

    def update_shape(self, fields: CavityFields) -> None:
        """Update nonlocal expanded-density dielectric and vdW cavities."""
        n_in = fields.n
        grid = n_in.grid
        _, _, w_ex0, w_ex1, _, _, _, _, _, _ = self._get_kernels(grid)
        n_tilde = (~FieldR(grid, data=n_in.data[0])).data
        self.shape, cache0 = self._expand_density(n_tilde, grid, w_ex0, self._rex[0])
        self._shape_vdw, cache1 = self._expand_density(
            n_tilde, grid, w_ex1, self._rex[1]
        )
        self._grad_cache = (n_tilde, cache0, cache1)

    def update_energy(self, energy: Energy, fields: CavityFields) -> None:
        """Compute WDA cavitation and atomic-site dispersion energies and gradients."""
        grid = self._shape_vdw.grid
        (
            G_cart,
            Gmag,
            _,
            _,
            w_cavity,
            site_weights,
            _,
            _,
            w_cavity_p,
            site_weight_primes,
        ) = self._get_kernels(grid)
        ions = fields.ions
        lattice_grad = fields.lattice_grad
        need_forces = (ions is not None) and ions.positions.requires_grad
        need_grad = (
            self.shape.requires_grad or need_forces or (lattice_grad is not None)
        )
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
            lattice_grad=lattice_grad,
            G_cart=G_cart,
            w_cavity_prime_by_G=w_cavity_p,
        )
        fluid_dispersion(
            self._shape_vdw,
            ions,
            site_weights=site_weights,
            scale=self.vdw_scale,
            N_bulk=self.N_bulk,
            embedder=fields.embedder,
            energy=energy,
            Gmag=Gmag,
            lattice_grad=lattice_grad,
            G_cart=G_cart,
            site_weight_derivs=site_weight_primes,
        )

    def propagate_shape_grad(self, fields: CavityFields) -> None:
        """Propagate dielectric and cavitation/dispersion shape gradients into `fields.n.grad` and `lattice_grad`."""
        n_in = fields.n
        lattice_grad = fields.lattice_grad
        need_n_grad = n_in.requires_grad and (n_in.grad is not None)
        need_stress = lattice_grad is not None
        if not (need_n_grad or need_stress):
            self._shape_vdw.requires_grad_(False, clear=True)
            return

        grid = self._shape_vdw.grid
        G_cart, _, w_ex0, w_ex1, _, _, w_ex0_p, w_ex1_p, _, _ = self._get_kernels(grid)
        n_tilde, cache0, cache1 = self._grad_cache
        if self.shape.grad is not None:
            grad0 = self._propagate_expanded_grad(
                self.shape.grad.data,
                grid,
                w_ex0,
                self._rex[0],
                cache0,
                lattice_grad=lattice_grad,
                G_cart=G_cart,
                w_ex_p=w_ex0_p,
                n_tilde=n_tilde,
            )
            if need_n_grad:
                n_in.grad.data[0] += grad0
        if self._shape_vdw.grad is not None:
            grad1 = self._propagate_expanded_grad(
                self._shape_vdw.grad.data,
                grid,
                w_ex1,
                self._rex[1],
                cache1,
                lattice_grad=lattice_grad,
                G_cart=G_cart,
                w_ex_p=w_ex1_p,
                n_tilde=n_tilde,
            )
            if need_n_grad:
                n_in.grad.data[0] += grad1
        self._shape_vdw.requires_grad_(False, clear=True)


# --- SGA13 solvent parameter table ---


class SGA13_Params(NamedTuple):
    """Solvent parameters for the SGA13 model (Sundararaman, Gunceler, Arias 2014)."""

    vdw_scale: float  #: Dispersion scaling factor (D2 s6)
    R_es: float  #: Electrostatic solvent radius [a0]


SGA13_PARAMS: dict[str, SGA13_Params] = {
    "H2O": SGA13_Params(vdw_scale=0.538, R_es=1.42),
    "CHCl3": SGA13_Params(vdw_scale=1.315, R_es=2.22),
    "CCl4": SGA13_Params(vdw_scale=1.238, R_es=1.90),
    "CH3CN": SGA13_Params(vdw_scale=0.6, R_es=2.6),
}
