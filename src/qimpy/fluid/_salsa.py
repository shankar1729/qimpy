"""SaLSA (Spherically-averaged Liquid Susceptibility Ansatz) nonlocal fluid model."""

from __future__ import annotations
from collections.abc import Mapping, Sequence
from functools import cache
import math
from typing import Any, NamedTuple

import torch

from qimpy import Energy, log, rc
from qimpy.algorithms import LinearSolve
from qimpy.grid import FieldH, FieldR, Grid
from qimpy.grid.coulomb import Coulomb
from qimpy.io import CheckpointPath, InvalidInputException
from qimpy.math import RadialFunction, quintic_spline, special, spherical_harmonics
from qimpy.math.quintic_spline import Interpolator
from qimpy.profiler import stopwatch
from ._cavity import CavityFields, load_fluid_state
from ._mask import apply_cavity_mask
from ._nonlocal import (
    IonSFCache,
    accumulate_sf_forces,
    convolve_stress,
    fluid_dispersion,
    fluid_ion_positions,
    spherical_shell_kernel,
    spherical_shell_kernel_prime_by_G,
    structure_factors,
    vector_field_stress,
    wda_cavitation,
    z_full_core,
)
from ._solvent_properties import (
    DEFAULT_TEMPERATURE,
    FluidIon,
    FluidSite,
    calc_kappa_sq,
    format_T,
    get_cavitation_properties,
    get_dielectric_properties,
    get_ion_sites,
    get_solvent_sites,
    log_electrolyte,
    resolve_ions,
    set_component_properties,
)
from . import variants


class SaLSA(LinearSolve[FieldH]):
    """Spherically-averaged Liquid Susceptibility Ansatz (SaLSA) nonlocal solvation model:

    R. Sundararaman, K. A. Schwarz, K. Letchworth-Weaver, and T. A. Arias,
    J. Chem. Phys. 142, 054102 (2015).
    """

    _DG: float = 0.02  #: Radial G-grid spacing [a0^-1] for kernel tabulation

    grid: Grid
    coulomb: Coulomb
    l_max: int  #: Maximum angular momentum in nonlocal susceptibility expansion
    nc: float  #: Threshold electron density for isodensity cavity
    sigma: float  #: Transition width of cavity in log(n)
    vdw_scale: float  #: Dispersion scaling factor (D2 s6) for atomic fluid sites
    epsilon_0: float  #: Bulk static dielectric constant
    epsilon_inf: float  #: Bulk optical-frequency dielectric constant
    N_bulk: float  #: Bulk molecular number density of solvent [a0^-3]
    R_vdw: float  #: Solvent van der Waals radius [a0]
    P_vap: float  #: Solvent vapor pressure [Eh/a0^3]
    sigma_bulk: float  #: Bulk liquid surface tension [Eh/a0^2]
    T: float  #: Fluid temperature [Eh]
    ions: list[FluidIon]  #: Resolved electrolyte ion species
    kappa_sq: float  #: Bulk Debye screening factor [a0^-2]
    screening_length: (
        float | None
    )  #: Derived Debye screening length (None => unscreened)
    zero_nyquist: (
        bool  #: Whether to zero Nyquist frequencies in susceptibility operators
    )
    need_sigma: bool = False  #: Uses `n_in` rather than `DensityFields.Dn`

    energy: Energy  #: Solvation energy components
    phi_tilde: FieldH  #: Net electrostatic potential
    shape: FieldR  #: Solvent cavity shape function
    _site_shapes: list[FieldR]  #: Polarizability site cavity shapes `shape * Sf[i]`
    _eps_inv: FieldR  #: Local inverse dielectric for preconditioning
    _Gsq: torch.Tensor  #: Squared G-vector magnitudes on grid
    _Gmag: torch.Tensor  #: G-vector magnitudes on grid
    _G_cart: torch.Tensor  #: Cartesian G vectors on half-space grid
    _Ytilde: torch.Tensor  #: Reciprocal-space solid harmonics `(iG)^l Y_lm(G)` on grid
    _K_kernel: torch.Tensor  #: Square-root preconditioner kernel on grid
    _stress_cache: _StressKernels | None

    def __init__(
        self,
        *,
        grid: Grid,
        coulomb: Coulomb,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        n_iterations: int = 100,
        threshold: float = 1e-10,
        l_max: int = 3,
        nc: float = 1.42e-3,
        sigma: float = math.sqrt(0.5),
        vdw_scale: float | None = None,
        epsilon_0: float | None = None,
        epsilon_inf: float | None = None,
        N_bulk: float | None = None,
        R_vdw: float | None = None,
        P_vap: float | None = None,
        sigma_bulk: float | None = None,
        T: float = DEFAULT_TEMPERATURE,
        ions: Mapping[str, Any] | str | None = None,
        solvent: str = "",
        zero_nyquist: bool = True,
        verbose: bool = False,
    ) -> None:
        """Initialize SaLSA nonlocal solvation solver.

        Parameters
        ----------
        n_iterations
            :yaml:`Maximum number of linear-solve iterations.`
        threshold
            :yaml:`Convergence threshold on residual norm.`
        l_max
            :yaml:`Maximum angular momentum l in multipolar fluid susceptibility (0..6).`
        nc
            :yaml:`Threshold electron density for the fluid cavity.`
        sigma
            :yaml:`Width of the cavity transition in log(n).`
        vdw_scale
            :yaml:`Dispersion scaling factor for fluid-solute D2 interactions.`
        epsilon_0
            :yaml:`Bulk static dielectric constant (overrides solvent default).`
        epsilon_inf
            :yaml:`Bulk optical dielectric constant (overrides solvent default).`
        N_bulk
            :yaml:`Bulk solvent molecular density (in Bohr^-3).`
        R_vdw
            :yaml:`Solvent van der Waals radius (in Bohr).`
        P_vap
            :yaml:`Solvent vapor pressure (in atomic units).`
        sigma_bulk
            :yaml:`Bulk solvent surface tension (in Eh/a0^2).`
        T
            :yaml:`Fluid temperature (in Hartree, e.g. 298 K).`
        ions
            :yaml:`Bulk electrolyte ion concentrations and optional overrides by ion name.`
        zero_nyquist
            :yaml:`Whether to zero Nyquist frequencies in susceptibility operators.`
        verbose
            :yaml:`Whether to log linear-solver iteration progress.`
        """
        super().__init__(
            checkpoint_in=checkpoint_in,
            group=grid.group,
            n_iterations=n_iterations,
            threshold=threshold,
            name=("  Fluid" if verbose else ""),
        )
        self.grid = grid
        self.coulomb = coulomb
        self.l_max = int(l_max)
        self.nc = float(nc)
        self.sigma = float(sigma)
        self.T = float(T)
        self.zero_nyquist = bool(zero_nyquist)

        if not (0 <= self.l_max <= 6):
            raise InvalidInputException("SaLSA `l_max` must satisfy 0 <= l_max <= 6.")
        if self.nc <= 0.0:
            raise InvalidInputException("SaLSA `nc` must be positive.")
        if self.sigma <= 0.0:
            raise InvalidInputException("SaLSA `sigma` must be positive.")
        if self.T <= 0.0:
            raise InvalidInputException("SaLSA `T` must be positive.")
        solvent_sites = get_solvent_sites()
        if solvent not in solvent_sites:
            raise InvalidInputException(
                f"{solvent=} not parameterized with molecular sites for SaLSA. "
                f"Available options: {', '.join(solvent_sites.keys())}"
            )

        set_component_properties(
            solvent,
            get_dielectric_properties(),
            dict(epsilon_0=epsilon_0, epsilon_inf=epsilon_inf),
            self,
        )
        set_component_properties(
            solvent,
            get_cavitation_properties(),
            dict(N_bulk=N_bulk, R_vdw=R_vdw, P_vap=P_vap, sigma_bulk=sigma_bulk),
            self,
        )
        set_component_properties(
            solvent, _get_salsa_params(), dict(vdw_scale=vdw_scale), self
        )
        self.epsilon_0 = float(self.epsilon_0)
        self.epsilon_inf = float(self.epsilon_inf)
        self.N_bulk = float(self.N_bulk)
        self.R_vdw = float(self.R_vdw)
        self.P_vap = float(self.P_vap)
        self.sigma_bulk = float(self.sigma_bulk)
        self.vdw_scale = float(self.vdw_scale)

        if self.epsilon_0 < 1.0:
            raise InvalidInputException("SaLSA `epsilon_0` must be >= 1.")
        if self.epsilon_inf < 1.0:
            raise InvalidInputException("SaLSA `epsilon_inf` must be >= 1.")
        if self.vdw_scale < 0.0:
            raise InvalidInputException("SaLSA `vdw_scale` must be non-negative.")
        if self.N_bulk <= 0.0:
            raise InvalidInputException("SaLSA `N_bulk` must be positive.")
        if self.R_vdw <= 0.0:
            raise InvalidInputException("SaLSA `R_vdw` must be positive.")
        if self.P_vap <= 0.0:
            raise InvalidInputException("SaLSA `P_vap` must be positive.")

        self.ions = resolve_ions(ions)
        self.kappa_sq = calc_kappa_sq(self.ions, self.T)
        self.screening_length = (
            math.sqrt(self.epsilon_0 / self.kappa_sq) if self.kappa_sq else None
        )
        self._solvent_sites = solvent_sites[solvent]
        self._cavity = variants.LA12(nc=self.nc, sigma=self.sigma, log_init=False)
        log.info(
            f"Model: SaLSA  solvent: {solvent!r} ({len(self._solvent_sites)} sites)"
            f"  T: {format_T(self.T)}"
        )
        log.info(
            f"  Susceptibility: l_max: {self.l_max}  epsilon_0: {self.epsilon_0:g}"
            f"  epsilon_inf: {self.epsilon_inf:g}  vdw_scale: {self.vdw_scale:g}"
        )
        log.info(
            f"  Cavity / Cavitation: nc: {self.nc:g}  sigma: {self.sigma:g}"
            f"  N_bulk: {self.N_bulk:g} a0^-3  R_vdw: {self.R_vdw:g} a0"
            f"  P_vap: {self.P_vap:g} Eh/a0^3  sigma_bulk: {self.sigma_bulk:g} Eh/a0^2"
        )
        log_electrolyte(self.ions, self.screening_length, mode="linear Debye")
        log.info(
            f"  Solver: linear  threshold: {self.threshold:g}"
            f"  n_iterations: {self.n_iterations}"
            f"  zero_nyquist: {self.zero_nyquist}"
        )
        self._Gmax_radial = -1.0
        self.energy = Energy(name="Afluid")
        self._phi_loaded = False
        self.set_grid(grid)

    def load_state(self, cp_path: CheckpointPath) -> None:
        """Load saved fluid electrostatic potential `phi` from `cp_path`."""
        if (phi_tilde := load_fluid_state(self.grid, cp_path)) is not None:
            self.phi_tilde = phi_tilde
            self._phi_loaded = True

    def save_variable_groups(self) -> dict[str, str | None]:
        """Return saveable fluid variables and default group names."""
        return {
            "phi": "state",
            "shape": None,
            "eps": None,
            "rho_bound": None,
            "rho": None,
        }

    def get_save_fields(self, variables: Sequence[str]) -> dict[str, FieldR]:
        """Return requested real-space fluid fields on `self.grid`."""
        fields: dict[str, FieldR] = {}
        if "phi" in variables:
            fields["phi"] = ~self.phi_tilde
        if not hasattr(self, "shape"):
            return fields
        if "shape" in variables:
            fields["shape"] = self.shape
        if "eps" in variables:
            fields["eps"] = FieldR(self.grid, data=self._eps_inv.data.reciprocal())
        if ("rho_bound" in variables) or ("rho" in variables):
            Kinv_phi = FieldH(
                self.grid, data=(self._Gsq / (4.0 * math.pi)) * self.phi_tilde.data
            )
            rho_bound = ~(Kinv_phi - self.hessian(self.phi_tilde))
            if "rho_bound" in variables:
                fields["rho_bound"] = rho_bound
            if "rho" in variables:
                fields["rho"] = rho_bound
        return fields

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["n_iterations"] = self.n_iterations
        attrs["threshold"] = self.threshold
        attrs["l_max"] = self.l_max
        attrs["nc"] = self.nc
        attrs["sigma"] = self.sigma
        attrs["vdw_scale"] = self.vdw_scale
        attrs["epsilon_0"] = self.epsilon_0
        attrs["epsilon_inf"] = self.epsilon_inf
        attrs["N_bulk"] = self.N_bulk
        attrs["R_vdw"] = self.R_vdw
        attrs["P_vap"] = self.P_vap
        attrs["sigma_bulk"] = self.sigma_bulk
        attrs["zero_nyquist"] = self.zero_nyquist
        attrs["verbose"] = bool(self.name)

    def _init_radial_kernels(self, Gmax: float) -> None:
        """Tabulate 1D site kernels, SVD multipole response modes, and preconditioner."""
        nG = int(math.ceil(Gmax / self._DG)) + 5
        G = torch.arange(nG, dtype=torch.double, device=rc.device) * self._DG
        G_sq = G.square()
        self._Gmax_radial = Gmax

        # Cache log-radial quadrature weights for peaked-exponential site densities:
        r_log = 1e-6 * torch.exp(
            0.005 * torch.arange(4500, dtype=torch.double, device=rc.device)
        )
        dr_log = 0.005 * r_log
        wr_log = RadialFunction(r_log, dr_log).wr
        j0_log = special.jl_by_xl(0, r_log.outer(G))[0]

        def eval_site_kernels(
            site: FluidSite,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            if site.Z_elec == 0.0:
                elec = torch.zeros_like(G)
            elif site.sigma_elec == 0.0:
                elec = site.Z_elec * (1.0 + (site.a_elec * G).square()).pow(-3)
            else:
                f_r = (
                    0.5
                    * torch.exp(-r_log / site.a_elec)
                    * torch.erfc((site.rc_elec - r_log) / site.sigma_elec)
                )
                f_r = f_r * (site.Z_elec / float((f_r * wr_log).sum().item()))
                elec = (f_r * wr_log) @ j0_log
            charge = elec - site.Z_nuc * torch.exp((-0.5 * (site.sigma_nuc**2)) * G_sq)
            pol = (
                (1.0 + (site.a_pol * G).square()).pow(-3)
                if (site.alpha > 0.0)
                else None
            )
            return elec, charge, pol

        # Solvent electron density kernel (cavity) and per-site kernels:
        n_fluid_samples = torch.zeros_like(G)
        solvent_charge: list[torch.Tensor] = []
        solvent_pol: list[torch.Tensor | None] = []
        for site in self._solvent_sites:
            elec, charge, pol = eval_site_kernels(site)
            solvent_charge.append(charge)
            solvent_pol.append(pol)
            for pos in site.positions:
                r_len = math.hypot(*pos)
                n_fluid_samples += elec * special.jl_by_xl(0, G * r_len)[0]
        self._n_fluid_samples = n_fluid_samples

        # Assemble fluid components (solvent + ions) and compute dipole/alpha bulk sums:
        components: list[tuple[float, tuple[FluidSite, ...], list[torch.Tensor]]] = [
            (self.N_bulk, self._solvent_sites, solvent_charge)
        ]
        ion_sites = get_ion_sites()
        for ion in self.ions:
            if ion.name in ion_sites:
                sites = ion_sites[ion.name]
            else:
                sites = (
                    FluidSite(
                        ion.name,
                        0,
                        ((0.0, 0.0, 0.0),),
                        Z_nuc=ion.Z,
                        sigma_nuc=max(ion.Rhs / 6.0, 0.25),
                    ),
                )
            charges = [eval_site_kernels(site)[1] for site in sites]
            components.append((ion.concentration, sites, charges))

        chi_rot = 0.0
        chi_pol = 0.0
        for N_comp, sites, charges in components:
            dipole = torch.zeros(3, dtype=torch.double, device=rc.device)
            alpha_tot = 0.0
            for site, chg in zip(sites, charges):
                q0 = float(chg[0].item())
                if q0 != 0.0:
                    pos_sum = torch.tensor(
                        site.positions, dtype=torch.double, device=rc.device
                    ).sum(dim=0)
                    dipole += q0 * pos_sum
                if site.alpha > 0.0:
                    alpha_tot += site.alpha * len(site.positions)
            dipole_sq = float(dipole.square().sum().item())
            if dipole_sq > 1e-12:
                chi_rot += N_comp * dipole_sq / (3.0 * self.T)
            chi_pol += N_comp * alpha_tot

        sqrt_Crot = (
            math.sqrt((self.epsilon_0 - self.epsilon_inf) / (4.0 * math.pi * chi_rot))
            if ((self.epsilon_0 > self.epsilon_inf) and (chi_rot > 0.0))
            else 1.0
        )
        eps_inf_eff = self.epsilon_inf if (chi_rot > 0.0) else self.epsilon_0
        sqrt_Cpol = (
            math.sqrt((eps_inf_eff - 1.0) / (4.0 * math.pi * chi_pol))
            if ((eps_inf_eff > 1.0) and (chi_pol > 0.0))
            else 1.0
        )

        # Build SVD rotational/translational response modes (molecules & ions):
        responses: list[_MultipoleResponse] = []
        for N_comp, sites, charges in components:
            prefac = math.sqrt(4.0 * math.pi * N_comp / self.T)
            for l in range(self.l_max + 1):
                V_mat = torch.zeros(
                    (nG, 2 * l + 1), dtype=torch.double, device=rc.device
                )
                i0, i1 = l * l, (l + 1) ** 2
                for site, chg in zip(sites, charges):
                    if not bool(chg.any()):
                        continue
                    V_site = prefac * chg
                    pos_t = torch.tensor(
                        site.positions, dtype=torch.double, device=rc.device
                    )
                    r_lens = pos_t.norm(dim=-1)
                    if (l > 0) and not bool((r_lens > 0.0).any()):
                        continue
                    Y_r = spherical_harmonics.get_harmonics(l, pos_t)[
                        i0:i1
                    ]  # (2l+1, n_pos)
                    jl_by_Gl = special.jl_by_xl(l, G[:, None] * r_lens[None, :])[l]
                    V_mat += V_site[:, None] * (jl_by_Gl @ Y_r.T)
                if not bool(V_mat.any()):
                    continue
                if l == 1:
                    dipole_active = V_mat[0].abs() > 1e-6
                    V_mat[:, dipole_active] *= sqrt_Crot
                U_svd, S_vals, _ = torch.linalg.svd(V_mat, full_matrices=False)
                for mode in range(len(S_vals)):
                    S_mode = float(S_vals[mode].item())
                    if S_mode * S_mode < 1e-3:
                        break
                    responses.append(
                        _MultipoleResponse(
                            l=l,
                            site_index=-1,
                            site_multiplicity=1,
                            V_samples=U_svd[:, mode] * S_mode,
                        )
                    )

        # Add atomic-site electronic polarizability modes (l = 1):
        if self.l_max >= 1:
            for i_site, (site, pol) in enumerate(zip(self._solvent_sites, solvent_pol)):
                if pol is not None:
                    V_pol = (sqrt_Cpol * math.sqrt(self.N_bulk * site.alpha)) * pol
                    responses.append(
                        _MultipoleResponse(
                            l=1,
                            site_index=i_site,
                            site_multiplicity=len(site.positions),
                            V_samples=V_pol,
                        )
                    )
        self._responses = responses

        # Tabulate bulk preconditioner kernel from diagonal of Hessian:
        diagH = G_sq / (4.0 * math.pi)
        for resp in responses:
            V_sq = resp.V_samples.square()
            if resp.site_multiplicity != 1:
                V_sq = resp.site_multiplicity * V_sq
            diagH = diagH + (G_sq**resp.l) * V_sq
        self._K_samples = torch.where(diagH > 1e-12, diagH.rsqrt(), 0.0)

    def set_grid(self, grid: Grid) -> None:
        """Bind SaLSA solver to `grid` and cache interpolated G-space kernels."""
        self.grid = grid
        self._cached_Gbasis = grid.lattice.Gbasis
        if not hasattr(self, "phi_tilde") or (self.phi_tilde.grid is not grid):
            self.phi_tilde = FieldH(grid)
        G_cart = grid.get_mesh("H").to(torch.double) @ grid.lattice.Gbasis.T
        self._G_cart = G_cart
        self._Gmag = G_cart.norm(dim=-1)
        self._Gsq = (
            grid.get_gradient_operator("H", self.zero_nyquist).imag.square().sum(dim=0)
        )
        self._Ytilde = spherical_harmonics.get_harmonics_tilde(self.l_max, G_cart)
        if self.zero_nyquist:
            grid.zero_nyquist(self._Ytilde, "H")

        Gmax = grid.get_Gmax()
        if Gmax > self._Gmax_radial:
            self._init_radial_kernels(Gmax)

        interp = Interpolator(self._Gmag, self._DG)
        self._n_fluid_grid = interp(quintic_spline.get_coeff(self._n_fluid_samples))
        self._K_kernel = interp(quintic_spline.get_coeff(self._K_samples))
        self._w_cavity = spherical_shell_kernel(self._Gmag, 2.0 * self.R_vdw)

        self._site_radii = [
            tuple(math.hypot(*pos) for pos in site.positions)
            for site in self._solvent_sites
        ]
        self._site_sf_grids = [
            torch.stack(
                [spherical_shell_kernel(self._Gmag, r) for r in radii],
                dim=0,
            ).sum(dim=0)
            for radii in self._site_radii
        ]
        self._disp_site_indices = [
            i_site
            for i_site, site in enumerate(self._solvent_sites)
            if (site.atomic_number != 0) and site.positions
        ]
        self._disp_site_weights = [
            (self._solvent_sites[i].atomic_number, self._site_sf_grids[i])
            for i in self._disp_site_indices
        ]

        if self._responses:
            V_all = torch.stack([resp.V_samples for resp in self._responses], dim=0)
            V_grids = interp(quintic_spline.get_coeff(V_all))
            self._V_all: torch.Tensor | None = V_all
        else:
            V_grids = torch.empty((0,) + tuple(grid.shapeH_mine), device=rc.device)
            self._V_all = None
        self._resp_grids = [
            (resp.l, resp.site_index, V_grids[i])
            for i, resp in enumerate(self._responses)
        ]
        self._stress_cache = None

    def _get_stress_kernels(self) -> _StressKernels:
        """Compute and cache derivative G-space kernels needed only for lattice stress."""
        if self._stress_cache is not None:
            return self._stress_cache
        grid = self.grid
        Gmag = self._Gmag
        inv_Gmag = torch.where(Gmag > 0.0, 1.0 / Gmag, 0.0)
        _, Ytilde_prime = spherical_harmonics.get_harmonics_tilde_and_prime(
            self.l_max, self._G_cart
        )
        if self.zero_nyquist:
            grid.zero_nyquist(Ytilde_prime, "H")
        interp_p = Interpolator(Gmag, self._DG, deriv=1)
        n_fluid_prime = (
            interp_p(quintic_spline.get_coeff(self._n_fluid_samples)) * inv_Gmag
        )
        if self._V_all is not None:
            V_primes = interp_p(quintic_spline.get_coeff(self._V_all)) * inv_Gmag
        else:
            V_primes = torch.empty((0,) + tuple(grid.shapeH_mine), device=rc.device)
        w_cavity_prime = spherical_shell_kernel_prime_by_G(Gmag, 2.0 * self.R_vdw)
        sf_primes = [
            torch.stack(
                [spherical_shell_kernel_prime_by_G(Gmag, r) for r in radii], dim=0
            ).sum(dim=0)
            for radii in self._site_radii
        ]
        disp_site_primes = [sf_primes[i] for i in self._disp_site_indices]
        self._stress_cache = _StressKernels(
            Ytilde_prime=Ytilde_prime,
            V_primes=V_primes,
            n_fluid_prime=n_fluid_prime,
            w_cavity_prime=w_cavity_prime,
            sf_primes=sf_primes,
            disp_site_primes=disp_site_primes,
        )
        return self._stress_cache

    def hessian(self, phi_tilde: FieldH) -> FieldH:
        """Apply nonlocal SaLSA operator `(Vc^-1 + chi(phi_tilde))`."""
        grid = self.grid
        out_data = (self._Gsq / (4.0 * math.pi)) * phi_tilde.data
        phi_data = phi_tilde.data
        for l, site_index, V_grid in self._resp_grids:
            s_data = (
                self.shape.data
                if (site_index < 0)
                else self._site_shapes[site_index].data
            )
            Yt_l = self._Ytilde[l * l : (l + 1) ** 2]
            V_phi = V_grid * phi_data
            grad_l_r = (~FieldH(grid, data=Yt_l * V_phi[None])).data
            s_grad_l_tilde = (~FieldR(grid, data=s_data[None] * grad_l_r)).data
            prefac = (4.0 * math.pi) / (2 * l + 1)
            out_data += prefac * V_grid * (Yt_l.conj() * s_grad_l_tilde).sum(dim=0)
        out = FieldH(grid, data=out_data)
        if self.zero_nyquist:
            out.zero_nyquist()
        return out

    def precondition(self, r_tilde: FieldH) -> FieldH:
        """Apply kinetic/susceptibility preconditioner with local inverse epsilon."""
        r_bar = ~r_tilde.convolve(self._K_kernel)
        return (~(self._eps_inv * r_bar)).convolve(self._K_kernel)

    @stopwatch
    def update(self, fields: CavityFields) -> None:
        """Solve SaLSA nonlocal response equations and accumulate energy/gradients."""
        if self.grid.lattice.Gbasis is not self._cached_Gbasis:
            self.set_grid(self.grid)
        n_in = fields.n
        rho_tilde = fields.rho_tilde
        assert rho_tilde is not None
        ions = fields.ions
        grid = self.grid

        if self.zero_nyquist:
            rho_tilde.zero_nyquist()
        phi_ext_tilde = self.coulomb.kernel_fluid(rho_tilde)

        # Build solvent-electron-convolved cavity density (including full core if present):
        n_cav_net_tilde = (~FieldR(grid, data=n_in.data[0])).data.clone()
        if (ions is not None) and ions.n_ions:
            pos_fluid, inv_dim_scale = fluid_ion_positions(ions, grid, fields.embedder)
            iG, sf_list, phases = structure_factors(ions, grid, pos_fluid)
            z_fc = z_full_core(ions)
            for sf, zf in zip(sf_list, z_fc):
                if zf:
                    n_cav_net_tilde += zf * sf
            ion_sf_cache: IonSFCache | None = IonSFCache(
                iG=iG,
                sf_list=sf_list,
                phases=phases,
                z_fc=z_fc,
                inv_dim_scale=inv_dim_scale,
            )
        else:
            ion_sf_cache = None

        n_cav = ~FieldH(grid, data=(self._n_fluid_grid * n_cav_net_tilde)[None])
        self._cavity.update_shape(CavityFields(n=n_cav))

        # Apply cavity masks (if any):
        masked = apply_cavity_mask(
            fields.mask,
            self._cavity.shape,
            self._cavity.shape_ion,
            embedder=fields.embedder,
        )
        if masked.shape_ion is not masked.shape:
            raise ValueError(
                "SaLSA does not support an independent ionic mask distinct from "
                "the dielectric mask"
            )
        self.shape = masked.shape

        shape_tilde = (~self.shape).data
        self._site_shapes = [
            ~FieldH(grid, data=sf_grid * shape_tilde) for sf_grid in self._site_sf_grids
        ]
        self._eps_inv = FieldR(
            grid, data=(1.0 + (self.epsilon_0 - 1.0) * self.shape.data).reciprocal()
        )

        n_iter = self.solve(rho_tilde, self.phi_tilde)
        log.info(f"  Fluid: SaLSA solve completed in {n_iter} iterations")

        # Electrostatic solvation energy and shape derivatives:
        self.energy["Acoulomb"] = -0.5 * (
            self.phi_tilde ^ self.hessian(self.phi_tilde)
        ) + ((self.phi_tilde - 0.5 * phi_ext_tilde) ^ rho_tilde)

        need_forces = (ions is not None) and ions.positions.requires_grad
        need_stress = fields.lattice_grad is not None
        need_shape_grad = n_in.requires_grad or need_forces or need_stress
        sk = self._get_stress_kernels() if need_stress else None
        if sk is not None:
            G_cart_perm = self._G_cart.permute(3, 0, 1, 2)
        if need_shape_grad:
            A_shape = torch.zeros_like(self.shape.data)
            A_site_shapes = [
                torch.zeros_like(self.shape.data) for _ in self._site_shapes
            ]
            phi_data = self.phi_tilde.data
            for i_resp, (l, site_index, V_grid) in enumerate(self._resp_grids):
                Yt_l = self._Ytilde[l * l : (l + 1) ** 2]
                grad_l_r = (~FieldH(grid, data=Yt_l * (V_grid * phi_data)[None])).data
                contrib = (-2.0 * math.pi / (2 * l + 1)) * grad_l_r.square().sum(dim=0)
                if site_index < 0:
                    A_shape += contrib
                else:
                    A_site_shapes[site_index] += contrib
                if sk is not None:
                    assert fields.lattice_grad is not None
                    s_data = (
                        self.shape.data
                        if (site_index < 0)
                        else self._site_shapes[site_index].data
                    )
                    s_grad_l_tilde = (~FieldR(grid, data=s_data[None] * grad_l_r)).data
                    prefac = (4.0 * math.pi) / (2 * l + 1)
                    Yt_l_prime = sk.Ytilde_prime[:, l * l : (l + 1) ** 2]
                    V_prime_by_G = sk.V_primes[i_resp]
                    s_conj = (prefac * s_grad_l_tilde).conj()
                    rhs_b = V_grid * (s_conj[None] * Yt_l_prime).sum(dim=1) + (
                        s_conj * Yt_l
                    ).sum(dim=0)[None] * (V_prime_by_G * G_cart_perm)
                    fields.lattice_grad += FieldH(
                        grid, data=G_cart_perm[:, None].to(torch.cdouble)
                    ) ^ FieldH(grid, data=rhs_b[None, :] * phi_data)
            shape_tilde_field = FieldH(grid, data=shape_tilde)
            active_sites = {
                site_index for _, site_index, _ in self._resp_grids if site_index >= 0
            }
            for i_site, (A_site, sf_grid) in enumerate(
                zip(A_site_shapes, self._site_sf_grids)
            ):
                if i_site in active_sites:
                    A_site_tilde = ~FieldR(grid, data=A_site)
                    A_shape += (~A_site_tilde.convolve(sf_grid)).data
                    if sk is not None:
                        assert fields.lattice_grad is not None
                        fields.lattice_grad += convolve_stress(
                            self._G_cart,
                            sk.sf_primes[i_site],
                            A_site_tilde,
                            shape_tilde_field,
                        )
            self.shape.requires_grad_(True)
            self.shape.grad = FieldR(grid, data=A_shape)

        # WDA cavitation and atomic-site dispersion contributions:
        wda_cavitation(
            self.shape,
            N_bulk=self.N_bulk,
            R_vdw=self.R_vdw,
            P_vap=self.P_vap,
            sigma_bulk=self.sigma_bulk,
            T=self.T,
            energy=self.energy,
            w_cavity=self._w_cavity,
            lattice_grad=fields.lattice_grad,
            G_cart=self._G_cart,
            w_cavity_prime_by_G=(sk.w_cavity_prime if (sk is not None) else None),
        )
        fluid_dispersion(
            self.shape,
            ions,
            site_weights=self._disp_site_weights,
            scale=self.vdw_scale,
            N_bulk=self.N_bulk,
            embedder=fields.embedder,
            energy=self.energy,
            Gmag=self._Gmag,
            lattice_grad=fields.lattice_grad,
            G_cart=self._G_cart,
            site_weight_derivs=(sk.disp_site_primes if (sk is not None) else None),
        )

        # Finite-nuclear-width chemical potential correction:
        phi_ext_tilde.o += fields.phi_o_offset
        self.energy["muShift"] = -fields.phi_o_offset * rho_tilde.integral()

        # Volume, Coulomb self-energy, and vacuum kinetic stress:
        if need_stress:
            assert fields.lattice_grad is not None
            Dphi = ~self.phi_tilde.gradient(zero_nyquist=self.zero_nyquist)
            fields.lattice_grad += (
                (self.energy["Acoulomb"] + self.energy["muShift"])
                * torch.eye(3, dtype=torch.double, device=rc.device)
                - 0.5 * self.coulomb.kernel_fluid.stress(rho_tilde, rho_tilde)
                + vector_field_stress(Dphi * (-1.0 / (4.0 * math.pi)), Dphi)
            )

        # Propagate gradients back to solute electron density, ions, and charge:
        if need_shape_grad:
            masked.propagate_grad()
            n_cav.requires_grad_(True, clear=True)
            self._cavity.propagate_shape_grad(CavityFields(n=n_cav))
            assert n_cav.grad is not None
            n_cav_grad_tilde = ~n_cav.grad[0]
            A_n_cav_tilde = self._n_fluid_grid * n_cav_grad_tilde.data
            if sk is not None:
                assert fields.lattice_grad is not None
                fields.lattice_grad += convolve_stress(
                    self._G_cart,
                    sk.n_fluid_prime,
                    n_cav_grad_tilde,
                    FieldH(grid, data=n_cav_net_tilde),
                )
            if n_in.requires_grad and (n_in.grad is not None):
                n_in.grad.data[0] += (~FieldH(grid, data=A_n_cav_tilde)).data
            if ion_sf_cache is not None:
                assert ions is not None
                if need_forces:
                    sf_grads = [
                        (zf * A_n_cav_tilde) if zf else None for zf in ion_sf_cache.z_fc
                    ]
                    accumulate_sf_forces(
                        ions,
                        grid,
                        ion_sf_cache.iG,
                        ion_sf_cache.phases,
                        sf_grads,
                        ion_sf_cache.inv_dim_scale,
                    )
                if need_stress:
                    assert fields.lattice_grad is not None
                    eye3 = torch.eye(3, dtype=torch.double, device=rc.device)
                    A_n_cav_field = FieldH(grid, data=A_n_cav_tilde)
                    for sf, zf in zip(ion_sf_cache.sf_list, ion_sf_cache.z_fc):
                        if zf:
                            fields.lattice_grad -= (
                                zf * (A_n_cav_field ^ FieldH(grid, data=sf))
                            ) * eye3

        if rho_tilde.requires_grad:
            grad_rho = self.phi_tilde - phi_ext_tilde
            if self.zero_nyquist:
                grad_rho.zero_nyquist()
            rho_tilde.grad += grad_rho


# --- Internal caches and SaLSA solvent parameter table ---


class _MultipoleResponse(NamedTuple):
    """One SVD/polarizability angular-momentum component of nonlocal susceptibility."""

    l: int  #: Angular momentum order (0 <= l <= l_max)
    site_index: int  #: -1 for molecular multipole (`shape`), >=0 for `site_shapes[i]`
    site_multiplicity: int  #: Number of equivalent sites represented
    V_samples: torch.Tensor  #: 1D radial kernel samples on uniform `G` grid (`_DG`)


class _StressKernels(NamedTuple):
    """Cached derivative G-space kernels needed only for lattice stress."""

    Ytilde_prime: torch.Tensor
    V_primes: torch.Tensor
    n_fluid_prime: torch.Tensor
    w_cavity_prime: torch.Tensor
    sf_primes: list[torch.Tensor]
    disp_site_primes: list[torch.Tensor]


class SaLSA_Params(NamedTuple):
    """Dispersion scale parameters for the SaLSA solvation model."""

    vdw_scale: float  #: Dispersion scaling factor (D2 s6)


@cache
def _get_salsa_params() -> dict[str, SaLSA_Params]:
    """Return cached dispersion scaling parameters for SaLSA solvents."""
    return {
        "H2O": SaLSA_Params(vdw_scale=0.50),
        "CHCl3": SaLSA_Params(vdw_scale=0.88),
        "CCl4": SaLSA_Params(vdw_scale=1.06),
        "CH3CN": SaLSA_Params(vdw_scale=0.37),
    }
