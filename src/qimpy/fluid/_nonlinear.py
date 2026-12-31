"""Nonlinear Poisson-Boltzmann / saturating dielectric + steric ion solvation model."""

from __future__ import annotations
from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
import torch

from qimpy import Energy, TreeNode, log, rc
from qimpy.algorithms import Minimize, MinimizeState
from qimpy.grid import FieldH, FieldR, Grid
from qimpy.grid.coulomb import Coulomb
from qimpy.io import CheckpointPath, InvalidInputException
from qimpy.math import quintic_spline
from qimpy.profiler import stopwatch
from ._solvent_properties import (
    DEFAULT_TEMPERATURE,
    FluidIon,
    calc_kappa_sq,
    format_T,
    get_dielectric_properties,
    log_electrolyte,
    resolve_ions,
    set_component_properties,
)
from . import variants
from ._cavity import (
    CavityFields,
    Variant,
    init_variant,
    load_fluid_state,
    update_variant_energy,
)
from ._mask import apply_cavity_mask
from ._nonlocal import vector_field_stress


class Nonlinear(Minimize[FieldH]):
    """Nonlinear dielectric and steric-modified Poisson-Boltzmann solvation model.

    Implements rotational dipolar saturation with electronic polarizability
    (`linear_dielectric=False`) and asymmetric finite-size hard-sphere ionic
    screening (`linear_screening=False`), as defined in:

        D. Gunceler, K. Letchworth-Weaver, R. Sundararaman, K. A. Schwarz,
        and T. A. Arias, Modelling Simul. Mater. Sci. Eng. 21, 074005 (2013).
    """

    grid: Grid
    coulomb: Coulomb
    epsilon_0: float  #: Bulk static dielectric constant
    epsilon_inf: float  #: Optical (high-frequency) dielectric constant
    p_mol: float  #: Permanent molecular dipole moment [e*a0]
    N_bulk: float  #: Bulk solvent number density [a0^-3]
    T: float  #: Temperature [Eh]
    ions: list[FluidIon]  #: Resolved bulk electrolyte ion species
    screening_length: (
        float | None
    )  #: Derived bulk Debye screening length [a0] (or None)
    variant: Variant  #: Cavity shape and cavitation variant
    zero_nyquist: bool  #: Whether to zero Nyquist frequencies in Poisson operators
    energy: Energy  #: Solvation energy components

    phi_tilde: FieldH  #: Total electrostatic potential (variational solver state)
    _dielectric: _DielectricLookup
    _screening: _ScreeningLookup | None
    _Gsq: torch.Tensor  #: Squared G-vector magnitudes on grid
    _Kdiag: torch.Tensor  #: Diagonal G-space preconditioner kernel
    _n_iter_last: int

    def __init__(
        self,
        *,
        grid: Grid,
        coulomb: Coulomb,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        n_iterations: int = 100,
        energy_threshold: float = 1e-11,
        grad_threshold: float = 1e-6,
        n_consecutive: int = 2,
        method: str = "cg",
        cg_type: str = "polak-ribiere",
        line_minimize: str = "auto",
        epsilon_0: float | None = None,
        epsilon_inf: float | None = None,
        p_mol: float | None = None,
        N_bulk: float | None = None,
        T: float = DEFAULT_TEMPERATURE,
        ions: Mapping[str, Any] | str | None = None,
        linear_dielectric: bool = False,
        linear_screening: bool = False,
        solvent: str = "",
        GLSSA13: dict | variants.GLSSA13 | None = None,
        SS17: dict | variants.SS17 | None = None,
        LA12: dict | variants.LA12 | None = None,
        SoftSphere: dict | variants.SoftSphere | None = None,
        CANON: dict | variants.CANON | None = None,
        SGA13: dict | variants.SGA13 | None = None,
        custom: Variant | None = None,
        zero_nyquist: bool = True,
        verbose: bool = False,
    ) -> None:
        """Initialize nonlinear Poisson-Boltzmann solvation solver.

        Parameters
        ----------
        n_iterations
            :yaml:`Maximum number of conjugate-gradient minimization iterations.`
        energy_threshold
            :yaml:`Convergence threshold on free-energy change.`
        grad_threshold
            :yaml:`Convergence threshold on preconditioned gradient norm.`
        n_consecutive
            :yaml:`Number of consecutive iterations thresholds must hold.`
        method
            :yaml:`Minimization algorithm ('cg' or 'l-bfgs').`
        cg_type
            :yaml:`Conjugate-gradient update formula.`
        line_minimize
            :yaml:`Line-minimization scheme ('auto', 'constant', 'quadratic', or 'wolfe').`
        epsilon_0
            :yaml:`Bulk static dielectric constant (overrides solvent default).`
        epsilon_inf
            :yaml:`Optical dielectric constant for electronic polarizability.`
        p_mol
            :yaml:`Molecular dipole moment in e*a0 (overrides solvent default).`
        N_bulk
            :yaml:`Bulk solvent molecular number density in a0^-3.`
        T
            :yaml:`Fluid temperature (in Hartree, overrides parent Fluid value).`
        ions
            :yaml:`Bulk electrolyte ion concentrations/overrides (overrides parent Fluid).`
        linear_dielectric
            :yaml:`Use linearized dielectric response instead of rotational saturation.`
        linear_screening
            :yaml:`Use linearized Debye screening instead of steric hard-sphere ions.`
        GLSSA13
            :yaml:`GLSSA13 isodensity cavity variant (default).`
        SS17
            :yaml:`SS17 refit isodensity cavity variant.`
        LA12
            :yaml:`LA12 purely electrostatic isodensity cavity variant.`
        SoftSphere
            :yaml:`Soft-sphere atomic-radii (NESS) cavity variant.`
        CANON
            :yaml:`CANON nonlocal charge-asymmetric cavity variant.`
        SGA13
            :yaml:`SGA13 nonlocal WDA cavitation and dispersion cavity variant.`
        custom
            Optional custom cavity instance implementing :class:`qimpy.fluid.Variant`.
        zero_nyquist
            :yaml:`Whether to zero Nyquist frequencies in Poisson-Boltzmann operator.`
        verbose
            :yaml:`Whether to log nonlinear-solver iteration progress.`
        """
        super().__init__(
            checkpoint_in=checkpoint_in,
            group=grid.group,
            name=("  Fluid" if bool(verbose) else ""),
            n_iterations=int(n_iterations),
            energy_threshold=float(energy_threshold),
            extra_thresholds={"|grad|": float(grad_threshold)},
            n_consecutive=int(n_consecutive),
            method=str(method),
            cg_type=str(cg_type),
            line_minimize=str(line_minimize),
            converge_on="all",
        )
        self.grid = grid
        self.coulomb = coulomb
        self.T = float(T)
        self.zero_nyquist = bool(zero_nyquist)
        self._linear_dielectric = bool(linear_dielectric)
        self._linear_screening = bool(linear_screening)
        set_component_properties(
            solvent,
            get_dielectric_properties(),
            dict(
                epsilon_0=epsilon_0,
                epsilon_inf=epsilon_inf,
                p_mol=p_mol,
                N_bulk=N_bulk,
            ),
            self,
        )
        self._dielectric = _DielectricLookup(
            linear=linear_dielectric,
            T=self.T,
            N_mol=self.N_bulk,
            p_mol=self.p_mol,
            eps_bulk=self.epsilon_0,
            eps_inf=self.epsilon_inf,
        )

        # Configure optional ionic screening:
        self.ions = resolve_ions(ions)
        self._screening, self.screening_length = _init_screening(
            linear=linear_screening,
            T=self.T,
            eps_bulk=self.epsilon_0,
            ions=self.ions,
        )
        diel_mode = (
            "linear" if self._linear_dielectric else "nonlinear (rotational saturation)"
        )
        ion_mode = "linear Debye" if self._linear_screening else "steric nonlinear"
        log.info(f"Model: Nonlinear  solvent: {solvent!r}  T: {format_T(self.T)}")
        log.info(
            f"  Dielectric: {diel_mode}  epsilon_0: {self.epsilon_0:g}"
            f"  epsilon_inf: {self.epsilon_inf:g}  p_mol: {self.p_mol:g} e*a0"
            f"  N_bulk: {self.N_bulk:g} a0^-3"
        )
        log_electrolyte(self.ions, self.screening_length, mode=ion_mode)
        log.info(
            f"  Solver: {self.method}  energy_threshold: {self.energy_threshold:g}"
            f"  grad_threshold: {float(grad_threshold):g}"
            f"  n_iterations: {self.n_iterations}"
            f"  zero_nyquist: {self.zero_nyquist}"
        )

        init_variant(
            self,
            checkpoint_in,
            custom,
            TreeNode.ChildOptions(
                "GLSSA13",
                variants.GLSSA13,
                GLSSA13,
                solvent=solvent,
                linear=False,
            ),
            TreeNode.ChildOptions(
                "SS17",
                variants.SS17,
                SS17,
                solvent=solvent,
                linear=False,
            ),
            TreeNode.ChildOptions("LA12", variants.LA12, LA12, solvent=solvent),
            TreeNode.ChildOptions(
                "SoftSphere",
                variants.SoftSphere,
                SoftSphere,
                solvent=solvent,
                linear=False,
            ),
            TreeNode.ChildOptions("CANON", variants.CANON, CANON, solvent=solvent),
            TreeNode.ChildOptions(
                "SGA13", variants.SGA13, SGA13, solvent=solvent, T=self.T
            ),
        )
        self.energy = Energy(name="Afluid")
        self._n_iter_last = 0
        self._phi_loaded = False
        self.set_grid(grid)

    def load_state(self, cp_path: CheckpointPath) -> None:
        """Load saved fluid electrostatic potential `phi` from `cp_path`."""
        if (phi_tilde := load_fluid_state(self.grid, cp_path)) is not None:
            self.phi_tilde = phi_tilde
            self._phi_loaded = True

    def save_variable_groups(self) -> dict[str, str | None]:
        """Return saveable fluid variables and default group names."""
        variables: dict[str, str | None] = {
            "phi": "state",
            "shape": None,
            "shape_ion": None,
            "eps": None,
            "rho_bound": None,
            "rho": None,
        }
        if self._screening is not None:
            variables["rho_ion"] = None
        return variables

    def get_save_fields(self, variables: Sequence[str]) -> dict[str, FieldR]:
        """Return requested real-space fluid fields on `self.grid`."""
        fields: dict[str, FieldR] = {}
        if "phi" in variables:
            fields["phi"] = ~self.phi_tilde
        if self._shape is None:
            return fields
        if "shape" in variables:
            fields["shape"] = self._shape
        if ("shape_ion" in variables) and (self._shape_ion is not None):
            fields["shape_ion"] = self._shape_ion

        need_eps = "eps" in variables
        need_bound = ("rho_bound" in variables) or ("rho" in variables)
        rho_bound: FieldR | None = None
        rho_ion: FieldR | None = None
        if need_eps or need_bound:
            s = self._shape.data
            Dphi = (~self.phi_tilde.gradient(zero_nyquist=self.zero_nyquist)).data
            _, A_Dphi, _ = self._dielectric.apply(
                s, Dphi, need_dphi=True, need_shape=False
            )
            assert A_Dphi is not None
            if need_eps:
                if self._dielectric.poly_coeff is None:
                    chi_eff = self._dielectric.chi_bulk * s
                else:
                    E_sq = Dphi.square().sum(dim=0)
                    chi_eff = torch.where(
                        E_sq > 1e-30,
                        (A_Dphi * Dphi).sum(dim=0) / E_sq.clamp(min=1e-30),
                        self._dielectric.chi_bulk * s,
                    )
                fields["eps"] = FieldR(self.grid, data=1.0 + 4.0 * math.pi * chi_eff)
            if need_bound:
                rho_bound = ~(
                    (~FieldR(self.grid, data=A_Dphi)).divergence(
                        zero_nyquist=self.zero_nyquist
                    )
                )
                if "rho_bound" in variables:
                    fields["rho_bound"] = rho_bound

        if (
            self._screening is not None
            and (self._shape_ion is not None)
            and (("rho_ion" in variables) or ("rho" in variables))
        ):
            _, A_phi, _ = self._screening.apply(
                self._shape_ion.data,
                (~self.phi_tilde).data,
                need_phi=True,
                need_shape=False,
            )
            assert A_phi is not None
            rho_ion = FieldR(self.grid, data=-A_phi)
            if "rho_ion" in variables:
                fields["rho_ion"] = rho_ion

        if "rho" in variables:
            assert rho_bound is not None
            fields["rho"] = rho_bound if (rho_ion is None) else (rho_bound + rho_ion)
        return fields

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["n_iterations"] = self.n_iterations
        attrs["energy_threshold"] = self.energy_threshold
        attrs["grad_threshold"] = self.extra_thresholds["|grad|"]
        attrs["n_consecutive"] = self.n_consecutive
        attrs["method"] = self.method
        attrs["cg_type"] = self.cg_type
        attrs["line_minimize"] = self.line_minimize
        attrs["epsilon_0"] = self.epsilon_0
        attrs["epsilon_inf"] = self.epsilon_inf
        attrs["p_mol"] = self.p_mol
        attrs["N_bulk"] = self.N_bulk
        attrs["linear_dielectric"] = self._linear_dielectric
        attrs["linear_screening"] = self._linear_screening
        attrs["zero_nyquist"] = self.zero_nyquist
        attrs["verbose"] = bool(self.name)

    @property
    def need_sigma(self) -> bool:
        """Whether active cavity variant uses `sigma = |grad n|^2` from DFT."""
        return bool(getattr(self.variant, "need_sigma", False))

    def set_grid(self, grid: Grid) -> None:
        """Configure potential field and diagonal G-space preconditioner on `grid`."""
        self.grid = grid
        self._cached_Gbasis = grid.lattice.Gbasis
        self._shape = None
        self._shape_ion = None
        if not hasattr(self, "phi_tilde") or (self.phi_tilde.grid is not grid):
            self.phi_tilde = FieldH(grid)
        self._Gsq = (
            grid.get_gradient_operator("H", self.zero_nyquist).imag.square().sum(dim=0)
        )
        if self._screening is None:
            kappa_sq = 0.0
        else:
            assert self.screening_length is not None
            kappa_sq = self.epsilon_0 / (self.screening_length**2)
        Kinv = (self.epsilon_0 * self._Gsq + kappa_sq) / (4.0 * np.pi)
        cut = 1e-12
        self._Kdiag = torch.clamp(Kinv, min=cut).reciprocal()
        self._Kdiag[Kinv < cut] = 0.0

    def constrain(self, v: FieldH) -> FieldH:
        """Apply Nyquist zeroing and zero `G=0` for unscreened fluids."""
        if self.zero_nyquist:
            v.zero_nyquist()
        if self._screening is None:
            v.o = 0.0
        return v

    def step(self, direction: FieldH, step_size: float) -> None:
        """Advance potential state along `direction` by `step_size`."""
        self.phi_tilde += step_size * direction

    def report(self, i_iter: int) -> bool:
        """Record latest iteration count for logging."""
        self._n_iter_last = i_iter
        return False

    def compute(self, state: MinimizeState[FieldH], energy_only: bool) -> None:
        """Evaluate variational Poisson-Boltzmann objective `PhiPB` and gradient."""
        phi_tilde = self.phi_tilde
        shape = self.variant.shape if (self._shape is None) else self._shape
        s = shape.data

        # Vacuum electrostatic energy and external solute coupling:
        Kinv_phi = FieldH(self.grid, data=(self._Gsq / (4.0 * np.pi)) * phi_tilde.data)
        A_vac_minus_coul = (0.5 * Kinv_phi - self._rho_tilde) ^ phi_tilde

        # Solvent dielectric and optional ionic screening contributions:
        Dphi = (~phi_tilde.gradient(zero_nyquist=self.zero_nyquist)).data
        A_diel, A_Dphi, _ = self._dielectric.apply(
            s, Dphi, need_dphi=(not energy_only), need_shape=False
        )
        A = A_diel

        A_phi: torch.Tensor | None = None
        if self._screening is not None:
            s_ion = (
                self.variant.shape_ion if (self._shape_ion is None) else self._shape_ion
            ).data
            phi_r = (~phi_tilde).data
            A_ion, A_phi, _ = self._screening.apply(
                s_ion, phi_r, need_phi=(not energy_only), need_shape=False
            )
            A = A + A_ion

        A_int = FieldR(self.grid, data=A).integral()
        state.energy["PhiPB"] = (self._A0 + A_vac_minus_coul + A_int).detach()

        # Assemble constrained gradient (and preconditioned gradient):
        if not energy_only:
            assert A_Dphi is not None
            grad_phi_tilde = -(~FieldR(self.grid, data=A_Dphi)).divergence(
                zero_nyquist=self.zero_nyquist
            )
            if A_phi is not None:
                grad_phi_tilde += ~FieldR(self.grid, data=A_phi)
            grad_phi_tilde += Kinv_phi - self._rho_tilde
            grad = self.constrain(grad_phi_tilde)
            K_grad = self.constrain(grad.convolve(self._Kdiag))
            state.gradient = grad
            state.K_gradient = K_grad
            state.extra = grad.vdot(K_grad).clamp(min=0.0).sqrt()[None]

    @stopwatch
    def update(self, fields: CavityFields) -> None:
        """Solve nonlinear Poisson-Boltzmann equation and update energy and gradients."""
        if self.grid.lattice.Gbasis is not self._cached_Gbasis:
            self.set_grid(self.grid)
        n = fields.n
        rho_tilde = fields.rho_tilde
        assert rho_tilde is not None
        ions = fields.ions
        if self.zero_nyquist:
            rho_tilde.zero_nyquist()
        phi_ext_tilde = self.coulomb.kernel_fluid(rho_tilde)
        fields.phi_ext_tilde = phi_ext_tilde
        fields.coulomb = self.coulomb
        self.variant.update_shape(fields)

        # Apply cavity masks (if any):
        masked = apply_cavity_mask(
            fields.mask,
            self.variant.shape,
            self.variant.shape_ion,
            embedder=fields.embedder,
        )
        shape = masked.shape
        shape_ion = masked.shape_ion
        self._shape = shape
        self._shape_ion = shape_ion

        # Guard against unbounded PhiPB when solute charge exceeds steric ion capacity:
        if (self._screening is not None) and (not self._screening.linear):
            Q_solute = rho_tilde.integral().item()
            if Q_solute != 0.0:
                q_max_density = (
                    self._screening.q_max_pos
                    if (Q_solute > 0.0)
                    else self._screening.q_max_neg
                )
                Q_max = shape_ion.integral().item() * q_max_density
                assert abs(Q_solute) <= Q_max, (
                    f"|Q_solute| = {abs(Q_solute):.6g} exceeds maximum steric "
                    f"ionic screening capacity Q_max = {Q_max:.6g} of the fluid cell."
                )

        # Store solute charge and minimize variational Poisson-Boltzmann functional:
        self._rho_tilde = rho_tilde
        self._A0 = 0.5 * (rho_tilde ^ phi_ext_tilde)
        self.constrain(self.phi_tilde)
        self.minimize()
        log.info(
            f"  Fluid: nonlinear solve completed in {self._n_iter_last} iterations"
        )

        # Evaluate electrostatic energy and cavity/solute gradients at solution:
        phi_tilde = self.phi_tilde
        s = shape.data
        s_ion = shape_ion.data
        need_forces = (ions is not None) and ions.positions.requires_grad
        need_n_grad = n.requires_grad or (
            (fields.sigma is not None) and fields.sigma.requires_grad
        )
        need_stress = fields.lattice_grad is not None
        need_shape_grad = need_n_grad or need_forces or need_stress

        Kinv_phi = FieldH(self.grid, data=(self._Gsq / (4.0 * np.pi)) * phi_tilde.data)
        minus_F_vac = -0.5 * (Kinv_phi ^ phi_tilde)
        Dphi = (~phi_tilde.gradient(zero_nyquist=self.zero_nyquist)).data
        F_diel, F_Dphi, F_shape_diel = self._dielectric.apply(
            s, Dphi, need_dphi=need_stress, need_shape=need_shape_grad
        )
        F = F_diel
        F_shape = F_shape_diel
        F_shape_ion: torch.Tensor | None = None
        if self._screening is not None:
            phi_r = (~phi_tilde).data
            F_ion, _, F_shape_ion = self._screening.apply(
                s_ion, phi_r, need_phi=False, need_shape=need_shape_grad
            )
            F = F + F_ion
            if (
                (F_shape is not None)
                and (F_shape_ion is not None)
                and (shape_ion is shape)
            ):
                F_shape = F_shape + F_shape_ion

        self.energy["Acoulomb"] = (
            minus_F_vac
            - FieldR(self.grid, data=F).integral()
            + (phi_tilde ^ rho_tilde)
            - self._A0
        ).detach()

        if need_shape_grad:
            assert F_shape is not None
            shape.requires_grad_(True)
            shape.grad = FieldR(self.grid, data=-F_shape)
            if (shape_ion is not shape) and (F_shape_ion is not None):
                shape_ion.requires_grad_(True)
                shape_ion.grad = FieldR(self.grid, data=-F_shape_ion)

        # Cavitation terms:
        update_variant_energy(self.variant, self.energy, fields, masked)

        # Corrections due to ion width:
        phi_ext_tilde.o += fields.phi_o_offset
        self.energy["muShift"] = -fields.phi_o_offset * rho_tilde.integral()

        # Stress from electrostatics and volume terms:
        if need_stress:
            assert (fields.lattice_grad is not None) and (F_Dphi is not None)
            Dphi_field = FieldR(self.grid, data=Dphi)
            fields.lattice_grad += (
                (self.energy["Acoulomb"] + self.energy["muShift"])
                * torch.eye(3, dtype=torch.double, device=rc.device)
                - 0.5 * self.coulomb.kernel_fluid.stress(rho_tilde, rho_tilde)
                + vector_field_stress(Dphi_field * (-1.0 / (4.0 * np.pi)), Dphi_field)
                + vector_field_stress(FieldR(self.grid, data=-F_Dphi), Dphi_field)
            )

        # Propagate gradients as needed:
        if need_shape_grad or rho_tilde.requires_grad:
            masked.propagate_grad()
            self.variant.propagate_shape_grad(fields)
        if rho_tilde.requires_grad:
            grad_rho = phi_tilde - phi_ext_tilde
            if self.zero_nyquist:
                grad_rho.zero_nyquist()
            rho_tilde.grad += grad_rho


# --- Compiled pointwise spline + nonlinear response kernels ---


def _eval_poly_01(
    x: torch.Tensor,
    inv_dx: float,
    poly_coeff: torch.Tensor,
    need_deriv: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Evaluate 1D piecewise quintic spline value (and optional derivative) via Horner."""
    t = x.reshape(-1) * inv_dx
    i = torch.floor(t).to(torch.long)
    t = t - i
    p = poly_coeff[i]
    p0 = p[:, 0]
    p1 = p[:, 1]
    p2 = p[:, 2]
    p3 = p[:, 3]
    p4 = p[:, 4]
    p5 = p[:, 5]
    val = (((((p5 * t + p4) * t + p3) * t + p2) * t + p1) * t + p0).view(x.shape)
    if need_deriv:
        dval: torch.Tensor | None = (
            ((((5.0 * p5 * t + 4.0 * p4) * t + 3.0 * p3) * t + 2.0 * p2) * t + p1)
            * inv_dx
        ).view(x.shape)
    else:
        dval = None
    return val, dval


def _dielectric_kernel(
    s: torch.Tensor,
    Dphi: torch.Tensor,
    poly_coeff: torch.Tensor,
    inv_dx: float,
    p_by_T: float,
    need_dphi: bool,
    need_shape: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused kernel for nonlinear dipolar saturation + optical polarizability."""
    # Map dimensionless field x = p*|grad phi|/T onto bounded [0, 1] spline domain:
    E_sq = Dphi.square().sum(dim=0)
    x = p_by_T * E_sq.sqrt()
    inv_xp1 = 1.0 / (1.0 + x)
    x_mapped = (x * inv_xp1).clamp(max=1.0 - 1e-13)

    # Evaluate splined F(x)/x^2 and assemble energy + field/shape derivatives:
    f_by_x_sq, df_by_x_sq = _eval_poly_01(x_mapped, inv_dx, poly_coeff, need_dphi)
    F = f_by_x_sq * (x * x)
    A_Dphi: torch.Tensor | None = None
    if df_by_x_sq is not None:
        F_E_by_E = (df_by_x_sq * x_mapped * inv_xp1 + 2.0 * f_by_x_sq) * (
            p_by_T * p_by_T
        )
        A_Dphi = (s * F_E_by_E) * Dphi
    return s * F, A_Dphi, (F if need_shape else None)


def _screening_kernel(
    s: torch.Tensor,
    phi: torch.Tensor,
    poly_coeff: torch.Tensor,
    inv_dx: float,
    Z_by_T: float,
    NT: float,
    need_phi: bool,
    need_shape: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused kernel for asymmetric hard-sphere-packing ionic screening."""
    # Map dimensionless potential V = Z*phi/T onto [0, 2] coordinate (V_mapped + 1):
    V = Z_by_T * phi
    sqrt_term = torch.sqrt(1.0 + 4.0 * V * V)
    inv_1p_sqrt = 1.0 / (1.0 + sqrt_term)
    V_mapped_p1 = (1.0 + 2.0 * V * inv_1p_sqrt).clamp(min=1e-13, max=2.0 - 1e-13)

    # Spline stores 1 / (1 + F/(N_ion*T)) so both V -> +/-inf tails decay smoothly to 0:
    E_inv, dE_inv = _eval_poly_01(V_mapped_p1, inv_dx, poly_coeff, need_phi)
    E = 1.0 / E_inv
    F = (E - 1.0) * NT
    A_phi: torch.Tensor | None = None
    if dE_inv is not None:
        V_mapped_phi = (2.0 * Z_by_T) * inv_1p_sqrt / sqrt_term
        A_phi = s * ((-E * E * NT) * dE_inv * V_mapped_phi)
    return s * F, A_phi, (F if need_shape else None)


# --- Nonlinear dielectric & steric screening lookup helpers ---


class _DielectricLookup:
    """Rotational dipole saturation + optical polarizability energy evaluator."""

    _DX: float = (
        1.0 / 512.0
    )  #: Uniform grid spacing in mapped variable x/(1+x) in [0, 1]

    def __init__(
        self,
        *,
        linear: bool,
        T: float,
        N_mol: float,
        p_mol: float,
        eps_bulk: float,
        eps_inf: float,
    ) -> None:
        """Tabulate nonlinear dielectric response `F(|nabla phi|)/x^2` as a quintic spline."""
        if p_mol <= 0.0:
            raise InvalidInputException(
                "Nonlinear fluid requires positive dipole moment `p_mol`."
            )
        self.linear = bool(linear)
        self.chi_bulk = (eps_bulk - 1.0) / (4.0 * math.pi)
        Np = N_mol * p_mol
        self.p_by_T = p_mol / T
        NT = N_mol * T
        # Self-consistent Kirkwood-like local-field correlation parameter alpha and optical term X:
        alpha = 3.0 - 4.0 * math.pi * Np * p_mol / (T * (eps_bulk - eps_inf))
        if alpha < 0.0:
            raise InvalidInputException(
                "Nonlinear dielectric parameters imply negative dipole correlation (alpha < 0); "
                "reduce `p_mol` or `epsilon_inf`."
            )
        if linear:
            self.poly_coeff = None
            return
        from scipy import optimize

        X = (eps_inf - 1.0) * T / (4.0 * math.pi * Np * p_mol)

        def calc_functions(eps: float) -> tuple[float, float]:
            """Return `(L(eps)/eps, ln(sinh(eps)/eps))` with small/large-`eps` asymptotics."""
            eps_sq = eps * eps
            if eps < 0.1:
                frac = 1.0 / 3.0 + eps_sq * (
                    -1.0 / 45.0 + eps_sq * (2.0 / 945.0 - eps_sq / 4725.0)
                )
                logsinch = eps_sq * (
                    1.0 / 6.0 + eps_sq * (-1.0 / 180.0 + eps_sq / 2835.0)
                )
                return frac, logsinch
            frac = (eps / math.tanh(eps) - 1.0) / eps_sq
            logsinch = (
                math.log(math.sinh(eps) / eps)
                if (eps < 20.0)
                else (eps - math.log(2.0 * eps))
            )
            return frac, logsinch

        def x_from_eps(eps: float) -> float:
            """Evaluate external field parameter `x` from local effective field `eps`."""
            frac, _ = calc_functions(eps)
            return eps * (1.0 - alpha * frac)

        def eps_from_x(x: float) -> float:
            """Invert `x_from_eps` using analytic bounds `[x, x + alpha + 1]`."""
            return float(
                optimize.brentq(
                    lambda eps: x_from_eps(eps) - x,
                    x,
                    x + alpha + 1.0,
                    xtol=1e-15,
                    rtol=1e-14,
                )
            )

        # Sample F(x)/x^2 across xm = x/(1+x) in [0, 1] including analytic limits:
        n_samples = 513  # x_mapped in [0, 1] at dx = 1/512
        samples = np.empty(n_samples, dtype=np.float64)
        for i in range(n_samples):
            xm = i * self._DX
            if i == 0:
                samples[i] = 0.5 * NT * (1.0 / (3.0 - alpha) + X)
            elif i == n_samples - 1:
                samples[i] = 0.5 * NT * X
            else:
                x = xm / (1.0 - xm)
                eps = eps_from_x(x)
                frac, logsinch = calc_functions(eps)
                energy = NT * (
                    logsinch - 0.5 * alpha * ((eps * frac) ** 2) + 0.5 * X * (x * x)
                )
                samples[i] = energy / (x * x)

        coeff = quintic_spline.get_coeff(
            torch.tensor(samples, dtype=torch.double, device=rc.device)
        )
        self.poly_coeff = quintic_spline.get_poly_coeff(coeff)
        self._kernel = rc.compile(_dielectric_kernel, domain="fluid", reps="high")

    def apply(
        self,
        s: torch.Tensor,
        Dphi: torch.Tensor,
        *,
        need_dphi: bool,
        need_shape: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return `(s * F, A_Dphi, F_shape)` using nonlinear lookup or linear limit."""
        if self.poly_coeff is None:  # exact linear dielectric response limit
            E_sq = Dphi.square().sum(dim=0)
            F = (0.5 * self.chi_bulk) * E_sq
            A_Dphi = (self.chi_bulk * s) * Dphi if need_dphi else None
            return s * F, A_Dphi, (F if need_shape else None)

        return self._kernel(
            s, Dphi, self.poly_coeff, 1.0 / self._DX, self.p_by_T, need_dphi, need_shape
        )


class _ScreeningLookup:
    """Hard-sphere-packing modified Poisson-Boltzmann ionic screening evaluator."""

    _DX: float = 1.0 / 512.0  #: Uniform spacing in 1 + V_mapped on [0, 2]

    def __init__(
        self,
        *,
        linear: bool,
        T: float,
        kappa_sq: float,
        N_ion: float = 0.0,
        Z_anion: float = -1.0,
        Vhs_plus: float = 0.0,
        Vhs_minus: float = 0.0,
    ) -> None:
        """Tabulate `1 / (1 + F_ion(V)/(N_ion*T))` over `V_mapped in [-1, 1]`."""
        self.linear = bool(linear)
        self.kappa_sq = kappa_sq
        self.q_max_pos = math.inf
        self.q_max_neg = math.inf
        if linear:
            self.poly_coeff = None
            return
        from scipy import optimize

        self.NT = N_ion * T
        self.Z_by_T = Z_anion / T
        # Bulk hard-sphere packing fractions for cation, anion, and total:
        x0_plus = N_ion * Vhs_plus
        x0_minus = N_ion * Vhs_minus
        x0 = x0_plus + x0_minus
        if x0 >= 1.0:
            raise InvalidInputException(
                "Bulk ionic concentration exceeds hard-sphere packing limit."
            )

        def f_HS(x: float) -> tuple[float, float]:
            """Return hard-sphere excess free energy density per `NT` and derivative d/dx."""
            den = 1.0 / (1.0 - x)
            den0 = 1.0 / (1.0 - x0)
            comb = (x - x0) * den * den0
            comb_x = den * den
            prefac = 2.0 / x0
            return prefac * comb * comb, prefac * 2.0 * comb * comb_x

        def root_func(x: float, V: float) -> float:
            """Residual of self-consistent total ion packing fraction `x(V)`."""
            _, f_x = f_HS(x)
            return x - (
                x0_plus * math.exp(-V - f_x * x0_plus)
                + x0_minus * math.exp(V - f_x * x0_minus)
            )

        def x_from_V(V: float) -> float:
            """Solve for local packing fraction `x in (0, 1)` at dimensionless potential `V`."""
            # Expand bracket outward from bulk fraction x0 to avoid exp overflow near x -> 0:
            x_lo = x0
            while root_func(x_lo, V) > 0.0:
                x_lo *= 0.5
            x_hi = x_lo
            while root_func(x_hi, V) < 0.0:
                x_hi = 0.5 * (1.0 + x_hi)
            return float(
                optimize.brentq(
                    root_func, x_lo, x_hi, args=(V,), xtol=1e-15, rtol=1e-14
                )
            )

        # Sample reciprocal screening free energy on mapped domain V_mapped in [-1, 1]:
        n_samples = 1025  # V_mapped in [-1, 1] shifted to [0, 2] at dx = 1/512
        samples = np.empty(n_samples, dtype=np.float64)
        for i in range(n_samples):
            Vm = -1.0 + i * self._DX
            if (i == 0) or (i == n_samples - 1):
                samples[i] = 0.0
            else:
                V = Vm / (1.0 - Vm * Vm)
                x = x_from_V(V)
                f, f_x = f_HS(x)
                energy = (
                    math.exp(V - f_x * x0_minus)
                    + math.exp(-V - f_x * x0_plus)
                    + f_x * x
                    - f
                    - 2.0
                )
                samples[i] = 1.0 / (1.0 + energy)

        coeff = quintic_spline.get_coeff(
            torch.tensor(samples, dtype=torch.double, device=rc.device), odd=True
        )
        self.poly_coeff = quintic_spline.get_poly_coeff(coeff)
        self._kernel = rc.compile(_screening_kernel, domain="fluid", reps="high")

        # Maximum screening charge densities set by packing volumes and spline endpoints:
        abs_Z = abs(Z_anion)
        # Slope dE_inv/dV_mapped at V_mapped = -1 (t=0) and V_mapped = +1 (t=1):
        dE_left = float(self.poly_coeff[0, 1]) / self._DX
        k_deriv = torch.arange(1, 6, dtype=torch.double, device=self.poly_coeff.device)
        dE_right = float((k_deriv * self.poly_coeff[-1, 1:]).sum()) / self._DX
        q_phys_pos = (abs_Z / Vhs_plus) if (Vhs_plus > 0.0) else math.inf
        q_phys_neg = (abs_Z / Vhs_minus) if (Vhs_minus > 0.0) else math.inf
        q_spline_pos = (2.0 * N_ion * abs_Z / dE_left) if (dE_left > 0.0) else math.inf
        q_spline_neg = (
            (-2.0 * N_ion * abs_Z / dE_right) if (dE_right < 0.0) else math.inf
        )
        self.q_max_pos = min(q_phys_pos, q_spline_pos)
        self.q_max_neg = min(q_phys_neg, q_spline_neg)

    def apply(
        self,
        s: torch.Tensor,
        phi: torch.Tensor,
        *,
        need_phi: bool,
        need_shape: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return `(s * F, A_phi, F_shape)` using nonlinear lookup or linear limit."""
        if self.poly_coeff is None:  # exact linear Debye screening limit
            F = (self.kappa_sq / (8.0 * math.pi)) * (phi * phi)
            A_phi = ((self.kappa_sq / (4.0 * math.pi)) * s * phi) if need_phi else None
            return s * F, A_phi, (F if need_shape else None)

        return self._kernel(
            s,
            phi,
            self.poly_coeff,
            1.0 / self._DX,
            self.Z_by_T,
            self.NT,
            need_phi,
            need_shape,
        )


def _init_screening(
    *,
    linear: bool,
    T: float,
    eps_bulk: float,
    ions: list[FluidIon],
) -> tuple[_ScreeningLookup | None, float | None]:
    """Initialize optional ionic screening evaluator and derive Debye length."""
    if not ions:
        return None, None

    kappa_sq = calc_kappa_sq(ions, T)
    if kappa_sq <= 0.0:
        return None, None
    resolved_length = math.sqrt(eps_bulk / kappa_sq)
    if linear:
        return _ScreeningLookup(linear=True, T=T, kappa_sq=kappa_sq), resolved_length

    # Steric modified PB lookup requires a single symmetric Z:Z cation/anion pair:
    cations = [ion for ion in ions if ion.Z > 0.0]
    anions = [ion for ion in ions if ion.Z < 0.0]
    if (len(cations) != 1) or (len(anions) != 1):
        raise InvalidInputException(
            "Nonlinear steric screening requires a single cation and anion pair "
            "(or set `linear_screening=True`)."
        )
    cat, an = cations[0], anions[0]
    if abs(cat.Z + an.Z) > 1e-12:
        raise InvalidInputException(
            f"Nonlinear fluid requires charge-balanced Z:Z ions; got {cat.Z} and {an.Z}."
        )
    Vhs_plus = (4.0 * math.pi / 3.0) * (cat.Rhs**3)
    Vhs_minus = (4.0 * math.pi / 3.0) * (an.Rhs**3)
    lookup = _ScreeningLookup(
        linear=False,
        T=T,
        kappa_sq=kappa_sq,
        N_ion=cat.concentration,
        Z_anion=an.Z,
        Vhs_plus=Vhs_plus,
        Vhs_minus=Vhs_minus,
    )
    return lookup, resolved_length
