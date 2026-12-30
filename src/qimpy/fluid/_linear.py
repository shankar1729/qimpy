from __future__ import annotations
from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
import torch

from qimpy import log, Energy, TreeNode, rc
from qimpy.io import CheckpointPath
from qimpy.algorithms import LinearSolve
from qimpy.grid import Grid, FieldH, FieldR
from qimpy.grid.coulomb import Coulomb
from qimpy.profiler import stopwatch
from ._cavity import (
    CavityFields,
    Variant,
    init_variant,
    load_fluid_state,
    update_variant_energy,
)
from ._mask import apply_cavity_mask
from ._nonlocal import vector_field_stress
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


class Linear(LinearSolve[FieldH]):
    grid: Grid
    coulomb: Coulomb
    epsilon_0: float  #: bulk static dielectric constant
    T: float  #: fluid temperature [Eh]
    ions: list[FluidIon]  #: resolved electrolyte ion species
    screening_length: (
        float | None
    )  #: derived Debye screening length; None => no screening
    variant: Variant  #: variant of cavity shape and cavitation model
    zero_nyquist: bool  #: whether to zero Nyquist frequencies in Poisson equation

    energy: Energy  #: energy components
    phi_tilde: FieldH  #: net electrostatic potential
    epsilon: FieldR  #: spatially varying dielectric constant
    eps_inv: FieldR  #: spatially varying inverse dielectric constant
    _shape: FieldR | None  #: active (possibly masked) dielectric cavity shape
    _shape_ion: FieldR | None  #: active (possibly masked) ionic cavity shape
    kappa_sq: float  #: screening strength (0 => disabled)
    Gsq: torch.Tensor  #: squared G-vector magnitudes on grid
    Kkernel: torch.Tensor  #: square-root preconditioner kernel

    def __init__(
        self,
        *,
        grid: Grid,
        coulomb: Coulomb,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        n_iterations: int = 100,
        threshold: float = 1e-10,
        epsilon_0: float | None = None,
        T: float = DEFAULT_TEMPERATURE,
        ions: Mapping[str, Any] | str | None = None,
        solvent: str = "",
        GLSSA13: dict | variants.GLSSA13 | None = None,
        SS17: dict | variants.SS17 | None = None,
        LA12: dict | variants.LA12 | None = None,
        SCCS: dict | variants.SCCS | None = None,
        CANDLE: dict | variants.CANDLE | None = None,
        SoftSphere: dict | variants.SoftSphere | None = None,
        SGA13: dict | variants.SGA13 | None = None,
        custom: Variant | None = None,
        zero_nyquist: bool = True,
        verbose: bool = False,
    ):
        """Initialize linear Poisson-Boltzmann solvation solver.

        Parameters
        ----------
        n_iterations
            :yaml:`Maximum number of linear-solve iterations.`
        threshold
            :yaml:`Convergence threshold on residual norm.`
        epsilon_0
            :yaml:`Bulk static dielectric constant (overrides solvent default).`
        T
            :yaml:`Fluid temperature (in Hartree, overrides parent Fluid value).`
        ions
            :yaml:`Bulk electrolyte ion concentrations/overrides (overrides parent Fluid).`
        GLSSA13
            :yaml:`GLSSA13 isodensity cavity variant (default).`
        SS17
            :yaml:`SS17 refit isodensity cavity variant.`
        LA12
            :yaml:`LA12 purely electrostatic isodensity cavity variant.`
        SCCS
            :yaml:`SCCS electron-density switching cavity variant.`
        CANDLE
            :yaml:`CANDLE nonlocal charge-asymmetric cavity variant.`
        SoftSphere
            :yaml:`Soft-sphere atomic-radii cavity variant.`
        SGA13
            :yaml:`SGA13 nonlocal WDA cavitation and dispersion cavity variant.`
        custom
            Optional custom cavity instance implementing :class:`qimpy.fluid.Variant`.
        zero_nyquist
            :yaml:`Whether to zero Nyquist frequencies in Poisson operator.`
        verbose
            :yaml:`Whether to log linear-solver iteration progress.`
        """
        super().__init__(
            checkpoint_in=checkpoint_in,
            group=grid.group,
            n_iterations=int(n_iterations),
            threshold=float(threshold),
            name=("  Fluid" if verbose else ""),
        )
        self.grid = grid
        self.coulomb = coulomb
        self.T = float(T)
        set_component_properties(
            solvent, get_dielectric_properties(), dict(epsilon_0=epsilon_0), self
        )
        self.epsilon_0 = float(self.epsilon_0)
        self.ions = resolve_ions(ions)
        self.kappa_sq = calc_kappa_sq(self.ions, self.T)
        self.screening_length = (
            math.sqrt(self.epsilon_0 / self.kappa_sq) if self.kappa_sq else None
        )
        log.info(
            f"Model: Linear  solvent: {solvent!r}  T: {format_T(self.T)}"
            f"  epsilon_0: {self.epsilon_0:g}"
        )
        log_electrolyte(self.ions, self.screening_length, mode="linear Debye")
        log.info(
            f"  Solver: linear  threshold: {self.threshold:g}"
            f"  n_iterations: {self.n_iterations}  zero_nyquist: {zero_nyquist}"
        )
        init_variant(
            self,
            checkpoint_in,
            custom,
            TreeNode.ChildOptions(
                "GLSSA13", variants.GLSSA13, GLSSA13, solvent=solvent
            ),
            TreeNode.ChildOptions("SS17", variants.SS17, SS17, solvent=solvent),
            TreeNode.ChildOptions("LA12", variants.LA12, LA12, solvent=solvent),
            TreeNode.ChildOptions(
                "SCCS", variants.SCCS, SCCS, solvent=solvent, epsilon_0=self.epsilon_0
            ),
            TreeNode.ChildOptions(
                "CANDLE",
                variants.CANDLE,
                CANDLE,
                solvent=solvent,
                T=self.T,
                zero_nyquist=zero_nyquist,
            ),
            TreeNode.ChildOptions(
                "SoftSphere", variants.SoftSphere, SoftSphere, solvent=solvent
            ),
            TreeNode.ChildOptions(
                "SGA13", variants.SGA13, SGA13, solvent=solvent, T=self.T
            ),
        )
        self.zero_nyquist = bool(zero_nyquist)
        self.verbose = bool(verbose)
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
        variables: dict[str, str | None] = {
            "phi": "state",
            "shape": None,
            "shape_ion": None,
            "eps": None,
            "rho_bound": None,
            "rho": None,
        }
        if self.kappa_sq:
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
        if "eps" in variables:
            fields["eps"] = self.epsilon
        need_bound = ("rho_bound" in variables) or ("rho" in variables)
        need_ion = self.kappa_sq and (("rho_ion" in variables) or ("rho" in variables))
        rho_bound: FieldR | None = None
        rho_ion: FieldR | None = None
        if need_bound:
            chi = (self.epsilon - 1.0) * (1.0 / (4.0 * math.pi))
            Dphi = ~self.phi_tilde.gradient(zero_nyquist=self.zero_nyquist)
            rho_bound = ~(
                (~(Dphi * chi[None])).divergence(zero_nyquist=self.zero_nyquist)
            )
            if "rho_bound" in variables:
                fields["rho_bound"] = rho_bound
        if need_ion and (self._shape_ion is not None):
            rho_ion = FieldR(
                self.grid,
                data=(-self.kappa_sq / (4.0 * math.pi))
                * self._shape_ion.data
                * (~self.phi_tilde).data,
            )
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
        attrs["threshold"] = self.threshold
        attrs["epsilon_0"] = self.epsilon_0
        attrs["zero_nyquist"] = self.zero_nyquist
        attrs["verbose"] = self.verbose

    @property
    def need_sigma(self) -> bool:
        """Whether active cavity variant uses `sigma = |grad n|^2` from DFT."""
        return bool(getattr(self.variant, "need_sigma", False))

    def set_grid(self, grid: Grid) -> None:
        """Set solver grid and initialize potential field and preconditioner grid data."""
        self.grid = grid
        self._cached_Gbasis = grid.lattice.Gbasis
        self._shape = None
        self._shape_ion = None
        if not hasattr(self, "phi_tilde") or (self.phi_tilde.grid is not grid):
            self.phi_tilde = FieldH(grid)
        self.Gsq = (
            grid.get_gradient_operator("H", self.zero_nyquist).imag.square().sum(dim=0)
        )
        if not self.kappa_sq:
            self._set_kernel(0.0)

    def _set_kernel(self, k_eff_sq: float) -> None:
        """Compute square-root G-space preconditioner kernel for `k_eff_sq`."""
        Kinv = (self.Gsq + k_eff_sq) / (4 * np.pi)
        KINV_CUT = 1e-12  # regularization
        self.Kkernel = torch.clamp(Kinv, min=KINV_CUT).rsqrt()
        self.Kkernel[Kinv < KINV_CUT] = 0.0  # project out null-space
        if self.zero_nyquist:
            self.grid.zero_nyquist(self.Kkernel, "H")

    def _update_preconditioner(self) -> None:
        """Update spatial inverse dielectric and effective G-space kernel."""
        self.eps_inv = FieldR(self.grid, data=self.epsilon.data.reciprocal())
        if self.kappa_sq:
            shape = self.variant.shape if (self._shape is None) else self._shape
            shape_ion = (
                self.variant.shape_ion if (self._shape_ion is None) else self._shape_ion
            )
            volume = self.grid.lattice.volume
            shape_mean = (shape.integral() / volume).item()
            shape_ion_mean = (shape_ion.integral() / volume).item()
            eps_mean = 1.0 + (self.epsilon_0 - 1.0) * shape_mean
            self._set_kernel((self.kappa_sq * shape_ion_mean) / eps_mean)

    def hessian(self, phi_tilde: FieldH) -> FieldH:
        result = (
            ~(~phi_tilde.gradient(zero_nyquist=self.zero_nyquist) * self.epsilon[None])
        ).divergence(zero_nyquist=self.zero_nyquist)
        if self.kappa_sq:
            # Screening (ionic) term, per fluid screening length:
            shape_ion = (
                self.variant.shape_ion if (self._shape_ion is None) else self._shape_ion
            )
            kappa_sq_r = self.kappa_sq * shape_ion  # fieldR
            result -= ~(kappa_sq_r * (~phi_tilde))
            if self.zero_nyquist:
                result.zero_nyquist()
        return (-1 / (4 * np.pi)) * result

    def precondition(self, r_tilde: FieldH) -> FieldH:
        r_bar = ~r_tilde.convolve(self.Kkernel)
        return (~(self.eps_inv * r_bar)).convolve(self.Kkernel)

    @stopwatch
    def update(self, fields: CavityFields) -> None:
        """Solve linear Poisson-Boltzmann equation and update energy and gradients."""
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
        self.epsilon = 1.0 + (self.epsilon_0 - 1.0) * shape
        self._update_preconditioner()

        if self.zero_nyquist:
            self.phi_tilde.zero_nyquist()
        n_iter = self.solve(rho_tilde, self.phi_tilde)
        log.info(f"  Fluid: solve completed in {n_iter} iterations")

        # Electrostatic contributions:
        self.energy["Acoulomb"] = -0.5 * (
            self.phi_tilde ^ self.hessian(self.phi_tilde)
        ) + ((self.phi_tilde - 0.5 * phi_ext_tilde) ^ rho_tilde)
        need_forces = (ions is not None) and ions.positions.requires_grad
        need_n_grad = n.requires_grad or (
            (fields.sigma is not None) and fields.sigma.requires_grad
        )
        need_stress = fields.lattice_grad is not None
        need_shape_grad = need_n_grad or need_forces or need_stress
        if need_shape_grad:
            grad_phi = ~self.phi_tilde.gradient(zero_nyquist=self.zero_nyquist)
            grad_phi_sq = grad_phi.data.square().sum(dim=0)
            shape.requires_grad_(True)
            shape.grad = FieldR(
                self.grid, data=(-(self.epsilon_0 - 1) / (8 * np.pi)) * grad_phi_sq
            )
            if self.kappa_sq:
                # Ionic contribution to the shape gradient (backprop):
                phi_sq = (~self.phi_tilde).data.square()
                ion_grad = (-(self.kappa_sq / (8 * np.pi))) * phi_sq
                if shape_ion is shape:
                    shape.grad.data += ion_grad
                else:
                    shape_ion.requires_grad_(True)
                    shape_ion.grad = FieldR(self.grid, data=ion_grad)

        # Cavitation / dispersion terms:
        update_variant_energy(self.variant, self.energy, fields, masked)

        # Corrections due to ion width:
        phi_ext_tilde.o += fields.phi_o_offset
        self.energy["muShift"] = -fields.phi_o_offset * rho_tilde.integral()

        # Stress from electrostatics and volume terms:
        if need_stress:
            assert fields.lattice_grad is not None
            fields.lattice_grad += (
                (self.energy["Acoulomb"] + self.energy["muShift"])
                * torch.eye(3, dtype=torch.double, device=rc.device)
                - 0.5 * self.coulomb.kernel_fluid.stress(rho_tilde, rho_tilde)
                + vector_field_stress(
                    grad_phi * ((-1.0 / (4.0 * np.pi)) * self.epsilon[None]), grad_phi
                )
            )

        # Propagate gradients as needed:
        if need_shape_grad or rho_tilde.requires_grad:
            masked.propagate_grad()
            self.variant.propagate_shape_grad(fields)
        if rho_tilde.requires_grad:
            grad_rho = self.phi_tilde - phi_ext_tilde
            if self.zero_nyquist:
                grad_rho.zero_nyquist()
            rho_tilde.grad += grad_rho
