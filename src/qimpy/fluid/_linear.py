from __future__ import annotations
from collections.abc import Mapping
import math
from typing import Any, Protocol

import numpy as np
import torch

import qimpy
from qimpy import log, Energy, TreeNode
from qimpy.io import CheckpointPath
from qimpy.algorithms import LinearSolve
from qimpy.grid import Embedder, Grid, FieldH, FieldR
from qimpy.grid.coulomb import Coulomb
from qimpy.profiler import stopwatch
from ._solvent_properties import (
    DEFAULT_TEMPERATURE,
    DIELECTRIC_PROPERTIES,
    FluidIon,
    calc_kappa_sq,
    resolve_ions,
    set_component_properties,
)
from . import variants


class Variant(Protocol):
    """Class requirements to use as a variant for Linear / Nonlinear fluid models."""

    shape: FieldR  #: cavity shape function

    def update_shape(self, n: FieldR, **kwargs: Any) -> None:
        """Update `shape` from real-space electron density `n`."""
        ...

    def propagate_shape_grad(self, n: FieldR, **kwargs: Any) -> None:
        """Propagate gradient from `shape.grad` to `n.grad` (accumulate)."""
        ...

    def update_energy(self, energy: Energy, **kwargs: Any) -> None:
        """Update shape-dependent energy terms, e.g., cavitation and dispersion.
        If `shape.requires_grad`, accumulate corresponding gradient to `shape.grad`."""
        ...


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
        ions: Mapping[str, Any] | None = None,
        solvent: str = "",
        GLSSA13: dict | variants.GLSSA13 | None = None,
        SS17: dict | variants.SS17 | None = None,
        LA12: dict | variants.LA12 | None = None,
        SCCS: dict | variants.SCCS | None = None,
        CANDLE: dict | variants.CANDLE | None = None,
        SoftSphere: dict | variants.SoftSphere | None = None,
        zero_nyquist: bool = True,
        verbose: bool = False,
    ):
        super().__init__(
            checkpoint_in=checkpoint_in,
            group=grid.group,
            n_iterations=n_iterations,
            threshold=threshold,
            name=("  Fluid" if verbose else ""),
        )
        self.grid = grid
        self.coulomb = coulomb
        self.T = float(T)
        set_component_properties(
            solvent, DIELECTRIC_PROPERTIES, dict(epsilon_0=epsilon_0), self
        )
        self.ions = resolve_ions(ions)
        self.kappa_sq = calc_kappa_sq(self.ions, self.T)
        self.screening_length = (
            math.sqrt(self.epsilon_0 / self.kappa_sq) if self.kappa_sq else None
        )
        self.add_child_one_of(
            "variant",
            checkpoint_in,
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
            have_default=True,
        )
        self.zero_nyquist = zero_nyquist
        self.energy = Energy(name="Afluid")
        self.set_grid(grid)

    def set_grid(self, grid: Grid) -> None:
        """Set solver grid and initialize potential field and preconditioner grid data."""
        self.grid = grid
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

    def _update_preconditioner(self) -> None:
        """Update spatial inverse dielectric and effective G-space kernel."""
        self.eps_inv = FieldR(self.grid, data=self.epsilon.data.reciprocal())
        if self.kappa_sq:
            shape_mean = (
                self.variant.shape.integral() / self.grid.lattice.volume
            ).item()
            eps_mean = 1.0 + (self.epsilon_0 - 1.0) * shape_mean
            self._set_kernel((self.kappa_sq * shape_mean) / eps_mean)

    def hessian(self, phi_tilde: FieldH) -> FieldH:
        result = (
            ~(~phi_tilde.gradient(zero_nyquist=self.zero_nyquist) * self.epsilon[None])
        ).divergence(zero_nyquist=self.zero_nyquist)
        if self.kappa_sq:
            # Screening (ionic) term, per fluid screening length:
            shape_ion = getattr(self.variant, "shape_ion", self.variant.shape)
            kappa_sq_r = self.kappa_sq * shape_ion  # fieldR
            result -= ~(kappa_sq_r * (~phi_tilde))
        return (-1 / (4 * np.pi)) * result

    def precondition(self, r_tilde: FieldH) -> FieldH:
        r_bar = ~r_tilde.convolve(self.Kkernel)
        return (~(self.eps_inv * r_bar)).convolve(self.Kkernel)

    @stopwatch
    def update(
        self,
        n: FieldR,
        rho_tilde: FieldH,
        phi_o_offset: float,
        ions: qimpy.dft.ions.Ions | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        if self.zero_nyquist:
            rho_tilde.zero_nyquist()
        phi_ext_tilde = self.coulomb.kernel_fluid(rho_tilde)
        self.variant.update_shape(
            n, phi_ext_tilde=phi_ext_tilde, ions=ions, embedder=embedder
        )
        shape = self.variant.shape
        self.epsilon = 1.0 + (self.epsilon_0 - 1.0) * shape
        self._update_preconditioner()

        n_iter = self.solve(rho_tilde, self.phi_tilde)
        log.info(f"  Fluid: solve completed in {n_iter} iterations")

        # Electrostatic contributions:
        self.energy["Acoulomb"] = -0.5 * (
            self.phi_tilde ^ self.hessian(self.phi_tilde)
        ) + ((self.phi_tilde - 0.5 * phi_ext_tilde) ^ rho_tilde)
        need_forces = (ions is not None) and ions.positions.requires_grad
        if n.requires_grad or need_forces:
            grad_phi_sq = (
                (~self.phi_tilde.gradient(zero_nyquist=self.zero_nyquist))
                .data.square()
                .sum(dim=0)
            )
            shape.requires_grad_(True)
            shape.grad = FieldR(
                self.grid, data=(-(self.epsilon_0 - 1) / (8 * np.pi)) * grad_phi_sq
            )
            if self.kappa_sq:
                # Ionic contribution to the shape gradient (backprop):
                shape_ion = getattr(self.variant, "shape_ion", shape)
                phi_sq = (~self.phi_tilde).data.square()
                ion_grad = (-(self.kappa_sq / (8 * np.pi))) * phi_sq
                if shape_ion is shape:
                    shape.grad.data += ion_grad
                else:
                    shape_ion.requires_grad_(True)
                    shape_ion.grad = FieldR(self.grid, data=ion_grad)

        # Cavitation / dispersion terms:
        self.variant.update_energy(self.energy, ions=ions, embedder=embedder)

        # Corrections due to ion width:
        phi_ext_tilde.o += phi_o_offset
        self.energy["muShift"] = -phi_o_offset * rho_tilde.integral()

        # Propagate gradients as needed:
        if n.requires_grad or need_forces or rho_tilde.requires_grad:
            self.variant.propagate_shape_grad(
                n,
                rho_tilde_grad=(rho_tilde.grad if rho_tilde.requires_grad else None),
                coulomb=self.coulomb,
                ions=ions,
            )
        if rho_tilde.requires_grad:
            grad_rho = self.phi_tilde - phi_ext_tilde
            if self.zero_nyquist:
                grad_rho.zero_nyquist()
            rho_tilde.grad += grad_rho
