from __future__ import annotations
from typing import Protocol

import qimpy
from qimpy import TreeNode, Energy
from qimpy.io import CheckpointPath
from qimpy.grid import Grid, FieldH
from qimpy.grid.coulomb import Coulomb
from . import Linear


class Model(Protocol):
    """Class requirements to use as a fluid model."""

    energy: Energy  #: energy components
    screening_length: float  #: Debye screening length, if any

    def update(self, n_tilde: FieldH, rho_tilde: FieldH, phi_o_offset: float) -> None:
        """Update fluid given electron density `n_tilde` to determine
        cavity and total solute charge density `rho_tilde`.
        Use offset `phi_G0_correction` when calculating solute potential
        to account for the finite ionic width used in `rho_tilde`.
        Update `energy` and accumulate gradients to `n_tilde.grad`
        and `rho_tilde.grad` if corresponding requires_grad is set."""
        ...


class Fluid(TreeNode):
    """Select between possible fluid models."""

    model: Model
    enabled: bool  #: whether the fluid model is currently enabled

    def __init__(
        self,
        *,
        grid: Grid,
        coulomb: Coulomb,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        solvent: str = "",
        linear: dict | Linear | None = None,
    ) -> None:
        """Specify one of the supported fluid models.
        Defaults to the Null model (no solvation) if none specified.

        Parameters
        ----------
        solvent
            :yaml:`Name of solvent to load default model parameters.`
        linear
            :yaml:`Linear-response solvation model.`
        """
        super().__init__()
        ChildOptions = TreeNode.ChildOptions
        self.add_child_one_of(
            "model",
            checkpoint_in,
            ChildOptions("null", Null, None),
            ChildOptions(
                "linear", Linear, linear, grid=grid, coulomb=coulomb, solvent=solvent
            ),
            have_default=True,
        )
        self.enabled = not isinstance(self.model, Null)


class Null(TreeNode):
    """No solvation model."""

    def __init__(self, *, checkpoint_in=None):
        super().__init__()

    def calculate(self, n_tilde: FieldH, rho_tilde: FieldH) -> float:
        return 0.0


class FluidTerm:
    """DensityTerm adapter coupling `Fluid` solvation to electron density."""

    need_sigma: bool = False
    need_lap: bool = False
    need_tau: bool = False
    fluid: Fluid

    def __init__(self, fluid: Fluid) -> None:
        self.fluid = fluid

    @property
    def need_n(self) -> bool:
        return self.fluid.enabled

    def _evaluate(
        self,
        system: qimpy.dft.System,
        fields: qimpy.dft.electrons.DensityFields,
        *,
        requires_grad: bool,
    ) -> FieldH:
        assert fields.n is not None
        rho_tilde = fields.n_tilde[0] + system.ions.rho_tilde  # total solute charge
        rho_tilde.requires_grad_(requires_grad, clear=True)
        self.fluid.model.update(fields.n, rho_tilde, system.ions.phi_o_offset)
        return rho_tilde

    def update(
        self,
        system: qimpy.dft.System,
        fields: qimpy.dft.electrons.DensityFields,
        *,
        requires_grad: bool,
    ) -> None:
        if not self.fluid.enabled:
            return
        rho_tilde = self._evaluate(system, fields, requires_grad=requires_grad)
        system.energy["Afluid"] = self.fluid.model.energy.total
        if requires_grad:
            fields.n_tilde.grad[0] += rho_tilde.grad

    def accumulate_geometry_grad(
        self,
        system: qimpy.dft.System,
        fields: qimpy.dft.electrons.DensityFields,
    ) -> None:
        if not self.fluid.enabled:
            return
        ions = system.ions
        if not (ions.rho_tilde.requires_grad or ions.n_core_tilde.requires_grad):
            return
        rho_tilde = self._evaluate(system, fields, requires_grad=True)
        if ions.rho_tilde.requires_grad:
            ions.rho_tilde.grad += rho_tilde.grad
