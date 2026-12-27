from __future__ import annotations
from collections.abc import Mapping
from typing import Any, Protocol

import qimpy
from qimpy import TreeNode, Energy
from qimpy.io import CheckpointPath
from qimpy.grid import Embedder, Grid, FieldH, FieldR
from qimpy.grid.coulomb import Coulomb
from ._linear import Linear
from ._nonlinear import Nonlinear
from ._solvent_properties import DEFAULT_TEMPERATURE


class Model(Protocol):
    """Class requirements to use as a fluid model."""

    grid: Grid
    energy: Energy  #: energy components
    screening_length: float | None  #: Debye screening length, if any

    def set_grid(self, grid: Grid) -> None:
        """Configure grid-dependent allocations and preconditioners for `grid`."""
        ...

    def update(
        self,
        n: FieldR,
        rho_tilde: FieldH,
        phi_o_offset: float,
        ions: qimpy.dft.ions.Ions | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        """Update fluid given real-space electron density `n` to determine
        cavity and total solute charge density `rho_tilde`.
        Use offset `phi_o_offset` when calculating solute potential
        to account for the finite ionic width used in `rho_tilde`.
        Update `energy` and accumulate gradients to `n.grad`,
        `rho_tilde.grad`, and `ions.positions.grad` if requested."""
        ...


class Fluid(TreeNode):
    """Select between possible fluid models."""

    model: Model
    enabled: bool  #: whether the fluid model is currently enabled
    grid: Grid  #: Solute grid on which electron density and solute charge live
    coulomb: Coulomb  #: Associated Coulomb interaction object
    embedder: Embedder | None  #: Optional embedding helper to larger fluid cell

    def __init__(
        self,
        *,
        grid: Grid,
        coulomb: Coulomb,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        solvent: str = "",
        T: float = DEFAULT_TEMPERATURE,
        ions: Mapping[str, Any] | None = None,
        linear: dict | Linear | None = None,
        nonlinear: dict | Nonlinear | None = None,
    ) -> None:
        """Specify one of the supported fluid models.
        Defaults to the Null model (no solvation) if none specified.

        Parameters
        ----------
        solvent
            :yaml:`Name of solvent to load default model parameters.`
        T
            :yaml:`Fluid temperature (in Hartree, e.g. 298 K).`
        ions
            :yaml:`Bulk electrolyte ion concentrations and optional overrides by ion name.`
        linear
            :yaml:`Linear-response solvation model.`
        nonlinear
            :yaml:`Nonlinear Poisson-Boltzmann / steric solvation model.`
        """
        super().__init__()
        self.grid = grid
        self.coulomb = coulomb
        self.embedder = None

        def _model_kwargs(child: Any) -> dict[str, Any]:
            kwargs: dict[str, Any] = dict(grid=grid, coulomb=coulomb, solvent=solvent)
            if not (isinstance(child, dict) and ("T" in child)):
                kwargs["T"] = T
            if not (isinstance(child, dict) and ("ions" in child)):
                kwargs["ions"] = ions
            return kwargs

        ChildOptions = TreeNode.ChildOptions
        self.add_child_one_of(
            "model",
            checkpoint_in,
            ChildOptions("null", Null, None, grid=grid),
            ChildOptions("linear", Linear, linear, **_model_kwargs(linear)),
            ChildOptions("nonlinear", Nonlinear, nonlinear, **_model_kwargs(nonlinear)),
            have_default=True,
        )
        self.enabled = not isinstance(self.model, Null)
        if hasattr(coulomb, "kernel"):
            if self.enabled and (not all(grid.lattice.periodic)):
                coulomb.initialize_kernels(fluid_mode=True)
            self.initialize_grid()

    def initialize_grid(self) -> None:
        """Bind fluid model to embedded grid once `Coulomb` kernels are ready."""
        if not self.enabled:
            return
        self.embedder = self.coulomb.embedder if self.coulomb.fluid_mode else None
        grid_fluid = self.grid if (self.embedder is None) else self.embedder.grid_large
        if grid_fluid is not self.model.grid:
            self.model.set_grid(grid_fluid)

    def update(
        self,
        n: FieldR,
        rho_tilde: FieldH,
        phi_o_offset: float,
        ions: qimpy.dft.ions.Ions | None = None,
    ) -> None:
        """Evaluate fluid model on `n` and `rho_tilde`, embedding if configured."""
        if self.embedder is None:
            self.model.update(n, rho_tilde, phi_o_offset, ions=ions, embedder=None)
            return

        # Expand input fields to larger grid:
        n_large = self.embedder.expand(n[:1])  # only expand total density
        rho_tilde_large = ~self.embedder.expand(~rho_tilde)
        if n.requires_grad:
            n_large.requires_grad_(True, clear=True)
        if rho_tilde.requires_grad:
            rho_tilde_large.requires_grad_(True, clear=True)

        # Update model on larger grid:
        self.model.update(
            n_large, rho_tilde_large, phi_o_offset, ions=ions, embedder=self.embedder
        )

        # Shrink gradients back to original grid:
        if n.requires_grad:
            assert (n.grad is not None) and (n_large.grad is not None)
            n.grad.data[:1] += self.embedder.shrink(n_large.grad).data
        if rho_tilde.requires_grad:
            assert (rho_tilde.grad is not None) and (rho_tilde_large.grad is not None)
            rho_tilde.grad += ~self.embedder.shrink(~rho_tilde_large.grad)


class Null(TreeNode):
    """No solvation model."""

    grid: Grid
    energy: Energy
    screening_length: float | None = None

    def __init__(self, *, checkpoint_in=None, grid: Grid):
        super().__init__()
        self.grid = grid
        self.energy = Energy()

    def update(
        self,
        n: FieldR,
        rho_tilde: FieldH,
        phi_o_offset: float,
        ions: qimpy.dft.ions.Ions | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        pass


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
        self.fluid.update(
            fields.n, rho_tilde, system.ions.phi_o_offset, ions=system.ions
        )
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
