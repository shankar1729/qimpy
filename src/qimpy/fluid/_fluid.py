from __future__ import annotations
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import torch

import qimpy
from qimpy import TreeNode, Energy, log, rc
from qimpy.io import CheckpointPath
from qimpy.grid import Embedder, Grid, FieldH, FieldR
from qimpy.grid.coulomb import Coulomb
from ._cavity import CavityFields
from ._mask import CavityMask
from ._linear import Linear
from ._nonlinear import Nonlinear
from ._salsa import SaLSA
from ._solvent_properties import DEFAULT_TEMPERATURE, resolve_ions, serialize_ions


class Model(Protocol):
    """Class requirements to use as a fluid model."""

    grid: Grid
    energy: Energy  #: energy components
    screening_length: float | None  #: Debye screening length, if any
    need_sigma: bool  #: whether cavity variant uses |grad n|^2 from DFT

    def set_grid(self, grid: Grid) -> None:
        """Configure grid-dependent allocations and preconditioners for `grid`."""
        ...

    def update(self, fields: CavityFields) -> None:
        """Update fluid from `fields`, updating `energy` and accumulating requested
        gradients into `fields.n.grad`, `fields.sigma.grad`,
        `fields.rho_tilde.grad`, and `fields.ions.positions.grad`."""
        ...

    def save_variable_groups(self) -> dict[str, str | None]:
        """Return mapping of saveable variable names to default group names."""
        ...

    def get_save_fields(self, variables: Sequence[str]) -> dict[str, FieldR]:
        """Return requested real-space fluid fields on `self.grid`."""
        ...


class Fluid(TreeNode):
    """Select between possible fluid models."""

    model: Model
    enabled: bool  #: whether the fluid model is currently enabled
    grid: Grid  #: Solute grid on which electron density and solute charge live
    coulomb: Coulomb  #: Associated Coulomb interaction object
    cavity_mask: CavityMask  #: Optional spatial mask for fluid cavity shapes
    embedder: Embedder | None  #: Optional embedding helper to larger fluid cell

    def __init__(
        self,
        *,
        grid: Grid,
        coulomb: Coulomb,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        solvent: str = "",
        T: float = DEFAULT_TEMPERATURE,
        ions: Mapping[str, Any] | str | None = None,
        cavity_mask: dict | CavityMask | None = None,
        linear: dict | Linear | None = None,
        nonlinear: dict | Nonlinear | None = None,
        salsa: dict | SaLSA | None = None,
        save: Mapping[str, str | Sequence[str]] | str | None = None,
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
        cavity_mask
            :yaml:`Spatial mask applied to fluid cavity shape functions.`
        linear
            :yaml:`Linear-response solvation model.`
        nonlinear
            :yaml:`Nonlinear Poisson-Boltzmann / steric solvation model.`
        salsa
            :yaml:`Spherically-averaged liquid susceptibility ansatz (SaLSA) model.`
        save
            :yaml:`Variables to save in checkpoints for each stage.`
            Supported variables: ``phi`` (in group ``state``), plus opt-in real-space
            fields ``shape``, ``shape_ion``, ``eps``, ``rho_bound``, ``rho_ion``, and
            ``rho`` (written on the fluid grid).
        """
        super().__init__(save=save)
        self.grid = grid
        self.coulomb = coulomb
        self.solvent = str(solvent)
        self.T = float(T)
        self._ions_input = ions
        self.embedder = None

        def _model_kwargs(child: Any) -> dict[str, Any]:
            kwargs: dict[str, Any] = dict(grid=grid, coulomb=coulomb, solvent=solvent)
            if not (isinstance(child, dict) and ("T" in child)):
                kwargs["T"] = T
            if not (isinstance(child, dict) and ("ions" in child)):
                kwargs["ions"] = ions
            return kwargs

        cp_model = checkpoint_in.member("model")
        if (
            (linear is not None)
            or (nonlinear is not None)
            or (salsa is not None)
            or (
                cp_model
                and cp_model.attrs.get("variant_name") not in (None, "", "null")
            )
        ):
            log.info("\n--- Initializing Fluid ---")

        ChildOptions = TreeNode.ChildOptions
        self.add_child_one_of(
            "model",
            checkpoint_in,
            ChildOptions("null", Null, None, grid=grid),
            ChildOptions("linear", Linear, linear, **_model_kwargs(linear)),
            ChildOptions("nonlinear", Nonlinear, nonlinear, **_model_kwargs(nonlinear)),
            ChildOptions("salsa", SaLSA, salsa, **_model_kwargs(salsa)),
            have_default=True,
        )
        self.enabled = not isinstance(self.model, Null)
        self._cp_phi = (
            checkpoint_in
            if (
                checkpoint_in
                and cp_model
                and (cp_model.attrs.get("variant_name") == self.model.variant_name)
            )
            else CheckpointPath()
        )
        self.add_child("cavity_mask", CavityMask, cavity_mask, checkpoint_in)
        if hasattr(coulomb, "kernel"):
            if self.enabled and (not all(grid.lattice.periodic)):
                coulomb.initialize_kernels(fluid_mode=True)
            self.initialize_grid()

    def save_variable_groups(self) -> dict[str, str | None]:
        if not self.enabled:
            return {}
        return self.model.save_variable_groups()

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["solvent"] = self.solvent
        if self.enabled:
            attrs["T"] = getattr(self.model, "T", self.T)
            if ions := getattr(self.model, "ions", ()):
                attrs["ions"] = serialize_ions(ions)
            if variables:
                for name, field in self.model.get_save_fields(variables).items():
                    field.write(cp_path.relative(name))
        else:
            attrs["T"] = self.T
            if self._ions_input:
                attrs["ions"] = serialize_ions(resolve_ions(self._ions_input))

    def initialize_grid(self) -> None:
        """Bind fluid model to embedded grid once `Coulomb` kernels are ready."""
        if not self.enabled:
            return
        new_embedder = self.coulomb.embedder if self.coulomb.fluid_mode else None
        grid_fluid = self.grid if (new_embedder is None) else new_embedder.grid_large
        if (new_embedder is not self.embedder) and (new_embedder is not None):
            shape_str = tuple(int(s) for s in grid_fluid.shape)
            log.info(f"  Embedded fluid grid shape: {shape_str}")
        self.embedder = new_embedder
        if grid_fluid is not self.model.grid:
            self.model.set_grid(grid_fluid)
        if self._cp_phi:
            if not getattr(self.model, "_phi_loaded", False):
                load_state = getattr(self.model, "load_state", None)
                if callable(load_state):
                    load_state(self._cp_phi)
            self._cp_phi = CheckpointPath()

    def update(
        self,
        n: FieldR,
        rho_tilde: FieldH,
        phi_o_offset: float,
        ions: qimpy.dft.ions.Ions | None = None,
        *,
        sigma: FieldR | None = None,
        lattice_grad: torch.Tensor | None = None,
    ) -> None:
        """Evaluate fluid model on `n` and `rho_tilde`, embedding if configured."""
        if (
            self.coulomb.embedder if self.coulomb.fluid_mode else None
        ) is not self.embedder:
            self.initialize_grid()
        mask = self.cavity_mask if self.cavity_mask.enabled else None
        if self.embedder is None:
            self.model.update(
                CavityFields(
                    n=n,
                    sigma=sigma,
                    rho_tilde=rho_tilde,
                    phi_o_offset=phi_o_offset,
                    ions=ions,
                    mask=mask,
                    lattice_grad=lattice_grad,
                )
            )
            return

        # Expand input fields to larger grid:
        n_large = self.embedder.expand(n[:1])  # only expand total density
        rho_tilde_large = ~self.embedder.expand(~rho_tilde)
        if n.requires_grad:
            n_large.requires_grad_(True, clear=True)
        if rho_tilde.requires_grad:
            rho_tilde_large.requires_grad_(True, clear=True)
        sigma_large: FieldR | None = None
        if sigma is not None:
            sigma_large = self.embedder.expand(sigma)
            if sigma.requires_grad:
                sigma_large.requires_grad_(True, clear=True)

        # Update model on larger grid:
        self.model.update(
            CavityFields(
                n=n_large,
                sigma=sigma_large,
                rho_tilde=rho_tilde_large,
                phi_o_offset=phi_o_offset,
                ions=ions,
                embedder=self.embedder,
                mask=mask,
                lattice_grad=lattice_grad,
            )
        )

        # Shrink gradients back to original grid:
        if n.requires_grad:
            assert (n.grad is not None) and (n_large.grad is not None)
            n.grad.data[:1] += self.embedder.shrink(n_large.grad).data
        if (sigma is not None) and sigma.requires_grad:
            assert (
                (sigma.grad is not None)
                and (sigma_large is not None)
                and (sigma_large.grad is not None)
            )
            sigma.grad += self.embedder.shrink(sigma_large.grad)
        if rho_tilde.requires_grad:
            assert (rho_tilde.grad is not None) and (rho_tilde_large.grad is not None)
            rho_tilde.grad += ~self.embedder.shrink(~rho_tilde_large.grad)


class Null(TreeNode):
    """No solvation model."""

    grid: Grid
    energy: Energy
    screening_length: float | None = None
    need_sigma: bool = False

    def __init__(self, *, checkpoint_in=None, grid: Grid):
        super().__init__()
        self.grid = grid
        self.energy = Energy()

    def update(self, fields: CavityFields) -> None:
        pass

    def save_variable_groups(self) -> dict[str, str | None]:
        return {}

    def get_save_fields(self, variables: Sequence[str]) -> dict[str, FieldR]:
        return {}


class FluidTerm:
    """DensityTerm adapter coupling `Fluid` solvation to electron density."""

    need_lap: bool = False
    need_tau: bool = False
    fluid: Fluid

    def __init__(self, fluid: Fluid) -> None:
        self.fluid = fluid

    @property
    def need_n(self) -> bool:
        return self.fluid.enabled

    @property
    def need_sigma(self) -> bool:
        return self.fluid.enabled and self.fluid.model.need_sigma

    def _evaluate(
        self,
        system: qimpy.dft.System,
        fields: qimpy.dft.electrons.DensityFields,
        *,
        requires_grad: bool,
    ) -> FieldH:
        assert fields.n is not None
        sigma: FieldR | None = None
        if self.need_sigma:
            assert fields.Dn is not None
            sigma = FieldR(fields.n.grid, data=fields.Dn.data[0].square().sum(dim=0))
            sigma.requires_grad_(requires_grad, clear=True)
        rho_tilde = fields.n_tilde[0] + system.ions.rho_tilde  # total solute charge
        rho_tilde.requires_grad_(requires_grad, clear=True)
        lattice_grad = (
            torch.zeros((3, 3), dtype=torch.double, device=rc.device)
            if system.lattice.requires_grad
            else None
        )
        self.fluid.update(
            fields.n,
            rho_tilde,
            system.ions.phi_o_offset,
            ions=system.ions,
            sigma=sigma,
            lattice_grad=lattice_grad,
        )
        if lattice_grad is not None:
            assert system.lattice.grad is not None
            system.lattice.grad += lattice_grad
        if requires_grad and (sigma is not None):
            assert (
                (sigma.grad is not None)
                and (fields.Dn is not None)
                and (fields.Dn.grad is not None)
            )
            fields.Dn.grad.data[0] += (2.0 * sigma.grad.data) * fields.Dn.data[0]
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
        if not (
            ions.rho_tilde.requires_grad
            or ions.n_core_tilde.requires_grad
            or ions.positions.requires_grad
            or system.lattice.requires_grad
        ):
            return
        rho_tilde = self._evaluate(system, fields, requires_grad=True)
        if ions.rho_tilde.requires_grad:
            ions.rho_tilde.grad += rho_tilde.grad
            if system.lattice.requires_grad:
                assert system.lattice.grad is not None
                eye3 = torch.eye(3, dtype=torch.double, device=rc.device)
                system.lattice.grad -= (rho_tilde.grad ^ ions.rho_tilde) * eye3
        if system.lattice.requires_grad:
            assert system.lattice.grad is not None
            eye3 = torch.eye(3, dtype=torch.double, device=rc.device)
            # Model adds +muShift * I treating phi_o_offset constant; in DFT phi_o_offset ~ 1/V:
            system.lattice.grad -= (
                float(self.fluid.model.energy.get("muShift", 0.0)) * eye3
            )
