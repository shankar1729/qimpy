from __future__ import annotations
from collections.abc import Mapping, Sequence
import json
from typing import Any, ClassVar

import numpy as np
import torch

from qimpy import rc, log, TreeNode, Energy
from qimpy.io import Checkpoint, CheckpointContext, CheckpointPath, Default
from qimpy.mpi import ProcessGrid
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid
from qimpy.grid.coulomb import Coulomb
from qimpy.fluid import Fluid
from .ions import Ions
from .electrons import Electrons
from .geometry import Dynamics, Geometry
from .export import Export


class System(TreeNode):
    """Overall system to calculate within QimPy"""

    SAVE_STAGES: ClassVar[tuple[str, ...]] = ("geometry", "end")
    SAVE_GROUP_EXPANSIONS: ClassVar[dict[str, tuple[str, ...]]] = {
        "minimal": ("minimal",),
        "state": ("state", "minimal"),
        "density": ("density",),
        "potential": ("potential",),
    }
    DEFAULT_SAVE: ClassVar[dict[str, list[str]]] = {
        "geometry": ["minimal"],
        "end": ["state", "density", "potential"],
    }

    lattice: Lattice  #: Lattice vectors / unit cell definition
    ions: Ions  #: Ionic positions and pseudopotentials
    symmetries: Symmetries  #: Point and space group symmetries
    electrons: Electrons  #: Electronic sub-system
    grid: Grid  #: Charge-density grid
    coulomb: Coulomb  #: Coulomb interactions on charge-density grid
    geometry: Geometry  #: Geometry actions, e.g., relaxation / dynamics
    export: Export  #: Exporters to interface with other codes
    energy: Energy  #: Energy components
    checkpoint: str | dict[str, str] | None  #: Filename or stage mapping for output
    save: dict[str, list[str]]  #: Selected variable groups per checkpoint stage
    process_grid: ProcessGrid  #: Process grid for parallelization
    fluid: Fluid  #: Fluid model for solvation

    def __init__(
        self,
        *,
        lattice: Lattice | dict | None = None,
        ions: Ions | dict | None = None,
        symmetries: Symmetries | dict | None = None,
        electrons: Electrons | dict | None = None,
        grid: Grid | dict | None = None,
        coulomb: Coulomb | dict | None = None,
        geometry: Geometry | dict | str | None = None,
        fluid: Fluid | dict | None = None,
        export: Export | dict | None = None,
        checkpoint: str | Mapping[str, str] | None | Default[None] = Default(None),
        checkpoint_in: str | CheckpointPath | None = None,
        save: Mapping[str, str | Sequence[str]] | str | None = None,
        process_grid_shape: tuple[int, ...] | None = None,
        read_wavefunction: bool = True,
    ):
        """Compose a System to calculate from its pieces. Each piece
        could be provided as an object or a dictionary of parameters
        suitable for initializing that object.

        Parameters
        ----------
        lattice
            :yaml:`Lattice vectors / unit cell definition.`
        ions
            :yaml:`Ionic positions and pseudopotentials.`
        symmetries
            :yaml:`Point and space group symmetries.`
        electrons
            :yaml:`Electronic sub-system.`
        grid
            :yaml:`Charge-density grid.`
        coulomb
            :yaml:`Coulomb interactions.`
        geometry
            :yaml:`Geometry actions such as relaxation and dynamics.`
            Specify name of geometry action eg. 'relax' if using default options for
            that action, and if not, specify an explicit  dictionary of parameters.
        fluid
            :yaml:`Fluid model for solvation.`
        export
            :yaml:`Export data for other codes.`
        checkpoint
            :yaml:`Checkpoint file or per-stage filename mapping to write.`
            May be a single filename (e.g. ``'calc.h5'``), ``None`` to disable
            writing checkpoints, or a dictionary mapping stage names
            (``'geometry'`` and/or ``'end'``) to filenames or format strings
            (e.g. ``'geom_{:04d}.h5'``).
        checkpoint_in
            :yaml:`Optional checkpoint file to read initial state and settings from.`
            Default: ``None`` (start from scratch).
        save
            :yaml:`Variable groups to write to checkpoints for each stage.`
            Supported groups are ``'minimal'``, ``'state'`` (which implies
            ``'minimal'``), ``'density'``, and ``'potential'``.
            Default: ``{'geometry': ['minimal'], 'end': ['state', 'density', 'potential']}``.
        process_grid_shape
            Parallelization dimensions over replicas, k-points and bands/basis, used
            to initialize a `qimpy.mpi.ProcessGrid`. Dimensions that are -1 will be
            auto-determined based on number of tasks available to split along them.
            Default: all process grid dimensions are auto-determined."""
        super().__init__()
        self.process_grid = ProcessGrid("rkb", process_grid_shape)

        # Open input checkpoint (if requested):
        cp_file: Checkpoint | None = None
        if isinstance(checkpoint_in, CheckpointPath):
            cp_in = checkpoint_in
        elif checkpoint_in is not None:
            cp_file = Checkpoint(str(checkpoint_in))
            cp_in = CheckpointPath(cp_file)
        else:
            cp_in = CheckpointPath()

        try:
            # Resolve root output checkpoint and save configuration from attrs:
            raw_checkpoint = (
                CheckpointPath.decode_attr(cp_in.attrs["checkpoint"])
                if (
                    isinstance(checkpoint, Default)
                    and cp_in
                    and ("checkpoint" in cp_in.attrs)
                )
                else (
                    None
                    if isinstance(checkpoint, Default)
                    else CheckpointPath.decode_attr(checkpoint)
                )
            )
            self.checkpoint = Checkpoint.normalize_config(
                raw_checkpoint, self.SAVE_STAGES
            )
            if (save is None) and cp_in and ("save" in cp_in.attrs):
                save_input: Any = cp_in.attrs["save"]
            elif save is None:
                save_input = self.DEFAULT_SAVE
            else:
                save_input = save

            # Determine any global axes that break symmetries:
            axes: dict[str, tuple[np.ndarray, bool]] = {}
            _add_axis(axes, "magnetization", electrons, ["fillings", "M"], True)
            _add_axis(axes, "magnetic field", electrons, ["fillings", "B"], True)
            # TODO: similarly account for applied electric fields

            self.add_child("lattice", Lattice, lattice, cp_in)
            self.add_child("ions", Ions, ions, cp_in, lattice=self.lattice)
            self.process_grid.provide_n_tasks("r", self.ions.n_replicas)
            self.add_child(
                "symmetries",
                Symmetries,
                symmetries,
                cp_in,
                lattice=self.lattice,
                labeled_positions=self.ions.labeled_positions,
                axes=axes,
            )
            self.add_child(
                "electrons",
                Electrons,
                electrons,
                cp_in,
                process_grid=self.process_grid,
                lattice=self.lattice,
                ions=self.ions,
                symmetries=self.symmetries,
                read_wavefunction=read_wavefunction,
            )

            log.info("\n--- Initializing Charge-Density Grid ---")
            self.add_child(
                "grid",
                Grid,
                grid,
                cp_in,
                lattice=self.lattice,
                symmetries=self.symmetries,
                group=self.electrons.group,  # Parallel
                ke_cutoff_wavefunction=self.electrons.basis.ke_cutoff,
            )

            self.add_child(
                "coulomb",
                Coulomb,
                coulomb,
                cp_in,
                grid=self.grid,
                n_ions=self.ions.n_ions,
                initialize=False,
            )

            self.add_child(
                "geometry",
                Geometry,
                geometry,
                cp_in,
                group=self.electrons.group,
                lattice=self.lattice,
            )
            self.add_child(
                "fluid",
                Fluid,
                fluid,
                cp_in,
                grid=self.grid,
                coulomb=self.coulomb,
            )

            self.add_child("export", Export, export, cp_in, system=self)

            # Initialize Coulomb kernels (knowing fluid state) and fluid grid:
            self.coulomb.initialize_kernels(self.fluid.enabled)
            self.fluid.initialize_grid()

            # Initialize ionic potentials, functionals, and energies at initial state:
            self.energy = Energy(name=self.electrons.fillings.free_energy_name)
            self.ions.update(self)
            self.electrons.initialize_functionals(self, cp_in.member("electrons"))

            # Refine stage-dependent save capabilities and validate/resolve save tree:
            is_dynamics = isinstance(self.geometry.action, Dynamics)
            has_forces = bool(self.ions.n_ions) and (not bool(self.electrons.fixed_H))
            self.ions.configure_save_variables(
                has_velocities=is_dynamics, has_forces=has_forces
            )
            self.lattice.configure_save_variables(
                has_strain_rate=(is_dynamics and self.lattice.movable),
                has_stress=(
                    self.lattice.compute_stress and not bool(self.electrons.fixed_H)
                ),
            )
            self.save = self.resolve_save(
                self.SAVE_STAGES, self.SAVE_GROUP_EXPANSIONS, save_input
            )
        finally:
            if cp_file is not None:
                cp_file.close()

        log.info(f"\nInitialization completed at t[s]: {rc.clock():.2f}\n")

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        if self.checkpoint is not None:
            cp_path.attrs["checkpoint"] = (
                self.checkpoint
                if isinstance(self.checkpoint, str)
                else json.dumps(self.checkpoint)
            )
        cp_path.attrs["save"] = json.dumps(self.save)

    def get_checkpoint_filename(self, stage: str, i_iter: int = 0) -> str | None:
        """Return formatted output checkpoint filename for `stage` and `i_iter`, or None."""
        if self.checkpoint is None:
            return None
        template = (
            self.checkpoint
            if isinstance(self.checkpoint, str)
            else self.checkpoint.get(stage)
        )
        if template is None:
            return None
        return template.format(i_iter, i_iter=i_iter)

    def save_stage(self, stage: str, i_iter: int = 0) -> None:
        """Write checkpoint for `stage` and `i_iter` if enabled in `self.checkpoint`."""
        if (filename := self.get_checkpoint_filename(stage, i_iter)) is not None:
            with Checkpoint(filename, writable=True) as cp:
                self.save_checkpoint(
                    CheckpointPath(cp), CheckpointContext(stage, i_iter)
                )

    def save_reset_checkpoint(self, filename: str, i_iter: int) -> None:
        """Write full state snapshot to `filename` for rebuilding `System`."""
        self._resolve_save_tree(
            self.SAVE_STAGES,
            {
                "geometry": set(self.SAVE_GROUP_EXPANSIONS["minimal"]),
                "end": {"minimal", "state", "density", "potential"},
            },
        )
        try:
            with Checkpoint(filename, writable=True) as cp:
                self.save_checkpoint(
                    CheckpointPath(cp), CheckpointContext("end", i_iter)
                )
        finally:
            self.resolve_save(self.SAVE_STAGES, self.SAVE_GROUP_EXPANSIONS, self.save)

    def geometry_grad(self) -> None:
        """Update geometric gradients i.e. forces and optionally, stresses."""
        # Initialize gradients:
        self.ions.positions.requires_grad_(True)
        self.ions.positions.grad = torch.zeros_like(self.ions.positions)
        if self.lattice.compute_stress:
            self.lattice.requires_grad_(True, clear=True)

        # Compute gradients:
        self.ions.accumulate_geometry_grad(self)  # includes ionic and electronic pieces

        # Disable gradient computation flags:
        self.ions.positions.requires_grad_(False)
        self.lattice.requires_grad_(False)

    def run(self) -> System:
        """Run any actions specified in the input and return the final `System`.

        Callers should only use the returned `System` afterwards: operations that reset
        the plane-wave basis construct a fresh `System` and destroy the original one."""
        system = self.geometry.run(self)  # in general, system != self after this
        system.export(system)
        return system


def _add_axis(
    axes: dict[str, tuple[np.ndarray, bool]],
    name: str,
    obj: Any,
    path: list[str],
    is_pseudovector: bool,
) -> None:
    """Add `name`d axis that should reduce symmetries to `axes`. Check from
    `path` within object `obj`, which could be a dictionary of parameters."""
    if obj is None:
        return
    if len(path):
        # Recur down to the appropriate sub-object:
        if isinstance(obj, dict):
            if path[0] in obj:
                _add_axis(axes, name, obj[path[0]], path[1:], is_pseudovector)
        else:
            if hasattr(obj, path[0]):
                _add_axis(axes, name, getattr(obj, path[0]), path[1:], is_pseudovector)
    else:
        # Check if object itself is suitable as an axis:
        axis = np.array(obj, dtype=float).flatten()
        if len(axis) == 3:
            axes[name] = (axis, is_pseudovector)
