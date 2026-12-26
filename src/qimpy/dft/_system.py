from typing import Any

import numpy as np
import torch

from qimpy import rc, log, TreeNode, Energy
from qimpy.io import Checkpoint, CheckpointPath
from qimpy.mpi import ProcessGrid
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid
from qimpy.grid.coulomb import Coulomb
from qimpy.fluid import Fluid
from .ions import Ions
from .electrons import Electrons
from .geometry import Geometry
from .export import Export


class System(TreeNode):
    """Overall system to calculate within QimPy"""

    lattice: Lattice  #: Lattice vectors / unit cell definition
    ions: Ions  #: Ionic positions and pseudopotentials
    symmetries: Symmetries  #: Point and space group symmetries
    electrons: Electrons  #: Electronic sub-system
    grid: Grid  #: Charge-density grid
    coulomb: Coulomb  #: Coulomb interactions on charge-density grid
    geometry: Geometry  #: Geometry actions, e.g., relaxation / dynamics
    export: Export  #: Exporters to interface with other codes
    energy: Energy  #: Energy components
    checkpoint_out: str | None  #: Filename for output checkpoint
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
        checkpoint: str | CheckpointPath | None = None,
        checkpoint_out: str | None = None,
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
            :yaml:`Checkpoint file to read at start-up.`
        checkpoint_out
            :yaml:`Checkpoint file to write.`
            Defaults to `checkpoint` if unspecified.
        process_grid_shape
            Parallelization dimensions over replicas, k-points and bands/basis, used
            to initialize a `qimpy.mpi.ProcessGrid`. Dimensions that are -1 will be
            auto-determined based on number of tasks available to split along them.
            Default: all process grid dimensions are auto-determined."""
        super().__init__()
        self.process_grid = ProcessGrid("rkb", process_grid_shape)
        # Set in and out checkpoints:
        if isinstance(checkpoint, CheckpointPath):
            checkpoint_in = checkpoint
            self.checkpoint_out = checkpoint_out
        else:
            checkpoint_in = CheckpointPath()
            if checkpoint is not None:
                try:
                    checkpoint_in = CheckpointPath(Checkpoint(checkpoint))
                except OSError:  # Raised by h5py when file not readable
                    log.info(f"Cannot load checkpoint file '{checkpoint}'")
            self.checkpoint_out = (
                checkpoint if checkpoint_out is None else checkpoint_out
            )

        # Determine any global axes that break symmetries:
        axes: dict[str, tuple[np.ndarray, bool]] = {}
        _add_axis(axes, "magnetization", electrons, ["fillings", "M"], True)
        _add_axis(axes, "magnetic field", electrons, ["fillings", "B"], True)
        # TODO: similarly account for applied electric fields

        self.add_child("lattice", Lattice, lattice, checkpoint_in)
        self.add_child("ions", Ions, ions, checkpoint_in, lattice=self.lattice)
        self.process_grid.provide_n_tasks("r", self.ions.n_replicas)
        self.add_child(
            "symmetries",
            Symmetries,
            symmetries,
            checkpoint_in,
            lattice=self.lattice,
            labeled_positions=self.ions.labeled_positions,
            axes=axes,
        )
        self.add_child(
            "electrons",
            Electrons,
            electrons,
            checkpoint_in,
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
            checkpoint_in,
            lattice=self.lattice,
            symmetries=self.symmetries,
            group=self.electrons.group,  # Parallel
            ke_cutoff_wavefunction=self.electrons.basis.ke_cutoff,
        )

        self.add_child(
            "coulomb",
            Coulomb,
            coulomb,
            checkpoint_in,
            grid=self.grid,
            n_ions=self.ions.n_ions,
            initialize=False,
        )

        self.add_child(
            "geometry",
            Geometry,
            geometry,
            checkpoint_in,
            group=self.electrons.group,
            lattice=self.lattice,
        )
        self.add_child(
            "fluid",
            Fluid,
            fluid,
            checkpoint_in,
            grid=self.grid,
            coulomb=self.coulomb,
        )

        self.add_child("export", Export, export, checkpoint_in, system=self)

        # Initialize Coulomb kernels (knowing fluid state) and fluid grid:
        self.coulomb.initialize_kernels(self.fluid.enabled)
        self.fluid.initialize_grid()

        # Initialize ionic potentials, functionals, and energies at initial state:
        self.energy = Energy(name=self.electrons.fillings.free_energy_name)
        self.ions.update(self)
        self.electrons.initialize_functionals(self, checkpoint_in.member("electrons"))

        log.info(f"\nInitialization completed at t[s]: {rc.clock():.2f}\n")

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

    def run(self) -> None:
        """Run any actions specified in the input."""
        self.geometry.run(self)
        self.export(self)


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
