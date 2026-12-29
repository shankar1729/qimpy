from __future__ import annotations
from collections.abc import Mapping, Sequence
import json
from typing import Any, ClassVar

from qimpy import TreeNode
from qimpy.io import CheckpointPath, Checkpoint, CheckpointContext, Default
from qimpy.mpi import ProcessGrid
from qimpy.profiler import stopwatch
from .geometry import Geometry
from .material import Material, FermiCircle
from .material.ab_initio import AbInitio
from .material.single_band import SingleBand
from . import TimeEvolution


class Transport(TreeNode):
    SAVE_STAGES: ClassVar[tuple[str, ...]] = ("step", "end")
    SAVE_GROUP_EXPANSIONS: ClassVar[dict[str, tuple[str, ...]]] = {
        "minimal": ("minimal",),
        "state": ("state", "minimal"),
    }
    DEFAULT_SAVE: ClassVar[dict[str, list[str]]] = {
        "step": ["minimal"],
        "end": ["state"],
    }

    material: Material
    geometry: Geometry
    time_evolution: TimeEvolution
    checkpoint: str | dict[str, str] | None  #: Filename or stage pattern for output
    save_config: dict[str, list[str]]  #: Selected variable groups per stage
    process_grid: ProcessGrid  #: Process grid for parallelization

    def __init__(
        self,
        *,
        ab_initio: AbInitio | dict | None = None,
        fermi_circle: FermiCircle | dict | None = None,
        single_band: SingleBand | dict | None = None,
        geometry: Geometry | dict | None = None,
        time_evolution: TimeEvolution | dict | None = None,
        checkpoint: str | Mapping[str, str] | None | Default[None] = Default(None),
        checkpoint_in: str | CheckpointPath | None = None,
        save: Mapping[str, str | Sequence[str]] | str | None = None,
        process_grid_shape: tuple[int, ...] | None = None,
    ):
        """Compose a System to calculate from its pieces. Each piece
        could be provided as an object or a dictionary of parameters
        suitable for initializing that object.

        Parameters
        ----------
        ab_initio
            :yaml:`Ab-initio material.`
            Exactly one supported material type must be specified.
        fermi_circle
            :yaml:`Fermi-circle material for graphene/2DEG.`
            Exactly one supported material type must be specified.
        single_band
            :yaml:`Single-band model material for energy-resolved charge transport.`
            Exactly one supported material type must be specified.
        geometry
            :yaml:`Geometry specification for spatial transport.`
            Specifies a cell-centered finite-volume transport on a mesh consisting
            of triangles in 2D and line segments in 1D.
        time_evolution
            :yaml:`Time integration options.`
        checkpoint
            :yaml:`Checkpoint file pattern or per-stage mapping to write.`
            May be a filename / integer format pattern (e.g. ``'frame{:04d}.h5'``),
            ``None`` to disable writing checkpoints, or a dictionary mapping
            stage names (``'step'`` and/or ``'end'``) to filename patterns.
        checkpoint_in
            :yaml:`Optional checkpoint file to read initial state and settings from.`
            Default: ``None`` (start from scratch).
        save
            :yaml:`Variable groups to write to checkpoints for each stage.`
            Supported groups are ``'minimal'`` (observables/flux/probes) and
            ``'state'`` (which implies ``'minimal'`` and also writes ``rho``).
            Default: ``{'step': ['minimal'], 'end': ['state']}``.
        process_grid_shape
            Parallelization dimensions over replicas, k-points and bands/basis, used
            to initialize a `qimpy.mpi.ProcessGrid`. Dimensions that are -1 will be
            auto-determined based on number of tasks available to split along them.
            Default: all process grid dimensions are auto-determined."""
        super().__init__()
        self.process_grid = ProcessGrid("rk", process_grid_shape)
        self.process_grid.provide_n_tasks("k", 1)  # prefer r-split if unspecified

        cp_file: Checkpoint | None = None
        if isinstance(checkpoint_in, CheckpointPath):
            cp_in = checkpoint_in
        elif checkpoint_in is not None:
            cp_file = Checkpoint(str(checkpoint_in))
            cp_in = CheckpointPath(cp_file)
        else:
            cp_in = CheckpointPath()

        try:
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

            self.add_child_one_of(
                "material",
                cp_in,
                TreeNode.ChildOptions(
                    "ab-initio", AbInitio, ab_initio, process_grid=self.process_grid
                ),
                TreeNode.ChildOptions(
                    "fermi-circle",
                    FermiCircle,
                    fermi_circle,
                    process_grid=self.process_grid,
                ),
                TreeNode.ChildOptions(
                    "single-band",
                    SingleBand,
                    single_band,
                    process_grid=self.process_grid,
                ),
                have_default=False,
            )
            self.add_child(
                "geometry",
                Geometry,
                geometry,
                cp_in,
                material=self.material,
                process_grid=self.process_grid,
            )
            self.add_child(
                "time_evolution",
                TimeEvolution,
                time_evolution,
                cp_in,
                dt_max_sources=[self.geometry, self.material],
            )
            self.save_config = self.resolve_save(
                self.SAVE_STAGES, self.SAVE_GROUP_EXPANSIONS, save_input
            )
        finally:
            if cp_file is not None:
                cp_file.close()

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        if self.checkpoint is not None:
            cp_path.attrs["checkpoint"] = (
                self.checkpoint
                if isinstance(self.checkpoint, str)
                else json.dumps(self.checkpoint)
            )
        cp_path.attrs["save"] = json.dumps(self.save_config)

    def get_checkpoint_filename(self, stage: str, i_step: int = 0) -> str | None:
        """Return formatted output checkpoint filename for `stage` and `i_step`, or None."""
        if self.checkpoint is None:
            return None
        template = (
            self.checkpoint
            if isinstance(self.checkpoint, str)
            else self.checkpoint.get(stage)
        )
        if template is None:
            return None
        return template.format(i_step, i_iter=i_step)

    def run(self):
        self.time_evolution.run(self)

    @stopwatch
    def save(self, i_step: int, stage: str = "step") -> None:
        if (filename := self.get_checkpoint_filename(stage, i_step)) is not None:
            with Checkpoint(filename, writable=True, rotate=False) as cp:
                self.save_checkpoint(
                    CheckpointPath(cp), CheckpointContext(stage, i_step)
                )
