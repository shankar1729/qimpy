from __future__ import annotations
from collections.abc import Mapping, Sequence

import torch
import torch.distributed as dist
import numpy as np


from qimpy import rc, TreeNode
from qimpy.io import CheckpointPath
from qimpy.mpi import TaskDivision


class History(TreeNode):
    """Helper to save history along trajectory."""

    group: dist.ProcessGroup
    iter_division: TaskDivision  # Division of iterations over MPI
    i_iter: int  # Current iteration / last iteration for which history available
    save_map: dict[str, np.ndarray]  # Names and data for quantities to save

    def __init__(
        self,
        *,
        group: dist.ProcessGroup,
        n_max: int,
        i_iter: int = 0,
        save: Mapping[str, str | Sequence[str]] | str | None = None,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize trajectory history storage.

        Parameters
        ----------
        save
            :yaml:`Variables to save in checkpoints for each stage.`
            Supported variable: ``history`` (in group ``minimal``).
        """
        super().__init__(save=save)
        self.group = group
        self.iter_division = TaskDivision(
            n_tot=n_max, n_procs=group.size(), i_proc=group.rank()
        )
        self.i_iter = i_iter
        self.save_map = {}

        if checkpoint_in:
            checkpoint, path = checkpoint_in
            assert checkpoint is not None
            group = checkpoint[path]
            for name in group.keys():
                dset = group[name]  # version in file
                data = np.empty(
                    (self.iter_division.n_mine,) + dset.shape[1:], dtype=dset.dtype
                )  # for version in memory, split over MPI
                data_in = rc.to_np(
                    checkpoint_in.read(
                        name,
                        division=self.iter_division,
                        dim=0,
                        shape=(self.i_iter + 1,) + dset.shape[1:],
                    )
                )
                if data_in.shape[0] > 0:
                    data[: data_in.shape[0]] = data_in
                self.save_map[name] = data

    @property
    def enabled(self) -> bool:
        """Whether trajectory history saving is enabled for any checkpoint stage."""
        if self._resolved_save_variables is None:
            return True
        return any("history" in v for v in self._resolved_save_variables.values())

    def save_variable_groups(self) -> dict[str, str | None]:
        return {"history": "minimal"}

    def add(self, name: str, value: float | torch.Tensor) -> None:
        """Add current `value` for variable `name` to history."""
        data = np.array(value) if isinstance(value, float) else rc.to_np(value)
        if name not in self.save_map:
            assert self.i_iter == 0  # if not, previous history must have been read in
            self.save_map[name] = np.empty(
                (self.iter_division.n_mine,) + data.shape, dtype=data.dtype
            )
        if self.iter_division.is_mine(self.i_iter):
            i_out = self.i_iter - self.iter_division.i_start  # local index
            self.save_map[name][i_out] = data

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        cp_path.attrs["i_iter"] = self.i_iter
        if "history" in variables:
            for name, data in self.save_map.items():
                self._save(cp_path.relative(name), data)

    def _save(self, cp_path: CheckpointPath, data: np.ndarray) -> None:
        """Save history `data` up to `i_iter`'th iteration to `cp_path`."""
        cp_path.write(
            "",
            data,
            division=self.iter_division,
            dim=0,
            shape=(self.i_iter + 1,) + data.shape[1:],
        )
