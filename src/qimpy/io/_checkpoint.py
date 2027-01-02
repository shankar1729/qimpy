from __future__ import annotations
from collections.abc import Sequence
import json
import os
from typing import Any, NamedTuple, TypeVar

import h5py
import numpy as np
import torch

from qimpy import log, rc
from qimpy.mpi import TaskDivision
from . import Default, WithDefault, cast_default, CheckpointOverrideException

T = TypeVar("T")


class Checkpoint(h5py.File):
    """Helper for checkpoint load/save from HDF5 files."""

    writable: bool  #: Whether file has been opened for writing
    filename_move: str  #: If non-empty, move to this filename upon closing

    def __init__(
        self,
        filename: str,
        *,
        writable: bool = False,
        rotate: bool = True,
    ) -> None:
        """Open a HDF5 checkpoint file `filename` for read or write based on `writable`.

        In write mode, if `rotate` (the default), the file is first written to
        `filename` + '.part' and then rotated into `filename` upon closing
        (with a previously existing `filename` moved into `filename` + '.bak').
        This prevents corruption of the checkpoint if the job is terminated
        due to time limit while the checkpoint is being written.
        """
        self.writable = writable
        if writable and rotate:
            filename_open = filename + ".part"  # Open this filename for writing,
            self.filename_move = filename  # and move to this one when done.
        else:
            filename_open = filename  # Directly open the target filename,
            self.filename_move = ""  # and don't move at the end
        mode = "w" if writable else "r"  # don't allow r+, a etc. for safety

        # Use parallel-h5py if needed and supported, else wrap serial-h5py from head:
        driver_args = {}
        self.write_from_head = False
        if rc.n_procs > 1:
            if h5py.get_config().mpi:
                driver_args = dict(driver="mpio", comm=rc.comm)
            elif writable:  # Can read independently without parallel support
                self.write_from_head = True
                if not rc.is_head:
                    # Non-head processes work in-memory and don't write file:
                    driver_args = dict(driver="core", backing_store=False)
        super().__init__(filename_open, mode, **driver_args)
        mode_name = "writing:" if writable else "reading"
        log.info(f"\nOpened checkpoint file '{filename_open}' for {mode_name}")

    def close(self):
        """Close the file, and perform rotations if applicable."""
        filename = self.filename  # remember where the file was before closing
        super().close()  # actually close the file
        if self.filename_move and rc.is_head:
            if os.path.isfile(self.filename_move):
                log.info(f"Moving {self.filename_move} -> {self.filename_move}.bak")
                os.replace(self.filename_move, self.filename_move + ".bak")
            log.info(f"Moving {filename} -> {self.filename_move}")
            os.rename(filename, self.filename_move)
        if self.write_from_head:
            rc.comm.Barrier()

    def _write_slice(
        self, dset: Any, offset: tuple[int, ...], data: torch.Tensor | np.ndarray
    ) -> None:
        """Write a slice of data to dataset `dset` at offset `offset`
        from `data` (taking care of transfer to CPU if needed).
        All processes must call this collectively when `write_from_head` is active.
        """
        assert self.writable
        assert len(offset) == len(data.shape)
        assert len(offset) == len(dset.shape)
        arr = rc.to_np(data) if isinstance(data, torch.Tensor) else data
        if self.write_from_head:
            # Collect offset and size metadata from all processes on head:
            ndim = len(dset.shape)
            meta = np.array([*offset, *arr.shape], dtype=np.int64)
            all_meta = (
                np.empty((rc.n_procs, 2 * ndim), dtype=np.int64) if rc.is_head else None
            )
            rc.comm.Gather(meta, all_meta, root=0)

            if rc.is_head:
                assert all_meta is not None
                # Write head's own data:
                if arr.size:
                    index = tuple(
                        slice(offset[k], offset[k] + s) for k, s in enumerate(arr.shape)
                    )
                    dset[index] = arr

                # Recv and write data from non-head processes:
                for i_proc in range(1, rc.n_procs):
                    off_i = all_meta[i_proc, :ndim]
                    shape_i = tuple(int(s) for s in all_meta[i_proc, ndim:])
                    if int(np.prod(shape_i)):
                        buf = np.empty(shape_i, dtype=dset.dtype)
                        rc.comm.Recv(buf, source=i_proc, tag=i_proc)
                        index = tuple(
                            slice(int(o), int(o) + s) for o, s in zip(off_i, shape_i)
                        )
                        dset[index] = buf
            elif arr.size:
                # Send data to head for writing:
                rc.comm.Send(
                    np.ascontiguousarray(arr, dtype=dset.dtype), dest=0, tag=rc.i_proc
                )
            return
        if arr.size:
            index = tuple(
                slice(offset[i], offset[i] + s_i) for i, s_i in enumerate(arr.shape)
            )
            dset[index] = arr

    def create_dataset(
        self,
        name: str,
        shape: Sequence[int] | None = None,
        dtype: Any = None,
        data: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Create a dataset at `name`, converting `torch.dtype` to NumPy if needed."""
        if isinstance(dtype, torch.dtype):
            dtype = rc.np_type[dtype]
        return super().create_dataset(
            name, shape=shape, dtype=dtype, data=data, **kwargs
        )

    @staticmethod
    def normalize_config(
        checkpoint: Any, save_stages: Sequence[str]
    ) -> str | dict[str, str] | None:
        """Validate and normalize a `checkpoint` output path or stage-path mapping."""
        if checkpoint is None:
            return None
        if isinstance(checkpoint, str):
            return checkpoint
        if isinstance(checkpoint, dict):
            normalized: dict[str, str] = {}
            for stage, filename in checkpoint.items():
                if stage not in save_stages:
                    raise ValueError(
                        f"Unknown checkpoint stage '{stage}'; "
                        f"expected one of {tuple(save_stages)}."
                    )
                if filename is None:
                    continue
                if not isinstance(filename, str):
                    raise ValueError(
                        f"checkpoint path for stage '{stage}' must be a string or None, "
                        f"got {filename!r}."
                    )
                normalized[stage] = filename
            return normalized or None
        raise ValueError(
            f"checkpoint must be a filename, stage mapping, or None, got {checkpoint!r}."
        )


class CheckpointPath(NamedTuple):
    """Combination of optional checkpoint and path within it.
    Useful as construction parameter for objects, to load data from
    checkpoint when available."""

    checkpoint: Checkpoint | None = None  #: Checkpoint, if available.
    path: str = ""  #: Path within checkpoint

    def relative(self, relative_path: str) -> CheckpointPath:
        """Create `CpPath` with path relative to current one.
        Specifically, `relative_path` is the path of the result relative
        to `self.path`.
        """
        if not relative_path:
            return self
        return CheckpointPath(
            checkpoint=self.checkpoint, path="/".join((self.path, relative_path))
        )

    def member(self, name: str) -> CheckpointPath:
        """Member `name` at `path` within `checkpoint`, if present.
        Otherwise, return an empty `CpPath`.
        """
        path = "/".join((self.path, name))
        return (
            CheckpointPath(checkpoint=self.checkpoint, path=path)
            if ((self.checkpoint is not None) and (path in self.checkpoint))
            else CheckpointPath()
        )

    def __bool__(self):
        return self.checkpoint is not None

    @staticmethod
    def decode_attr(value: Any) -> Any:
        """Decode JSON-encoded mapping attributes stored in HDF5 back into dicts."""
        if isinstance(value, str) and value.startswith("{") and value.endswith("}"):
            try:
                decoded = json.loads(value)
            except json.JSONDecodeError:
                return value
            if isinstance(decoded, dict):
                return decoded
        return value

    @property
    def attrs(self):
        """Access attributes at `path` within `checkpoint`."""
        checkpoint, path = self
        assert checkpoint is not None
        if not path:
            return checkpoint.attrs
        if (path not in checkpoint) and checkpoint.writable:
            checkpoint.create_group(path)
        return checkpoint[path].attrs

    def override(
        self, var_name: str, var: WithDefault[T], overridable: bool = False
    ) -> T:
        """Read `var_name` from checkpoint, optionally overridden by `var`.
        If not `overrideable`, raise error if `var` is not a default."""
        if self.checkpoint is None:
            return cast_default(var)  # No checkpoint, use var (or default)
        if isinstance(var, Default):
            return self.attrs[var_name]  # Use checkpoint and ignore default value
        if overridable:
            return cast_default(var)  # Use explicitly specified value when allowed
        else:
            raise CheckpointOverrideException(var_name)  # and raise, when not allowed

    def write(
        self,
        name: str,
        data: torch.Tensor | np.ndarray,
        *,
        division: TaskDivision | Sequence[TaskDivision] | None = None,
        sizes: Sequence[int] | Sequence[Sequence[int]] | None = None,
        dim: int | Sequence[int] = 0,
        shape: Sequence[int] | None = None,
    ) -> str:
        """Write `data` to `name` within current path and return `name`.

        When `division` (`TaskDivision` or sequence thereof) or `sizes`
        (per-rank counts along `rc.comm`) is provided for axis/axes `dim`,
        create the global dataset collectively and write each rank's slice.
        Optional `shape` overrides the global dataset shape and trims any
        excess padding from `data`. Otherwise, write the full array from head.
        """
        checkpoint, path = self.relative(name)
        assert checkpoint is not None
        divided = _parse_divisions(data.ndim, division, sizes, dim)
        if not divided:
            # Write full array from head:
            dset_shape = data.shape if (shape is None) else tuple(shape)
            assert len(dset_shape) == data.ndim
            data_out = (
                data[tuple(slice(s) for s in dset_shape)]
                if (shape is not None)
                else data
            )
            dset = checkpoint.create_dataset(path, dset_shape, data.dtype)
            if rc.is_head:
                dset[...] = (
                    rc.to_np(data_out)
                    if isinstance(data_out, torch.Tensor)
                    else data_out
                )
            return name

        # Determine shape and create dataset collectively:
        dset_shape = (
            tuple(
                divided[k][2] if (k in divided) else s for k, s in enumerate(data.shape)
            )
            if (shape is None)
            else tuple(shape)
        )
        assert len(dset_shape) == data.ndim
        dset = checkpoint.create_dataset(path, dset_shape, data.dtype)

        # Determine local size and offset along each dimension:
        offset: list[int] = []
        local_sizes: list[int] = []
        for k, s in enumerate(data.shape):
            if k in divided:
                i_start, i_stop, _ = divided[k]
                expected = max(0, min(dset_shape[k], i_stop) - i_start)
                if s and (s < expected):
                    raise ValueError(
                        f"Local slice size {s} along dim {k} is smaller than "
                        f"expected {expected} for {path}."
                    )
                offset.append(min(i_start, dset_shape[k]))
                local_sizes.append(min(s, expected))
            else:
                if all(data.shape) and (s < dset_shape[k]):
                    raise ValueError(
                        f"Local size {s} along dim {k} is smaller than "
                        f"dataset size {dset_shape[k]} for {path}."
                    )
                offset.append(0)
                local_sizes.append(min(s, dset_shape[k]))

        # Write local slice:
        data_out = data[tuple(slice(s) for s in local_sizes)]
        checkpoint._write_slice(dset, tuple(offset), data_out)
        return name

    def _get_dataset(self, name: str, report: bool) -> Any:
        """Resolve, log, and return HDF5 dataset for `name`."""
        checkpoint, path = self.relative(name)
        assert checkpoint is not None
        assert path in checkpoint
        if report:
            log.info(f"Loading {name or path.rsplit('/', 1)[-1]}")
        return checkpoint[path]

    def _has_dataset(self, name: str) -> bool:
        """Return whether `name` exists in an open checkpoint."""
        checkpoint, path = self.relative(name)
        return (checkpoint is not None) and (path in checkpoint)

    def read(
        self,
        name: str,
        report: bool = True,
        *,
        division: TaskDivision | Sequence[TaskDivision] | None = None,
        sizes: Sequence[int] | Sequence[Sequence[int]] | None = None,
        dim: int | Sequence[int] = 0,
        shape: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Read full dataset or MPI slice from `name`, reporting to log if `report`.

        When `division` or `sizes` is provided for axis/axes `dim`, read this
        rank's slice along `dim`. Optional `shape` caps the maximum number of
        elements read along each dimension (e.g., to handle extra/padded sizes).
        """
        dset = self._get_dataset(name, report)
        max_shape = (
            dset.shape
            if (shape is None)
            else tuple(min(ds, sh) for ds, sh in zip(dset.shape, shape))
        )
        assert len(max_shape) == len(dset.shape)
        divided = _parse_divisions(len(dset.shape), division, sizes, dim)
        if not divided:
            index: Any = (
                slice(None) if (shape is None) else tuple(slice(s) for s in max_shape)
            )
            return rc.from_np(dset[index])

        # Read slices on each process independently:
        slices: list[slice] = []
        for k, max_s in enumerate(max_shape):
            if k in divided:
                i_start, i_stop, _ = divided[k]
                off = min(i_start, max_s)
                slices.append(slice(off, off + max(0, min(max_s, i_stop) - i_start)))
            else:
                slices.append(slice(0, max_s))
        return rc.from_np(dset[tuple(slices)])

    def read_np(self, name: str, report: bool = True) -> np.ndarray:
        """Read entire dataset from `name`, reporting to log if `report`."""
        return np.array(self._get_dataset(name, report))

    def read_optional(self, name: str, report: bool = True) -> torch.Tensor | None:
        """Handle optional dataset with `read`, returning None if not found."""
        return self.read(name, report) if self._has_dataset(name) else None

    def read_optional_np(self, name: str, report: bool = True) -> np.ndarray | None:
        """Handle optional dataset with `read_np`, returning None if not found."""
        return self.read_np(name, report) if self._has_dataset(name) else None

    def write_str(self, name: str, data: str) -> str:
        """Write string `str` available on all processes to `name` within current path.
        Data is written as a fixed-length byte string to support parallel access.
        Returns `name`, which is convenient for accumulating the names of
        written datasets during reporting."""
        checkpoint, path = self.relative(name)
        assert checkpoint is not None
        checkpoint[path] = np.bytes_(data)
        return name

    def read_str(self, name: str) -> str:
        """Read fixed-length byte string from checkpoint as a regular string."""
        checkpoint, path = self.relative(name)
        assert checkpoint is not None
        return str(np.bytes_(checkpoint[path]).decode())

    def read_str_list(self, name: str, sep: str = ",") -> list[str]:
        """Read list of regular strings tokenized from single byte string in checkpoint.
        This handles the edge case of an empty list (whereas str.split returns [''])."""
        result = self.read_str(name)
        return result.split(sep) if result else list[str]()

    def __getitem__(self, key) -> Any:
        checkpoint, path = self.relative(key)
        assert checkpoint is not None
        return checkpoint[path]

    def __setitem__(self, key, value: Any) -> None:
        checkpoint, path = self.relative(key)
        assert checkpoint is not None
        checkpoint[path] = value


class CheckpointContext(NamedTuple):
    """Identify from where/when a checkpoint is being written."""

    stage: (
        str  #: Stage of calculation being checkpointed e.g. "geometry", "step", "end"
    )
    i_iter: int = 0  #: Iteration number of that stage


def _parse_divisions(
    ndim: int,
    division: TaskDivision | Sequence[TaskDivision] | None,
    sizes: Sequence[int] | Sequence[Sequence[int]] | None,
    dim: int | Sequence[int],
) -> dict[int, tuple[int, int, int]]:
    """Resolve divided axis specs to `{axis: (i_start, i_stop, n_tot)}`."""
    if (division is not None) and (sizes is not None):
        raise ValueError("Specify at most one of 'division' and 'sizes'.")
    if (division is None) and (sizes is None):
        return {}

    dims = [dim] if isinstance(dim, int) else list(dim)
    axes = [d % ndim for d in dims]
    if len(set(axes)) != len(axes):
        raise ValueError(f"Duplicate dimension in dim={dim!r}.")

    if division is not None:
        # Determine local slices and total sizes directly from TaskDivision objects:
        divs = [division] if isinstance(division, TaskDivision) else list(division)
        if len(divs) != len(axes):
            raise ValueError(
                f"Expected {len(axes)} divisions for dim={dim!r}, got {len(divs)}."
            )
        return {axis: (d.i_start, d.i_stop, d.n_tot) for axis, d in zip(axes, divs)}

    # Compute local slices and total sizes from per-process sizes:
    assert sizes is not None
    sizes_list: Sequence[Sequence[int]] = (
        [sizes]  # type: ignore[list-item]
        if (not sizes or isinstance(sizes[0], (int, np.integer)))
        else sizes  # type: ignore[assignment]
    )
    if len(sizes_list) != len(axes):
        raise ValueError(
            f"Expected {len(axes)} size sequences for dim={dim!r}, "
            f"got {len(sizes_list)}."
        )
    divided: dict[int, tuple[int, int, int]] = {}
    for axis, s_proc in zip(axes, sizes_list):
        if len(s_proc) != rc.n_procs:
            raise ValueError(
                f"Expected {rc.n_procs} per-rank sizes, got {len(s_proc)}."
            )
        counts = [int(s) for s in s_proc]
        i_start = sum(counts[: rc.i_proc])
        divided[axis] = (i_start, i_start + counts[rc.i_proc], sum(counts))
    return divided
