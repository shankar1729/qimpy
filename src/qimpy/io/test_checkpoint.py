from pathlib import Path

import numpy as np
import pytest
import torch

from qimpy import rc
from qimpy.io import Checkpoint, CheckpointPath
from qimpy.mpi import TaskDivision


def _shared_path(tmp_path: Path, name: str) -> str:
    shared = rc.comm.bcast(str(tmp_path), root=0) if rc.n_procs > 1 else str(tmp_path)
    if rc.n_procs > 1:
        rc.comm.Barrier()
    return str(Path(shared) / name)


def test_checkpoint_path_read_write(tmp_path: Path) -> None:
    """Verify full, 1D/2D `division` and `sizes`, and `shape` padding in `CheckpointPath`."""
    cp_file = _shared_path(tmp_path, "cp_test.h5")

    full_z = torch.arange(6, dtype=torch.double, device=rc.device).reshape(2, 3)
    full_z = full_z + 1j * (full_z + 10.0)

    div0 = TaskDivision(n_tot=7, n_procs=rc.n_procs, i_proc=rc.i_proc)
    data_1d = torch.arange(7 * 4, dtype=torch.double, device=rc.device).reshape(7, 4)
    local_1d = data_1d[div0.i_start : div0.i_stop]

    # 2D division with padding along the second divided dimension:
    div_a = TaskDivision(n_tot=5, n_procs=rc.n_procs, i_proc=rc.i_proc)
    n_b_unpadded = 5
    div_b = TaskDivision(n_tot=n_b_unpadded + 2, n_procs=rc.n_procs, i_proc=rc.i_proc)
    data_2d = torch.arange(
        5 * n_b_unpadded, dtype=torch.double, device=rc.device
    ).reshape(5, n_b_unpadded) * (1.0 + 0.5j)
    local_2d = torch.zeros(
        (2, div_a.n_mine, div_b.n_mine), dtype=torch.cdouble, device=rc.device
    )
    b_valid = max(0, min(n_b_unpadded, div_b.i_stop) - div_b.i_start)
    if b_valid:
        local_2d[:, :, :b_valid] = data_2d[
            None, div_a.i_start : div_a.i_stop, div_b.i_start : div_b.i_start + b_valid
        ]

    # Per-rank explicit sizes list (with an empty rank when n_procs > 1):
    counts = [i + 1 for i in range(rc.n_procs)]
    off_sz = sum(counts[: rc.i_proc])
    n_tot_sz = sum(counts)
    data_sz = torch.arange(3 * n_tot_sz, dtype=torch.double, device=rc.device).reshape(
        3, n_tot_sz
    )
    local_sz = data_sz[:, off_sz : off_sz + counts[rc.i_proc]]

    counts_int = [
        0 if (i == rc.n_procs - 1 and rc.n_procs > 1) else 2 for i in range(rc.n_procs)
    ]
    off_int = sum(counts_int[: rc.i_proc])
    data_int = torch.arange(sum(counts_int), dtype=torch.long, device=rc.device)
    local_int = data_int[off_int : off_int + counts_int[rc.i_proc]]

    counts_int = [
        0 if (i == rc.n_procs - 1 and rc.n_procs > 1) else 2 for i in range(rc.n_procs)
    ]
    off_int = sum(counts_int[: rc.i_proc])
    data_int = torch.arange(sum(counts_int), dtype=torch.long, device=rc.device)
    local_int = data_int[off_int : off_int + counts_int[rc.i_proc]]

    with Checkpoint(cp_file, writable=True, rotate=False) as cp:
        root = CheckpointPath(cp)
        root.write("full_z", full_z)
        root.write("div_1d", local_1d, division=div0, dim=0)
        root.relative("direct_1d").write("", local_1d, division=div0, dim=0)
        root.write(
            "div_2d",
            local_2d,
            division=(div_a, div_b),
            dim=(1, 2),
            shape=(2, div_a.n_tot, n_b_unpadded),
        )
        root.write("by_sizes", local_sz, sizes=counts, dim=-1)
        root.write("int_empty", local_int, sizes=counts_int, dim=0)

        with pytest.raises(ValueError, match="at most one"):
            root.write("bad", local_1d, division=div0, sizes=counts)

    if rc.n_procs > 1:
        rc.comm.Barrier()

    with Checkpoint(cp_file) as cp:
        root = CheckpointPath(cp)
        assert torch.allclose(root.read("full_z"), full_z)
        assert torch.allclose(root.read("div_1d", division=div0, dim=0), local_1d)
        assert torch.allclose(
            root.relative("direct_1d").read("", division=div0, dim=0), local_1d
        )

        # Read 2D with smaller and larger `shape` along non-divided and padded dims:
        in_2d = root.read(
            "div_2d",
            division=(div_a, div_b),
            dim=(1, 2),
            shape=(1, div_a.n_tot, n_b_unpadded + 3),
        )
        assert in_2d.shape == (1, div_a.n_mine, b_valid)
        assert torch.allclose(in_2d, local_2d[:1, :, :b_valid])

        in_sz = root.read("by_sizes", sizes=counts, dim=-1)
        assert torch.allclose(in_sz, local_sz)
        assert torch.equal(root.read("int_empty", sizes=counts_int, dim=0), local_int)
        assert np.array(cp["div_2d"]).shape == (2, div_a.n_tot, n_b_unpadded)
