import pytest
import torch

from qimpy import rc
from . import TaskDivision, ProcessGrid, DistributedSparseMatrix


@pytest.mark.parametrize(
    "n_rows, n_cols, n_non_zero, n_batch",
    [(40, 32, 53, ()), (28, 19, 11, (5,)), (15, 37, 67, (3, 4))],
    ids=["40x32", "28x19-(5)", "15x37-(3,4)"],
)
def test_sparse(
    n_rows: int, n_cols: int, n_non_zero: int, n_batch: tuple[int, ...]
) -> None:
    # Construct copied and distributed version of same random sparse matrix:
    torch.manual_seed(0)
    process_grid = ProcessGrid("r", (-1,))
    rows = torch.randint(n_rows, size=(n_non_zero,), device=rc.device)
    cols = torch.randint(n_cols, size=(n_non_zero,), device=rc.device)
    values = torch.randn(n_non_zero, device=rc.device)
    row_split = TaskDivision(n_tot=n_rows, n_procs=rc.n_procs, i_proc=rc.i_proc)
    col_split = TaskDivision(n_tot=n_cols, n_procs=rc.n_procs, i_proc=rc.i_proc)
    group = process_grid.get_group("r") if rc.n_procs > 1 else None
    dsm = DistributedSparseMatrix(rows, cols, values, row_split, col_split, group)
    sm = torch.sparse_coo_tensor(torch.stack((rows, cols)), values, (n_rows, n_cols))

    # Test local and distributed multiplication against each other:
    v = torch.randn(n_cols, *n_batch, device=rc.device)
    if n_batch:
        out_ref = (sm @ v.flatten(1, -1)).unflatten(1, n_batch)[row_split.mine]
    else:
        out_ref = (sm @ v)[row_split.mine]
    out = dsm @ v[col_split.mine]
    assert torch.allclose(out, out_ref)
