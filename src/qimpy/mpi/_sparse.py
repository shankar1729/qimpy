import torch
import torch.distributed as dist

from qimpy.mpi import TaskDivision


class DistributedSparseMatrix:
    """Sparse matrix distributed over both dimensions.

    Supports self @ tensor multiplication (contracting first axis of tensor),
    which includes matrix-vector, matrix-matrix and tensordot(..., dims=1) patterns.
    The first axis of tensor is split at both input and output.
    """

    split_rows: TaskDivision  #: Division of row indices across `group`
    split_cols: TaskDivision  #: Division of column indices across `group`
    group: dist.ProcessGroup | None  #: Process group for splitting matrix and operands

    def __init__(
        self,
        rows: torch.Tensor,
        cols: torch.Tensor,
        values: torch.Tensor,
        split_rows: TaskDivision,
        split_cols: TaskDivision,
        group: dist.ProcessGroup | None,
    ) -> None:
        """
        Initialize distributed sparse matrix from global sparse matrix available on
        all processes.

        Parameters
        ----------
        rows
            Global row indices
        cols
            Global column indices
        values
            Global non-zero values
        split_rows
            Division of row indices across `group`
        split_cols
            Division of column indices across `group`
        group
            Process group over which matrix and its operands should be split
        """
        n_procs = 1 if group is None else group.size()
        i_proc = 0 if group is None else group.rank()
        assert n_procs == split_rows.n_procs == split_cols.n_procs
        assert i_proc == split_rows.i_proc == split_cols.i_proc
        self.split_rows = split_rows
        self.split_cols = split_cols
        self.group = group

        # Determine columns needed on each process:
        cols_needed = []
        for j_proc in range(n_procs):
            row_start = split_rows.n_prev[j_proc]
            row_stop = split_rows.n_prev[j_proc + 1]
            row_belongs = (row_start <= rows) & (rows < row_stop)
            cols_needed_j, inv_j = torch.unique(cols[row_belongs], return_inverse=True)
            cols_needed.append(cols_needed_j)
            if j_proc == i_proc:
                # Construct local sparse matrix:
                rows_mine = rows[row_belongs] - split_rows.i_start
                cols_mine = inv_j
                values_mine = values[row_belongs]
                self._mat = torch.sparse_coo_tensor(
                    torch.stack((rows_mine, cols_mine)),
                    values_mine,
                    size=(split_rows.n_mine, len(cols_needed_j)),
                ).to_sparse_csr()

        # Plan communications:
        recv_counts: list[int] = []
        send: list[torch.Tensor] = []
        for j_proc, cols_needed_j in enumerate(cols_needed):
            # Receive cols_needed in order from each owning process:
            n_recv = split_cols.belongs(j_proc, cols_needed[i_proc]).count_nonzero()
            recv_counts.append(n_recv.item())
            # Send cols_needed[j] owned by current process:
            send_indices = cols_needed_j[split_cols.belongs(i_proc, cols_needed_j)]
            send.append(send_indices - split_cols.i_start)  # local indices to send
        self._recv_counts = recv_counts
        self._send_counts = [len(idx) for idx in send]
        self._send_index = torch.cat(send)

    def __matmul__(self, other: torch.Tensor) -> torch.Tensor:
        assert self.split_cols.n_mine == other.shape[0]

        # Communicate needed columns:
        recv_shape = (self._mat.shape[1],)
        if len(other.shape) > 1:
            recv_shape = (*recv_shape, other.shape[1:].numel())
        if (group := self.group) is None:
            recv_buf = other[self._send_index].reshape(recv_shape)
        else:
            recv_buf = torch.empty(recv_shape, dtype=other.dtype, device=other.device)
            send_buf = other[self._send_index].contiguous()
            dist.all_to_all_single(
                recv_buf, send_buf, self._recv_counts, self._send_counts, group=group
            )

        # Local matrix multuplication:
        result = self._mat @ recv_buf
        return result.unflatten(1, other.shape[1:]) if len(other.shape) > 1 else result
