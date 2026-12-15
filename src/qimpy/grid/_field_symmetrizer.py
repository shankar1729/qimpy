from __future__ import annotations
from functools import cached_property

import numpy as np
import torch

from qimpy import rc, log
from qimpy.profiler import stopwatch
from qimpy.mpi import TaskDivision, TaskDivisionCustom, DistributedSparseMatrix
from qimpy.math import cis
from . import Grid, FieldH


class FieldSymmetrizer:
    """Space group symmetrization of reciprocal-space :class:`FieldH`'s."""

    grid: Grid
    n_sym: int

    def __init__(self, grid: Grid) -> None:
        """Initialize symmetrization for fields on `grid`."""
        self.grid = grid
        self.n_sym = grid.symmetries.n_sym
        self._n_zxy_mine = int(np.prod(grid.shapeH_mine))
        if self.n_sym == 1:
            return

        shapeH = grid.shapeH
        rot = grid.symmetries.rot.round().to(torch.long)  # rotations (lattice coords)
        trans = grid.symmetries.trans

        # Linearize H-mesh in (z, x, y) order so grid.split2H owns contiguous slices:
        stride_zxy = torch.tensor(
            [shapeH[1], 1, shapeH[0] * shapeH[1]], dtype=torch.long, device=rc.device
        )
        shapeR = torch.tensor(grid.shape, dtype=torch.long, device=rc.device)

        def get_index(iH: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Unique index in half-reciprocal space in (z, x, y) order.
            Also returns whether conjugation was required."""
            iH_wrapped = iH % shapeR
            is_conj = iH_wrapped[..., 2] >= shapeH[2]  # in redundant half
            iH_wrapped[is_conj] = (-iH_wrapped[is_conj]) % shapeR
            return _bmm(iH_wrapped, stride_zxy), is_conj

        # Find symmetry-reduced set:
        iH = grid.get_mesh("H", mine=False).movedim(2, 0).reshape(-1, 3)
        self._n_grid = iH.shape[0]
        min_equiv_index = get_index(iH)[0]  # lowest equivalent index
        for rot_i in rot:
            # iH transforms by rot.T, so no transpose on right-multiply:
            index, is_conj = get_index(_bmm(iH, rot_i))
            min_equiv_index = torch.where(
                is_conj,
                min_equiv_index,  # should be reachable without conj
                torch.minimum(min_equiv_index, index),
            )
        iH_reduced = iH[min_equiv_index.unique()]
        self._n_orbits = iH_reduced.shape[0]

        # Set up indices and multiplicities of each point in reduced set:
        self._index, is_conj = get_index(_bmm(iH_reduced, rot).transpose(0, 1))
        multiplicity = torch.bincount(self._index.flatten(), minlength=self._n_grid)
        self._inv_multiplicity = (1.0 / self.n_sym) / multiplicity

        # Combine translation phase and conjugation into a 2 x 2 real matrix:
        phase = cis((-2 * np.pi) * (iH_reduced[:, None] * trans).sum(dim=-1))
        phase_conj = (
            phase.real[..., None, None] * torch.eye(2, device=rc.device)[None, None]
        )
        phase_conj[..., 0, 1] = phase.imag
        phase_conj[..., 1, 0] = -phase.imag
        phase_conj[:, :, 1][is_conj] *= -1
        self._phase_conj = phase_conj

        self._scalar_operators = self._build_operators(phase_conj.transpose(-2, -1))
        log.info(f"Initialized field symmetrization in {self._n_orbits} orbits")

    def _build_operators(
        self, blocks: torch.Tensor
    ) -> tuple[DistributedSparseMatrix, DistributedSparseMatrix]:
        """Build gather (grid -> orbits) and scatter (orbits -> grid) sparse ops.
        Here `blocks` has shape `(n_orbits, n_sym, d, d)` and gives the real
        linear transformation matrix per symmetry mapping each grid point in
        `self._index` into its orbit representative (`d = 2 * n_vec`)."""
        d = blocks.shape[-1]
        assert blocks.shape == (self._n_orbits, self.n_sym, d, d)

        # Combine equivalent symmetry hits within each (orbit, grid) pair:
        orbit_index = (
            torch.arange(self._n_orbits, device=rc.device)[:, None]
            .expand(self._n_orbits, self.n_sym)
            .flatten()
        )
        grid_index = self._index.flatten()
        coo = torch.sparse_coo_tensor(
            torch.stack((orbit_index, grid_index)),
            blocks.reshape(-1, d, d),
            size=(self._n_orbits, self._n_grid, d, d),
        ).coalesce()
        orbit_unique, grid_unique = coo.indices()
        values = coo.values()

        # Expand non-zero matrix blocks to scalar COO entries:
        nz_block, row_local, col_local = torch.where(values.abs() > 1e-14)
        rows_orbit = d * orbit_unique[nz_block] + row_local
        cols_grid = d * grid_unique[nz_block] + col_local
        values_gather = values[nz_block, row_local, col_local]
        values_scatter = values_gather * self._inv_multiplicity[grid_unique[nz_block]]

        # Create distributed sparse gather and scatter matrices:
        grid = self.grid
        split_orbit = TaskDivision(
            n_tot=self._n_orbits, n_procs=grid.n_procs, i_proc=grid.i_proc
        )
        split_orbit_block = TaskDivisionCustom(
            n_mine=d * split_orbit.n_mine, group=grid.group
        )
        split_grid_block = TaskDivisionCustom(
            n_mine=d * self._n_zxy_mine, group=grid.group
        )
        gather = DistributedSparseMatrix(
            rows_orbit,
            cols_grid,
            values_gather,
            split_orbit_block,
            split_grid_block,
            grid.group,
        )
        scatter = DistributedSparseMatrix(
            cols_grid,
            rows_orbit,
            values_scatter,
            split_grid_block,
            split_orbit_block,
            grid.group,
        )
        return gather, scatter

    @cached_property
    def _spin_operators(
        self,
    ) -> tuple[DistributedSparseMatrix, DistributedSparseMatrix]:
        """Distributed sparse matrices for vector-spin fields (built on demand)."""
        sym = self.grid.symmetries
        rot_spin = sym.rot_cart * torch.linalg.det(sym.rot).view(-1, 1, 1)
        phase_conj_T = self._phase_conj.transpose(-2, -1)
        blocks = (
            rot_spin[None, :, :, None, :, None] * phase_conj_T[:, :, None, :, None, :]
        ).reshape(self._n_orbits, self.n_sym, 6, 6)
        return self._build_operators(blocks)

    def _apply(
        self,
        data: torch.Tensor,
        operators: tuple[DistributedSparseMatrix, DistributedSparseMatrix],
    ) -> None:
        """Apply `(gather, scatter)` in-place on `data` (`*batch, n_vec, Nx, Ny, NzH`)."""
        Nx, Ny, NzH_mine = self.grid.shapeH_mine
        n_vec = data.shape[-4]
        n_batch = int(np.prod(data.shape[:-4]))
        if not n_batch:
            return
        if self._n_zxy_mine:
            x = (
                torch.view_as_real(data.reshape(n_batch, n_vec, Nx, Ny, NzH_mine))
                .permute(4, 2, 3, 1, 5, 0)
                .reshape(2 * n_vec * self._n_zxy_mine, n_batch)
            )
        else:
            x = torch.empty((0, n_batch), dtype=torch.double, device=data.device)
        gather, scatter = operators
        x_sym = scatter @ (gather @ x)
        if not self._n_zxy_mine:
            return
        out_real = x_sym.reshape(NzH_mine, Nx, Ny, n_vec, 2, n_batch).permute(
            5, 3, 1, 2, 0, 4
        )
        out = torch.complex(out_real[..., 0], out_real[..., 1])
        data.copy_(out.reshape(data.shape))

    @stopwatch(name="FieldH.symmetrize")
    def __call__(self, v: FieldH, spin_vector: bool = False) -> None:
        """Symmetrize field `v` in-place.
        If `spin_vector` is True, expect 4 spin components `[n, Mx, My, Mz]` along
        the leading spin dimension (`shape[-4] == 4`) and rotate `(Mx, My, Mz)`
        as a Cartesian pseudovector."""
        assert v.grid == self.grid
        if spin_vector:
            assert (len(v.data.shape) >= 4) and (v.data.shape[-4] == 4)
        if self.n_sym == 1:
            return
        if spin_vector:
            self._apply(v.data[..., :1, :, :, :], self._scalar_operators)
            self._apply(v.data[..., 1:, :, :, :], self._spin_operators)
        else:
            self._apply(v.data[..., None, :, :, :], self._scalar_operators)


def _bmm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Batch matrix multiply / dot product for integer tensors.
    These operations are typically not supported for integers on accelerators."""
    if len(B.shape) >= 2:  # matrix multiply
        return (A[..., None] * B[..., None, :, :]).sum(dim=-2)
    else:  # len(B.shape) == 1:  # dot product
        return (A * B).sum(dim=-1)
