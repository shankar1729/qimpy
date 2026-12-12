from __future__ import annotations

import torch
import numpy as np

from . import Grid, FieldR
from qimpy import rc, log
from qimpy.mpi import DistributedSparseMatrix, TaskDivisionCustom
from qimpy.symmetries import Symmetries
from qimpy.lattice import Lattice


class Embedder:
    """Class for embedding fields in larger grids for truncated interactions."""

    grid_small: Grid  #: Smaller original grid
    grid_large: Grid  #: Larger grid to embed into
    expand_mat: DistributedSparseMatrix  #: Small -> large grid transformation matrix
    shrink_mat: DistributedSparseMatrix  #: Large -> small grid transformation matrix

    def __init__(self, grid_small: Grid) -> None:
        """Initialize embedding operator.

        Parameters
        ----------
        grid_small
            Original smaller grid before embedding
        """
        # Initialize larger embedding lattice and grid
        lattice_small = grid_small.lattice
        dim_scale = np.where(lattice_small.periodic, 1, 2)  # expand non-periodic
        lattice_large = Lattice(
            Rbasis=lattice_small.Rbasis * rc.from_np(dim_scale),
            periodic=lattice_small.periodic,
            compute_stress=lattice_small.compute_stress,
        )
        grid_large = Grid(
            lattice=lattice_large,
            symmetries=Symmetries(
                lattice=lattice_large,
                labeled_positions=grid_small.symmetries.labeled_positions,
                tolerance=grid_small.symmetries.tolerance,
            ),
            shape=tuple(dim_scale * grid_small.shape),
            group=grid_small.group,
        )
        self.grid_small = grid_small
        self.grid_large = grid_large

        # Report embedding center in various coordinate systems:
        shape_small = torch.tensor(grid_small.shape, device=rc.device)
        lattice_center = lattice_small.center
        r_center = lattice_small.Rbasis @ lattice_center
        iv_center = torch.round(lattice_center * shape_small).to(torch.int)
        log.info("Integer grid location selected as the embedding center:")
        log.info("\tGrid: {:6} {:6} {:6}".format(*iv_center.tolist()))
        log.info("\tLattice: {:6.3f} {:6.3f} {:6.3f}".format(*lattice_center.tolist()))
        log.info("\tCartesian: {:6.3f} {:6.3f} {:6.3f}".format(*r_center.tolist()))

        # Map each point in large grid (viewed in its WS cell) to small grid:
        iv_large = grid_large.get_mesh("R", mine=False).reshape(-1, 3)
        ws_large = lattice_large.wigner_seitz_cell
        shape_large = torch.tensor(grid_large.shape, device=rc.device)
        iv_large_ws = ws_large.wrap_mesh(iv_large, shape_large)
        iv_small = (iv_large_ws + iv_center) % shape_small  # include shift to center

        # Compute corresponding flattened indices:
        i_large = ravel_index(iv_large, shape_large)
        i_small = ravel_index(iv_small, shape_small)

        # Weight points smoothly based on smaller WS cell:
        ws_small = lattice_small.wigner_seitz_cell
        r = (iv_large_ws / shape_large) @ lattice_large.Rbasis.T
        weights = smooth_theta(ws_small.boundary_distance(r))  # 0 outside ws_small

        # Normalize weights to add up to 1 for each small grid point:
        weight_sum = torch.zeros(shape_small.prod(), device=rc.device)
        weight_sum.index_add_(0, i_small, weights)
        weights *= 1.0 / weight_sum[i_small]

        # Select only non-zero weights
        non_zero = torch.where(weights > 0.0)[0]
        weights = weights[non_zero]
        i_large = i_large[non_zero]
        i_small = i_small[non_zero]

        # Construct splits of both grids:
        n_small_mine = int(np.prod(grid_small.shapeR_mine))
        n_large_mine = int(np.prod(grid_large.shapeR_mine))
        split_small = TaskDivisionCustom(n_mine=n_small_mine, group=grid_small.group)
        split_large = TaskDivisionCustom(n_mine=n_large_mine, group=grid_large.group)

        self.expand_mat = DistributedSparseMatrix(
            i_large, i_small, weights, split_large, split_small, grid_small.group
        )
        self.shrink_mat = DistributedSparseMatrix(
            i_small, i_large, weights, split_small, split_large, grid_small.group
        )

    def expand(self, field_small: FieldR) -> FieldR:
        """Expand `field_small` to larger grid."""
        data_small = field_small.data.flatten(-3, -1).swapaxes(0, -1)
        data_large_flat = (self.expand_mat @ data_small).swapaxes(0, -1)
        data_large = data_large_flat.unflatten(-1, self.grid_large.shapeR_mine)
        return FieldR(self.grid_large, data=data_large)

    def shrink(self, field_large: FieldR) -> FieldR:
        """Shrink `field_large` to smaller grid."""
        data_large = field_large.data.flatten(-3, -1).swapaxes(0, -1)
        data_small_flat = (self.shrink_mat @ data_large).swapaxes(0, -1)
        data_small = data_small_flat.unflatten(-1, self.grid_small.shapeR_mine)
        return FieldR(self.grid_small, data=data_small)


def smooth_theta(x: torch.Tensor) -> torch.Tensor:
    return torch.where(
        x <= -1, 1.0, torch.where(x >= 1, 0.0, 0.25 * (2.0 - x * (3.0 - x**2)))
    )


def ravel_index(iv: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """Compute flattened index for `iv` with respect `to `shape`."""
    return iv[..., 2] + shape[2] * (iv[..., 1] + shape[1] * iv[..., 0])
