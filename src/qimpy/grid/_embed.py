from __future__ import annotations
from typing import TypeVar

import torch
import numpy as np

from . import Grid, FieldC, FieldR
from qimpy import rc, log
from qimpy.mpi import DistributedSparseMatrix, TaskDivisionCustom
from qimpy.symmetries import Symmetries
from qimpy.lattice import Lattice

FieldType = TypeVar("FieldType", FieldR, FieldC)


class Embedder:
    """Class for embedding fields in larger grids for truncated interactions."""

    grid_small: Grid  #: Smaller original grid
    grid_large: Grid  #: Larger grid to embed into
    scale: int  #: Integer expansion ratio along non-periodic axes
    dim_scale: np.ndarray  #: Per-axis expansion factors `(3,)`
    r_center: torch.Tensor  #: Cartesian embedding center on `grid_small`
    expand_mat: DistributedSparseMatrix  #: Small -> large grid transformation matrix
    shrink_mat: DistributedSparseMatrix  #: Large -> small grid transformation matrix

    def __init__(
        self,
        grid_small: Grid,
        *,
        scale: int = 2,
        verbose: bool = True,
        log_prefix: str = "",
    ) -> None:
        """Initialize embedding operator.

        Parameters
        ----------
        grid_small
            Original smaller grid before embedding
        scale
            Expansion factor (>= 2) along non-periodic directions
        """
        if scale < 2:
            raise ValueError(f"Embedder scale must be at least 2, got {scale}.")
        # Initialize larger embedding lattice and grid
        lattice_small = grid_small.lattice
        dim_scale = np.where(lattice_small.periodic, 1, int(scale))
        lattice_large = Lattice(
            Rbasis=lattice_small.Rbasis * rc.from_np(dim_scale),
            periodic=lattice_small.periodic,
            compute_stress=lattice_small.compute_stress,
            verbose=False,
        )
        scale_str = tuple(int(s) for s in dim_scale)
        if verbose:
            log.info(
                f"{log_prefix}Initializing embedded grid"
                f" (scale: {scale_str}, volume: {lattice_large.volume:g}):"
            )
        grid_large = Grid(
            lattice=lattice_large,
            symmetries=Symmetries(
                lattice=lattice_large, override="identity", verbose=False
            ),
            shape=tuple(int(s) for s in dim_scale * grid_small.shape),
            group=grid_small.group,
            verbose=verbose,
            log_prefix=f"{log_prefix}  ",
        )
        self.grid_small = grid_small
        self.grid_large = grid_large
        self.scale = int(scale)
        self.dim_scale = dim_scale

        # Report embedding center in various coordinate systems:
        shape_small = torch.tensor(grid_small.shape, device=rc.device)
        lattice_center = lattice_small.center
        iv_center = torch.round(lattice_center * shape_small).to(torch.int)
        r_center = lattice_small.Rbasis @ (iv_center / shape_small)
        self.r_center = r_center.detach()
        if verbose:
            iv_tup = tuple(iv_center.tolist())
            lat_tup = tuple(lattice_center.tolist())
            cart_tup = tuple(r_center.tolist())
            log.info(
                f"{log_prefix}  embedding center: grid {iv_tup}"
                f"  lattice ({lat_tup[0]:.3f}, {lat_tup[1]:.3f}, {lat_tup[2]:.3f})"
                f"  cartesian ({cart_tup[0]:.3f}, {cart_tup[1]:.3f}, {cart_tup[2]:.3f})"
            )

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

    def expand(self, field_small: FieldType) -> FieldType:
        """Expand `field_small` (`FieldR` or `FieldC`) to larger grid."""
        return self._apply_matrix(field_small, self.expand_mat, self.grid_large)

    def shrink(self, field_large: FieldType) -> FieldType:
        """Shrink `field_large` (`FieldR` or `FieldC`) to smaller grid."""
        return self._apply_matrix(field_large, self.shrink_mat, self.grid_small)

    @staticmethod
    def _apply_matrix(
        field_in: FieldType, mat: DistributedSparseMatrix, grid_out: Grid
    ) -> FieldType:
        data = field_in.data.flatten(-3, -1)
        if field_in.is_complex:
            data = torch.view_as_real(data).movedim(-2, 0)
            data_out = (mat @ data).movedim(0, -2).contiguous()
            data_out = torch.view_as_complex(data_out)
        else:
            data = data.movedim(-1, 0)
            data_out = (mat @ data).movedim(0, -1)
        return field_in.__class__(
            grid_out, data=data_out.unflatten(-1, grid_out.shapeR_mine)
        )


def smooth_theta(x: torch.Tensor) -> torch.Tensor:
    return torch.where(
        x <= -1, 1.0, torch.where(x >= 1, 0.0, 0.25 * (2.0 - x * (3.0 - x**2)))
    )


def ravel_index(iv: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """Compute flattened index for `iv` with respect `to `shape`."""
    return iv[..., 2] + shape[2] * (iv[..., 1] + shape[1] * iv[..., 0])
