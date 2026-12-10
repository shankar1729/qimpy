"""MPI communication utilities."""

# List exported symbols for doc generation
__all__ = (
    "ProcessGrid",
    "get_process_grid",
    "all_gather_padded",
    "all_gather_scalars",
    "all_reduce_scalars",
    "TaskDivision",
    "TaskDivisionCustom",
    "get_block_slices",
    "Waitable",
    "Waitless",
    "globalreduce",
    "DistributedSparseMatrix",
)

from ._process_grid import ProcessGrid, get_process_grid
from ._wrappers import all_gather_padded, all_gather_scalars, all_reduce_scalars
from ._taskdivision import TaskDivision, TaskDivisionCustom, get_block_slices
from ._waitable import Waitable, Waitless
from . import globalreduce
from ._sparse import DistributedSparseMatrix
