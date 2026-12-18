from typing import Sequence

import torch
import torch.distributed as dist
import numpy as np
import pytest

from qimpy import rc
from qimpy.io import CheckpointPath, log_config
from qimpy.mpi import all_gather_padded
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid, FieldR
from . import Minimize


class RandomFunction(Minimize[FieldR]):  # type: ignore
    """Random objective function to test minimization algorithms."""

    grid: Grid  #: Dummy grid for the fields below
    x: FieldR  #: State of test system
    x0: FieldR  #: True solution
    E0: float  #: True minimum energy
    M: Sequence[torch.Tensor]  #: Matrices defining even terms in energy
    K: torch.Tensor  #: Row slice of inverse-Hessian preconditioner owned by this rank

    def __init__(
        self,
        n_dim: int,
        method: str,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ):
        super().__init__(
            group=dist.group.WORLD,
            checkpoint_in=checkpoint_in,
            name="TestMinimize",
            n_iterations=200,
            energy_threshold=1e-9,
            extra_thresholds={"|grad|": 1e-8},
            n_consecutive=2,
            method=method,
        )
        lattice = Lattice(system=dict(name="Orthorhombic", a=10.0, b=1.0, c=1.0))
        symmetries = Symmetries(lattice=lattice)
        grid = Grid(
            lattice=lattice,
            symmetries=symmetries,
            shape=(n_dim, 1, 1),
            group=dist.group.WORLD,
        )
        self.grid = grid
        self.i0slice = slice(grid.split0.i_start, grid.split0.i_stop)
        x0 = torch.arange(
            self.i0slice.start,
            self.i0slice.stop,
            dtype=torch.float64,
            device=rc.device,
        )
        self.x0 = FieldR(grid, data=x0.view(grid.shapeR_mine))
        self.E0 = -5.0
        torch.random.manual_seed(0)
        self.x = self.x0 + 0.1 * self.random_direction()
        self.M = [torch.randn((n_dim, n_dim), device=rc.device) for _ in range(2)]

        # Preconditioner (inexact inverse), sliced by output rows for local multiply:
        Kreg = 0.1 * (self.M[0] ** 2).sum() * torch.eye(n_dim, device=rc.device)
        self.K = torch.linalg.inv(Kreg + self.M[0].T @ self.M[0])[self.i0slice]

    def step(self, direction: FieldR, step_size: float) -> None:
        self.x += step_size * direction

    def compute(self, state, energy_only):  # type: ignore
        grid = self.grid
        dx = all_gather_padded(
            (self.x - self.x0).data.flatten(), np.diff(grid.split0.n_prev), self.group
        )
        dx = dx.detach().requires_grad_(not energy_only)

        E = sum(((M @ dx) ** 2).mean() ** (i_M + 1) for i_M, M in enumerate(self.M))
        state.energy["E"] = self.E0 + E.detach() * grid.dV

        if not energy_only:
            E.backward()
            assert dx.grad is not None
            E_x_all = dx.grad
            E_x = E_x_all[self.i0slice].view(grid.shapeR_mine)
            K_E_x = (self.K @ E_x_all).view(grid.shapeR_mine)
            state.gradient = FieldR(grid, data=E_x)
            state.K_gradient = FieldR(grid, data=K_E_x)
            state.extra = state.gradient.vdot(state.K_gradient).sqrt()[None]

    def random_direction(self) -> FieldR:
        data = torch.randn(self.grid.shape, device=rc.device)
        return FieldR(self.grid, data=data[self.i0slice])


@pytest.mark.parametrize("n_dim, method", [(10, "cg"), (100, "cg"), (32, "l-bfgs")])
def test_minimize(n_dim: int, method: str):
    rf = RandomFunction(n_dim=n_dim, method=method)
    E = float(rf.minimize())
    assert abs(E - rf.E0) < (n_dim * rf.energy_threshold)


def main():
    """Manually run a test with full output"""
    log_config()
    rc.init()
    rf = RandomFunction(n_dim=100, method="cg")
    rf.finite_difference_test(rf.random_direction())
    rf.minimize()


if __name__ == "__main__":
    main()
