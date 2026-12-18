from __future__ import annotations
from typing import Sequence

import pytest
import torch

from qimpy import rc, log
from qimpy.io import log_config
from . import WignerSeitz


def get_test_lattices() -> Sequence[tuple[torch.Tensor, int, int, int]]:
    """Generate test lattices with known Wigner-Seitz face, edge and vertex counts"""
    return [
        (5.9 * torch.eye(3), 6, 12, 8),
        (3.8 * torch.tensor([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), 12, 24, 14),
        (4.7 * torch.tensor([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]), 14, 36, 24),
        (3.0 * torch.tensor([[1, -0, 1], [1, -10, 0], [0, 1, 1]]), 8, 18, 12),
    ]


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    "v_basis, n_faces, n_edges, n_vertices",
    get_test_lattices(),
    ids=["sc", "fcc", "bcc", "triclinic"],
)
def test_wigner_seitz(
    v_basis: torch.Tensor, n_faces: int, n_edges: int, n_vertices: int
) -> None:
    ws, r_reduced, r_tol = make_wigner_seitz(v_basis)
    assert len(ws.faces) == n_faces
    assert len(ws.edges) == n_edges
    assert len(ws.vertices) == n_vertices
    assert torch.all(ws.boundary_distance(r_reduced) < r_tol)
    assert ws.circum_radius() >= ws.in_radius()
    if torch.allclose(v_basis, 5.9 * torch.eye(3)):
        assert abs(ws.in_radius(2) - 2.95) < 1e-12
        assert abs(ws.circum_radius(2) - 2.95 * (2**0.5)) < 1e-12


def make_wigner_seitz(v_basis: torch.Tensor) -> tuple[WignerSeitz, torch.Tensor, float]:
    """Return Wigner-Seitz cell and points that should be within it."""
    ws = WignerSeitz(v_basis)

    # Reduce random points:
    TOL = 1.0e-8
    radius = ws.vertices.norm(dim=-1).max().item()  # outer radius of WS cell
    r = radius * torch.randn(1000, 3, device=v_basis.device)
    r_reduced = ws.wrap(r, tol=TOL)
    return ws, r_reduced, radius * TOL


def main():
    log_config()
    rc.init()
    assert rc.n_procs == 1  # No MPI needed/supported for these tests

    import matplotlib.pyplot as plt

    for v_basis, n_faces, n_edges, n_vertices in get_test_lattices():
        ws, r, _ = make_wigner_seitz(v_basis)
        log.info(
            f"Created Wigner-Seitz cell with {len(ws.faces)} faces, {len(ws.edges)}"
            f" edges and {len(ws.vertices)} vertices. (Expected {n_faces} faces,"
            f" {n_edges} edges and {n_vertices} vertices.)"
        )

        # Plot
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        ax.set_aspect("equal")
        ws.plot_boundary(ax)
        ax.scatter(*rc.to_np(r).T)
    plt.show()


if __name__ == "__main__":
    main()
