import matplotlib.pyplot as plt
import numpy as np
import torch

from qimpy import rc
from qimpy.io import log_config
from qimpy.mpi import get_process_grid
from qimpy.lattice import Lattice
from qimpy.symmetries import Symmetries
from . import Grid, FieldR, Embedder


def check_embed(grid: Grid) -> None:
    """Check Coulomb embedding procedure on test system"""
    lattice_center = grid.lattice.center
    embedder = Embedder(grid)
    # Create fake data
    r = get_r(grid, torch.eye(3, device=rc.device), space="R")  # In mesh coords
    sigma_r = 0.005
    blob = torch.exp(-torch.sum((r - lattice_center) ** 2, dim=-1) / (2 * sigma_r))
    blob /= np.sqrt(2 * np.pi * sigma_r**2)
    field1 = FieldR(grid, data=blob)
    field2 = embedder.expand(field1)
    field3 = embedder.shrink(field2)
    if rc.is_head:
        fig, axs = plt.subplots(1, 3)
        im = []
        im.append(show(axs[0], field1.data.sum(dim=0), "Original data"))
        im.append(show(axs[1], field2.data.sum(dim=0), "Embedded data"))
        im.append(show(axs[2], field3.data.sum(dim=0), "Embedded->Original data"))
        for _im in im:
            fig.colorbar(_im, orientation="horizontal")
        plt.show()
        err = torch.abs(field1.data - field3.data)
        perr = torch.abs(field1.data - field3.data) / field1.data
        print("max abs|% error:", err.max(), perr.max())


def get_r(grid, R, space="R"):
    mesh = grid.get_mesh(space, mine=True)
    diagSinv = torch.diag(1 / torch.tensor(mesh.shape[0:3], device=rc.device))
    M = mesh.to(torch.double)
    return M @ diagSinv @ R.T


def show(ax, data, title=None):
    if title:
        ax.set_title(title)
    return ax.imshow(rc.to_np(data), origin="lower")


def main():
    log_config()
    rc.init()

    process_grid = get_process_grid("r", None)
    shape = (24, 24, 126)
    lattice = Lattice(
        system=dict(name="tetragonal", a=3.3, c=15.1),
        periodic=(True, True, False),
        center=(0.75, 0.75, 0.75),
    )
    grid = Grid(
        lattice=lattice,
        symmetries=Symmetries(lattice=lattice, override="identity"),
        shape=shape,
        group=process_grid.get_group("r"),
    )
    check_embed(grid)


if __name__ == "__main__":
    main()
