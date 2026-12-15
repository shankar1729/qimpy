from __future__ import annotations
from typing import Protocol
from dataclasses import dataclass, field

import torch

from qimpy import log, rc, TreeNode
from qimpy.io import CheckpointPath, CheckpointContext
from qimpy.grid import Grid, FieldH, Embedder
from ._periodic import KernelPeriodic, EwaldPeriodic
from ._slab import KernelSlab, EwaldSlab
from ._wire import KernelCylindrical, KernelWire, EwaldWire
from ._isolated import KernelSpherical, KernelIsolated, EwaldIsolated


class Kernel(Protocol):
    """Specification for Coulomb kernel."""

    G0_correction: float  #: G=0 correction to kernel for ion width

    def __call__(self, rho: FieldH) -> FieldH:
        """Apply coulomb operator on charge density `rho`."""

    def stress(self, rho1: FieldH, rho2: FieldH) -> torch.Tensor:
        """
        Return stress due to Coulomb interaction between `rho1` and `rho2`.
        The result has dimensions of energy, appropriate for adding to `lattice.grad`.
        """


class Ewald(Protocol):
    """Specification for Ewald sum."""

    def __call__(self, positions: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        """Compute Ewald energy, and optionally accumulate gradients.
        Each gradient contribution is accumulated to a `grad` attribute,
        only if the corresponding `requires_grad` is enabled.
        Force contributions are collected in `positions.grad`.
        Stress contributions are collected in `self.grid.lattice.grad`.

        Parameters
        ----------
        positions
            Positions (fractional coordinates) of point charges
        Z
            Charges of each point charge
        """


class Coulomb(TreeNode):
    """Coulomb interactions between fields and point charges."""

    grid: Grid  #: Grid associated with fields for coulomb interaction
    embed: bool  #: Whether to embed the Coulomb interaction
    analytic: bool  #: Whether to use an analytic or a numerical truncation scheme
    radius: float  #: Radius for analytical truncation (use in-radius if zero)
    ion_width: float  #: Ion-charge gaussian width for embedding and solvation
    embedder: Embedder | None  #: Optional embedding to larger grid for truncation
    kernel: Kernel  #: Coulomb kernel
    ewald: Ewald  #: Ewald sum

    def __init__(
        self,
        *,
        grid: Grid,
        n_ions: int = 1,
        embed: bool = False,
        analytic: bool = False,
        radius: float = 0.0,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize coulomb interactions.

        Parameters
        ----------
        grid
            Fields for coulomb interaction will be on this grid.
        n_ions
            Number of point charges to optimize Ewald sums for.
        embed
            :yaml:`Whether to embed the Coulomb interaction.`
        analytic
            :yaml:`Whether to use an analytic or a numerical truncation scheme.`
            This only matters when 0 or 1 directions are periodic:
            selecting spherical or cylindrical truncation when True,
            and the numerical Wigner-Seitz kernel otherwise (default).
        radius
            :yaml:`Length-scale for analytic truncation scheme.`
            If zero (default), use the in-radius of the Wigner-Seitz cell
            along the truncated directions.
        """
        super().__init__()
        self.grid = grid
        self.n_ions = n_ions
        self.embed = embed
        self.analytic = analytic
        self.radius = radius
        self.update_lattice_dependent()

    def _save_checkpoint(
        self, cp_path: CheckpointPath, context: CheckpointContext
    ) -> list[str]:
        attrs = cp_path.attrs
        attrs["embed"] = self.embed
        attrs["analytic"] = self.analytic
        attrs["radius"] = self.radius
        return list(attrs.keys())

    def update_lattice_dependent(self) -> None:
        """Update all members due to change of lattice vectors."""
        # Determine ionic width from maximum grid spacing
        grid = self.grid
        lattice = grid.lattice
        h_max = (
            (lattice.Rbasis.norm(dim=0).to(rc.cpu) / torch.tensor(grid.shape))
            .max()
            .item()
        )
        self.ion_width = 2.2 * h_max  # Best balance from test_nyquist()
        log.info(f"Ionic width for embedding / fluids: {self.ion_width:f}")

        # Initialize embedder, if required:
        i_periodic = [i for (i, x) in enumerate(lattice.periodic) if x]
        n_periodic = len(i_periodic)
        if self.embed and (n_periodic < 3):  # embedding is identity for 3D-periodic
            self.embedder = Embedder(self.grid)
            grid_kernel = self.embedder.grid_large  # grid used by actual kernel
        else:
            self.embedder = None
            grid_kernel = self.grid

        # For simplicity, just recreate kernel and ewald with new lattice
        if n_periodic == 3:
            self.kernel = KernelPeriodic(grid_kernel, self.ion_width)
            self.ewald = EwaldPeriodic(lattice, self.n_ions)
        elif n_periodic == 2:
            i_dir = 3 - sum(i_periodic)  # only truncated direction
            self.kernel = KernelSlab(grid_kernel, i_dir)
            self.ewald = EwaldSlab(lattice, i_dir)
        elif n_periodic == 1:
            i_dir = i_periodic[0]  # only periodic direction
            kernel: KernelCylindrical | KernelWire = (
                KernelCylindrical(grid_kernel, i_dir, self.radius)
                if self.analytic
                else KernelWire(grid_kernel, i_dir)
            )
            self.kernel = kernel
            self.ewald = EwaldWire(lattice, i_dir, kernel.rho0)
        else:
            self.kernel = (
                KernelSpherical(grid_kernel, self.radius)
                if self.analytic
                else KernelIsolated(grid_kernel)
            )
            self.ewald = EwaldIsolated(lattice)

        # Set embedding wrapper as the actual kernel if needed:
        if self.embedder is not None:
            self.kernel = KernelEmbed(self.embedder, self.kernel)


@dataclass
class KernelEmbed:
    """Wrap embedding logic as a kernel."""

    embedder: Embedder
    kernel: Kernel
    G0_correction: float = field(init=False)

    def __post_init__(self) -> None:
        self.G0_correction = self.kernel.G0_correction

    def __call__(self, rho: FieldH) -> FieldH:
        """Apply coulomb operator on charge density `rho`."""
        rho_expanded = ~self.embedder.expand(~rho)
        phi_expanded = self.kernel(rho_expanded)
        return ~self.embedder.shrink(~phi_expanded)

    def stress(self, rho1: FieldH, rho2: FieldH) -> torch.Tensor:
        """Return stress due to Coulomb interaction between `rho1` and `rho2`."""
        rho1_expanded = ~self.embedder.expand(~rho1)
        rho2_expanded = ~self.embedder.expand(~rho2)
        return self.kernel.stress(rho1_expanded, rho2_expanded)
