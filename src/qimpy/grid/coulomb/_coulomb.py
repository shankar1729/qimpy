from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import torch

from qimpy import log, rc, TreeNode
from qimpy.io import CheckpointPath, InvalidInputException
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
    embed_scale: int  #: Grid expansion ratio along non-periodic axes when embedded
    analytic: bool  #: Whether to use an analytic or a numerical truncation scheme
    radius: float  #: Radius for analytical truncation (use in-radius if zero)
    fluid_mode: bool  #: Use periodic kernel on embedded cell when fluid is enabled
    ion_width: float  #: Ion-charge gaussian width for embedding and solvation
    embedder: Embedder | None  #: Optional embedding to larger grid for truncation
    kernel: Kernel  #: Coulomb kernel on `grid`
    kernel_fluid: Kernel  #: Unwrapped kernel on fluid grid (`grid_large` if embedded)
    ewald: Ewald  #: Ewald sum

    def __init__(
        self,
        *,
        grid: Grid,
        n_ions: int = 1,
        embed: bool | None = None,
        embed_scale: int = 2,
        analytic: bool = False,
        radius: float = 0.0,
        initialize: bool = True,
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
            Defaults to `True` when a fluid model is active in a non-periodic
            geometry, and `False` otherwise.
        embed_scale
            :yaml:`Expansion factor along non-periodic axes when embedded.`
            Must be at least 2; values > 2 can be used to span multiple Debye
            screening lengths in fluid calculations.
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
        if int(embed_scale) < 2:
            raise InvalidInputException(
                f"embed_scale must be at least 2, got {embed_scale}."
            )
        self.embed_scale = int(embed_scale)
        self._embed_arg = embed
        self.fluid_mode = False
        self.embed = bool(embed)
        self.analytic = analytic
        self.radius = radius
        if initialize:
            self.initialize_kernels()

    def initialize_kernels(self, fluid_mode: bool = False) -> None:
        """Resolve embedding mode and initialize Coulomb/Ewald kernels."""
        first_init = not hasattr(self, "kernel")
        next_fluid_mode = bool(fluid_mode)
        if (not first_init) and (self.fluid_mode == next_fluid_mode):
            return
        if first_init:
            log.info("\n--- Initializing Coulomb ---")
        else:
            log.info("\nUpdating Coulomb for Fluid:")
        n_periodic = sum(1 for x in self.grid.lattice.periodic if x)
        if next_fluid_mode and (n_periodic < 3):
            if self._embed_arg is None:
                log.info(
                    "  Auto-enabling Coulomb embedding for non-periodic fluid calculation"
                    f" (periodic kernel with embed_scale={self.embed_scale})."
                )
                self.embed = True
            elif not self._embed_arg:
                raise InvalidInputException(
                    "Fluids in non-periodic geometries require Coulomb embedding "
                    "(embed=True)."
                )
            else:
                self.embed = True
        else:
            self.embed = bool(self._embed_arg)
        self.fluid_mode = next_fluid_mode
        self.update_lattice_dependent(verbose=True)

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["embed"] = self.embed
        attrs["embed_scale"] = self.embed_scale
        attrs["analytic"] = self.analytic
        attrs["radius"] = self.radius

    def update_lattice_dependent(self, *, verbose: bool = False) -> None:
        """Update all members due to change of lattice vectors."""
        # Determine ionic width from maximum grid spacing
        grid = self.grid
        lattice = grid.lattice
        if not hasattr(self, "ion_width"):
            h_max = (
                (lattice.Rbasis.norm(dim=0).to(rc.cpu) / torch.tensor(grid.shape))
                .max()
                .item()
            )
            self.ion_width = 2.2 * h_max  # Best balance from test_nyquist()
            if verbose and (self.embed or self.fluid_mode):
                log.info(f"  Ionic width for embedding / fluids: {self.ion_width:f}")

        # Initialize embedder, if required:
        i_periodic = [i for (i, x) in enumerate(lattice.periodic) if x]
        n_periodic = len(i_periodic)
        if self.embed and (n_periodic < 3):  # embedding is identity for 3D-periodic
            self.embedder = Embedder(
                self.grid, scale=self.embed_scale, verbose=verbose, log_prefix="  "
            )
            grid_kernel = self.embedder.grid_large  # grid used by actual kernel
        else:
            self.embedder = None
            grid_kernel = self.grid

        # For simplicity, just recreate kernel and ewald with new lattice:
        if (n_periodic == 3) or (self.embedder is not None and self.fluid_mode):
            kernel_periodic = KernelPeriodic(
                grid_kernel, self.ion_width, verbose=verbose
            )
            ewald_periodic = EwaldPeriodic(
                grid_kernel.lattice, self.n_ions, verbose=verbose
            )
            self.kernel = kernel_periodic
            self.ewald = (
                ewald_periodic
                if (self.embedder is None)
                else EwaldEmbed(self.embedder, ewald_periodic)
            )
        elif n_periodic == 2:
            i_dir = 3 - sum(i_periodic)  # only truncated direction
            self.kernel = KernelSlab(grid_kernel, i_dir, verbose=verbose)
            self.ewald = EwaldSlab(lattice, i_dir, verbose=verbose)
        elif n_periodic == 1:
            i_dir = i_periodic[0]  # only periodic direction
            kernel: KernelCylindrical | KernelWire = (
                KernelCylindrical(grid_kernel, i_dir, self.radius, verbose=verbose)
                if self.analytic
                else KernelWire(grid_kernel, i_dir, verbose=verbose)
            )
            self.kernel = kernel
            self.ewald = EwaldWire(lattice, i_dir, kernel.rho0, verbose=verbose)
        else:
            self.kernel = (
                KernelSpherical(grid_kernel, self.radius, verbose=verbose)
                if self.analytic
                else KernelIsolated(grid_kernel, verbose=verbose)
            )
            self.ewald = EwaldIsolated(lattice, verbose=verbose)

        # Keep unwrapped kernel for embedded fluid solver and wrap DFT kernel:
        self.kernel_fluid = self.kernel
        if self.embedder is not None:
            self.kernel = KernelEmbed(self.embedder, self.kernel)


@dataclass
class KernelEmbed:
    """Wrap embedding logic as a kernel."""

    embedder: Embedder
    kernel: Kernel
    G0_correction: float = field(init=False)

    def __post_init__(self) -> None:
        volume_scale = (
            self.embedder.grid_small.lattice.volume
            / self.embedder.grid_large.lattice.volume
        )
        self.G0_correction = self.kernel.G0_correction * volume_scale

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


@dataclass
class EwaldEmbed:
    """Wrap Ewald sum on the expanded embedding lattice."""

    embedder: Embedder
    ewald: EwaldPeriodic

    def __call__(self, positions: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        lattice_small = self.embedder.grid_small.lattice
        lattice_large = self.embedder.grid_large.lattice
        dim_scale = torch.tensor(
            self.embedder.dim_scale, dtype=positions.dtype, device=positions.device
        )

        # Wrap coordinates around embedding center into small WS cell, then rescale:
        r_rel = positions.detach() @ lattice_small.Rbasis.T - self.embedder.r_center
        r_ws = lattice_small.wigner_seitz_cell.wrap(r_rel)
        pos_large = (r_ws @ lattice_small.invRbasisT) / dim_scale
        if positions.requires_grad:
            pos_large.requires_grad_(True)
            pos_large.grad = torch.zeros_like(pos_large)
        if lattice_small.requires_grad:
            lattice_large.requires_grad_(True, clear=True)

        energy = self.ewald(pos_large, Z)
        if positions.requires_grad:
            assert (positions.grad is not None) and (pos_large.grad is not None)
            positions.grad += pos_large.grad / dim_scale
        if lattice_small.requires_grad:
            assert (lattice_small.grad is not None) and (lattice_large.grad is not None)
            lattice_small.grad += lattice_large.grad
        return energy
