"""Spatial cavity masking utilities for fluid models."""

from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import torch

from qimpy import TreeNode, log
from qimpy.io import CheckpointPath
from qimpy.grid import Embedder, FieldR, Grid


class Mask(Protocol):
    """Protocol for spatial cavity masks applied to fluid shape functions."""

    def get_masks(
        self, grid: Grid, embedder: Embedder | None = None
    ) -> tuple[FieldR | None, FieldR | None]:
        """Return `(mask_diel, mask_ion)` on `grid` with values in `[0, 1]`.
        A `None` entry leaves the corresponding cavity shape unmasked; if
        `mask_diel` is provided and `mask_ion` is `None`, callers inherit
        `mask_diel` for the ionic cavity by default."""
        ...


class SlabMask(TreeNode):
    """Smooth slab exclusion mask along a lattice vector direction.

    Sets the fluid cavity shape cleanly toward 0 inside `[start, stop]`
    (handling periodic wraparound when `start > stop`) and 1 outside, using a
    smooth complementary error function interface of width `sigma`.
    """

    axis: int  #: Lattice axis index (0, 1, or 2) along which to mask
    start: float | None  #: Fractional start coordinate of excluded slab
    stop: float | None  #: Fractional stop coordinate of excluded slab
    start_ion: float | None  #: Fractional start coordinate for ionic mask
    stop_ion: float | None  #: Fractional stop coordinate for ionic mask
    sigma: float  #: Smoothness width in Bohrs

    _cache: _SlabMaskCache | None

    def __init__(
        self,
        *,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        axis: int = 2,
        start: float | None = None,
        stop: float | None = None,
        start_ion: float | None = None,
        stop_ion: float | None = None,
        sigma: float = 0.5,
    ) -> None:
        """Initialize a smooth slab cavity mask.

        Parameters
        ----------
        axis
            :yaml:`Lattice vector index (0, 1, or 2) along which to apply the slab mask.`
        start
            :yaml:`Fractional start coordinate of the excluded region along axis.`
        stop
            :yaml:`Fractional stop coordinate of the excluded region along axis.`
        start_ion
            :yaml:`Optional separate fractional start coordinate for ionic cavity mask.`
        stop_ion
            :yaml:`Optional separate fractional stop coordinate for ionic cavity mask.`
        sigma
            :yaml:`Smooth transition width of the mask boundary in Bohrs.`
        """
        super().__init__()
        if axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1, or 2; got {axis}")
        if (start is None) != (stop is None):
            raise ValueError("Both start and stop must be specified together")
        if (start_ion is None) != (stop_ion is None):
            raise ValueError("Both start_ion and stop_ion must be specified together")
        if sigma <= 0.0:
            raise ValueError(f"sigma must be positive; got {sigma}")
        self.axis = int(axis)
        self.start = None if (start is None) else float(start)
        self.stop = None if (stop is None) else float(stop)
        self.start_ion = None if (start_ion is None) else float(start_ion)
        self.stop_ion = None if (stop_ion is None) else float(stop_ion)
        self.sigma = float(sigma)
        self._cache = None
        if (self.start is not None) or (self.start_ion is not None):
            parts = [f"axis: {self.axis}", f"sigma: {self.sigma:g} a0"]
            if self.start is not None:
                parts.append(f"range: [{self.start:g}, {self.stop:g}]")
            if self.start_ion is not None:
                parts.append(f"ion_range: [{self.start_ion:g}, {self.stop_ion:g}]")
            log.info("  CavityMask: slab  " + "  ".join(parts))

    def _compute_slab_mask(
        self,
        grid: Grid,
        embedder: Embedder | None,
        start: float,
        stop: float,
    ) -> FieldR | None:
        """Evaluate smooth `0.5 * erfc(...)` slab exclusion mask on `grid`."""
        if start == stop:
            return None
        span = (stop - start) % 1.0
        half_width = 0.5 if (span == 0.0) else 0.5 * span
        center = (start + half_width) % 1.0

        dim_scale = 1
        center_small = 0.0
        if embedder is not None:
            dim_scale = int(embedder.dim_scale[self.axis].item())
            small_center = embedder.r_center @ embedder.grid_small.lattice.invRbasis.T
            center_small = float(small_center[self.axis].item())

        center_rel = (center - center_small + 0.5) % 1.0 - 0.5
        center_eff = center_rel / dim_scale
        half_width_eff = half_width / dim_scale

        axis_len = float(torch.linalg.norm(grid.lattice.Rbasis[:, self.axis]).item())
        inv_sigma_frac = axis_len / self.sigma

        x = grid.get_mesh("R")[..., self.axis] / grid.shape[self.axis]
        diff = torch.remainder(x - center_eff + 0.5, 1.0) - 0.5
        data = 0.5 * torch.erfc(inv_sigma_frac * (half_width_eff - diff.abs()))
        return FieldR(grid, data=data)

    def get_masks(
        self, grid: Grid, embedder: Embedder | None = None
    ) -> tuple[FieldR | None, FieldR | None]:
        """Compute (and cache) `(mask_diel, mask_ion)` for the current grid/lattice."""
        Rbasis = grid.lattice.Rbasis
        if (self._cache is not None) and (
            self._cache.grid is grid
            and self._cache.Rbasis is Rbasis
            and self._cache.embedder is embedder
        ):
            return self._cache.mask_diel, self._cache.mask_ion

        mask_diel: FieldR | None = None
        if (self.start is not None) and (self.stop is not None):
            mask_diel = self._compute_slab_mask(grid, embedder, self.start, self.stop)

        mask_ion: FieldR | None
        if (self.start_ion is not None) and (self.stop_ion is not None):
            if self.start_ion == self.stop_ion:
                # Explicitly disable ion masking even when a dielectric mask is active.
                mask_ion = (
                    FieldR(
                        grid,
                        data=torch.ones(
                            grid.shapeR_mine, dtype=torch.double, device=Rbasis.device
                        ),
                    )
                    if (mask_diel is not None)
                    else None
                )
            else:
                mask_ion = self._compute_slab_mask(
                    grid, embedder, self.start_ion, self.stop_ion
                )
        else:
            # By default, ions inherit the dielectric mask.
            mask_ion = mask_diel

        self._cache = _SlabMaskCache(
            grid=grid,
            Rbasis=Rbasis,
            embedder=embedder,
            mask_diel=mask_diel,
            mask_ion=mask_ion,
        )
        return mask_diel, mask_ion

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["axis"] = self.axis
        attrs["sigma"] = self.sigma
        for name in ("start", "stop", "start_ion", "stop_ion"):
            if (val := getattr(self, name)) is not None:
                attrs[name] = val


class NullMask(TreeNode):
    """Default no-op spatial mask (no cavity masking applied)."""

    def __init__(self, *, checkpoint_in: CheckpointPath = CheckpointPath()) -> None:
        super().__init__()

    def get_masks(
        self, grid: Grid, embedder: Embedder | None = None
    ) -> tuple[FieldR | None, FieldR | None]:
        """Return `(None, None)` so cavity shapes remain unmasked."""
        return None, None


class CavityMask(TreeNode):
    """Select between possible spatial cavity masks for the fluid."""

    mask: Mask  #: Active mask implementation (`NullMask` when disabled)
    enabled: bool  #: Whether cavity masking is currently enabled

    def __init__(
        self,
        *,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        slab: dict | SlabMask | None = None,
        custom: Mask | None = None,
    ) -> None:
        """Select a spatial cavity mask (disabled by default).

        Parameters
        ----------
        slab
            :yaml:`Smooth slab exclusion mask along a lattice vector direction.`
        custom
            Optional custom mask instance implementing :class:`qimpy.fluid.Mask`.
        """
        super().__init__()
        if custom is not None:
            if slab is not None:
                raise ValueError("Cannot use more than one of custom, slab")
            if not callable(getattr(custom, "get_masks", None)):
                raise TypeError(
                    "custom mask must implement the Mask protocol (get_masks)"
                )
            if isinstance(custom, TreeNode):
                self.add_child("mask", type(custom), custom, checkpoint_in, "custom")
            else:
                self.mask = custom
                log.info(f"  CavityMask: custom ({type(custom).__name__})")
            self.enabled = True
            return

        ChildOptions = TreeNode.ChildOptions
        self.add_child_one_of(
            "mask",
            checkpoint_in,
            ChildOptions("null", NullMask, None),
            ChildOptions("slab", SlabMask, slab),
            have_default=True,
        )
        self.enabled = not isinstance(self.mask, NullMask)

    def get_masks(
        self, grid: Grid, embedder: Embedder | None = None
    ) -> tuple[FieldR | None, FieldR | None]:
        """Return `(mask_diel, mask_ion)` from the active mask."""
        return self.mask.get_masks(grid, embedder)


@dataclass
class MaskedCavity:
    """Masked dielectric/ionic cavity shapes paired with their raw unmasked shapes."""

    shape: FieldR
    shape_ion: FieldR
    raw_shape: FieldR
    raw_shape_ion: FieldR
    mask_diel: FieldR | None = None
    mask_ion: FieldR | None = None

    @property
    def active(self) -> bool:
        """Whether at least one cavity mask is applied."""
        return (self.mask_diel is not None) or (self.mask_ion is not None)

    def propagate_grad(self) -> None:
        """Propagate gradients from masked shapes back to `raw_shape` / `raw_shape_ion`."""
        if not self.active:
            return
        grid = self.shape.grid
        if self.shape.grad is not None:
            d_diel = (
                self.mask_diel.data * self.shape.grad.data
                if (self.mask_diel is not None)
                else self.shape.grad.data
            )
            self.raw_shape.requires_grad_(True)
            self.raw_shape.grad = FieldR(grid, data=d_diel)

        if (self.shape_ion is not self.shape) and (self.shape_ion.grad is not None):
            d_ion = (
                self.mask_ion.data * self.shape_ion.grad.data
                if (self.mask_ion is not None)
                else self.shape_ion.grad.data
            )
            self.raw_shape_ion.requires_grad_(True)
            if (self.raw_shape_ion is self.raw_shape) and (
                self.raw_shape.grad is not None
            ):
                self.raw_shape.grad.data += d_ion
            else:
                self.raw_shape_ion.grad = FieldR(grid, data=d_ion)


def apply_cavity_mask(
    mask: Mask | None,
    raw_shape: FieldR,
    raw_shape_ion: FieldR,
    embedder: Embedder | None = None,
) -> MaskedCavity:
    """Apply `mask` to `raw_shape` and `raw_shape_ion`."""
    if mask is None:
        return MaskedCavity(
            shape=raw_shape,
            shape_ion=raw_shape_ion,
            raw_shape=raw_shape,
            raw_shape_ion=raw_shape_ion,
        )
    mask_diel, mask_ion = mask.get_masks(raw_shape.grid, embedder)
    if (mask_diel is not None) and (mask_ion is None):
        # Default: ions inherit dielectric mask when no separate ion mask is given.
        mask_ion = mask_diel
    if (mask_diel is None) and (mask_ion is None):
        return MaskedCavity(
            shape=raw_shape,
            shape_ion=raw_shape_ion,
            raw_shape=raw_shape,
            raw_shape_ion=raw_shape_ion,
        )

    grid = raw_shape.grid
    shape = (
        FieldR(grid, data=mask_diel.data * raw_shape.data)
        if (mask_diel is not None)
        else FieldR(grid, data=raw_shape.data.clone())
    )
    if (raw_shape_ion is raw_shape) and (mask_ion is mask_diel):
        shape_ion = shape
    elif mask_ion is not None:
        shape_ion = FieldR(grid, data=mask_ion.data * raw_shape_ion.data)
    else:
        shape_ion = FieldR(grid, data=raw_shape_ion.data.clone())
    return MaskedCavity(
        shape=shape,
        shape_ion=shape_ion,
        raw_shape=raw_shape,
        raw_shape_ion=raw_shape_ion,
        mask_diel=mask_diel,
        mask_ion=mask_ion,
    )


class _SlabMaskCache(NamedTuple):
    """Cached grid geometry and evaluated dielectric/ionic slab masks."""

    grid: Grid
    Rbasis: torch.Tensor
    embedder: Embedder | None
    mask_diel: FieldR | None
    mask_ion: FieldR | None
