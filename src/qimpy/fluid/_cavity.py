"""Shared cavity-input dataclass and variant protocol for fluid models."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol

import torch

import qimpy
from qimpy import Energy, TreeNode, log
from qimpy.grid import Embedder, FieldH, FieldR, Grid
from qimpy.grid.coulomb import Coulomb
from qimpy.io import CheckpointPath
from ._mask import Mask, MaskedCavity


@dataclass
class CavityFields:
    """Fields and context passed through fluid models and cavity variants."""

    n: FieldR  #: Electron density in real space (with partial core if present)
    sigma: FieldR | None = None  #: Optional squared density gradient |grad n|^2
    rho_tilde: FieldH | None = None  #: Net solute charge density in reciprocal space
    phi_ext_tilde: FieldH | None = (
        None  #: Vacuum electrostatic potential of `rho_tilde`
    )
    phi_o_offset: float = 0.0  #: Potential offset due to finite nuclear charge width
    ions: qimpy.dft.ions.Ions | None = None  #: Optional ions for radii/dispersion/cores
    embedder: Embedder | None = None  #: Embedding helper when fluid uses expanded cell
    coulomb: Coulomb | None = None  #: Coulomb evaluator on the fluid cell
    mask: Mask | None = None  #: Optional spatial cavity mask
    lattice_grad: torch.Tensor | None = (
        None  #: Optional `(3, 3)` strain gradient accumulator when computing stress
    )


class Variant(Protocol):
    """Class requirements to use as a variant for Linear / Nonlinear fluid models."""

    shape: FieldR  #: dielectric cavity shape function
    shape_ion: FieldR  #: ionic cavity shape function (may alias `shape`)

    def update_shape(self, fields: CavityFields) -> None:
        """Update `shape` (and any auxiliary cavity shapes) from `fields`."""
        ...

    def update_energy(self, energy: Energy, fields: CavityFields) -> None:
        """Update shape-dependent energy terms, e.g., cavitation and dispersion.
        If `shape.requires_grad`, accumulate corresponding gradient to `shape.grad`."""
        ...

    def propagate_shape_grad(self, fields: CavityFields) -> None:
        """Propagate gradients from cavity shapes and non-electrostatic terms back
        to `fields.n.grad`, `fields.sigma.grad`, `fields.rho_tilde.grad`, and
        `fields.ions.positions.grad` as requested."""
        ...


def init_variant(
    parent: TreeNode,
    checkpoint_in: CheckpointPath,
    custom: Variant | None,
    *options: TreeNode.ChildOptions,
) -> None:
    """Attach a custom `Variant` or select one built-in variant child on `parent`."""
    if custom is not None:
        specified = [
            opt.attr_variant_name for opt in options if (opt.params is not None)
        ]
        if specified:
            names = ", ".join(["custom", *specified])
            raise ValueError(f"Cannot use more than one of {names}")
        required = ("update_shape", "update_energy", "propagate_shape_grad")
        if not all(callable(getattr(custom, name, None)) for name in required):
            raise TypeError(
                "custom variant must implement the Variant protocol "
                f"({', '.join(required)})"
            )
        if isinstance(custom, TreeNode):
            parent.add_child("variant", type(custom), custom, checkpoint_in, "custom")
        else:
            setattr(parent, "variant", custom)
        return
    parent.add_child_one_of("variant", checkpoint_in, *options, have_default=True)


def update_variant_energy(
    variant: Variant,
    energy: Energy,
    fields: CavityFields,
    masked: MaskedCavity,
) -> None:
    """Call `variant.update_energy` with `variant.shape` bound to `masked.shape`."""
    if masked.active:
        variant.shape = masked.shape
    try:
        variant.update_energy(energy, fields)
    finally:
        if masked.active:
            variant.shape = masked.raw_shape


def save_fluid_state(phi_tilde: FieldH, cp_path: CheckpointPath) -> list[str]:
    """Write real-space fluid electrostatic potential `phi` to `cp_path`."""
    (~phi_tilde).write(cp_path.relative("phi"))
    return ["phi"]


def load_fluid_state(grid: Grid, cp_path: CheckpointPath) -> FieldH | None:
    """Read fluid potential `phi` from `cp_path` onto `grid` if shapes match."""
    cp_phi = cp_path.relative("phi")
    checkpoint, path = cp_phi
    if (checkpoint is None) or (path not in checkpoint):
        return None
    dset_shape = tuple(checkpoint[path].shape)
    if dset_shape != tuple(grid.shape):
        log.info(
            f"  Skipping fluid phi checkpoint: shape {dset_shape} "
            f"!= grid shape {tuple(grid.shape)}"
        )
        return None
    phi_r = FieldR(grid)
    phi_r.read(cp_phi)
    return ~phi_r
