"""Shared cavity-input dataclass and variant protocol for fluid models."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol

import qimpy
from qimpy import Energy
from qimpy.grid import Embedder, FieldH, FieldR
from qimpy.grid.coulomb import Coulomb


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


class Variant(Protocol):
    """Class requirements to use as a variant for Linear / Nonlinear fluid models."""

    shape: FieldR  #: cavity shape function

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
