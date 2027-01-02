from __future__ import annotations
from collections.abc import Mapping, Sequence
from functools import cached_property

from typing import Any
import numpy as np
import torch

from qimpy import log, rc, TreeNode
from qimpy.io import (
    CheckpointPath,
    fmt,
    cast_tensor,
    TensorCompatible,
    InvalidInputException,
    check_only_one_specified,
)
from ._lattice_systems import get_Rbasis
from . import WignerSeitz


class Lattice(TreeNode):
    """Real and reciprocal space lattice vectors"""

    Rbasis: torch.Tensor  #: Real-space lattice vectors (in columns)
    Gbasis: torch.Tensor  #: Reciprocal-space lattice vectors (in columns)
    volume: float  #: Unit cell volume

    # Gradient / stress:
    compute_stress: bool  #: Whether to compute and report stress
    grad: torch.Tensor  #: Lattice gradient of energy = dE/dRbasis @ Rbasis.T
    _requires_grad: bool  #: Internal flag to control collection of lattice gradients
    strain_rate: torch.Tensor | None  #: Strain rate (for lattice-movable dynamics)

    movable: bool  #: Whether lattice can be moved in geometry relaxation / dynamics
    move_scale: torch.Tensor  #: Scale factors to precondition / constrain lattice move

    periodic: tuple[bool, bool, bool]  #: Whether each direction is periodic
    center: torch.Tensor  #: Center (fractional coords) for non-periodic directions
    changed_from_checkpoint: bool  #: Whether Rbasis differs from checkpoint_in

    def __init__(
        self,
        *,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        system: dict | None = None,
        vectors: TensorCompatible | None = None,
        Rbasis: TensorCompatible | None = None,
        scale: TensorCompatible = 1.0,
        compute_stress: bool = False,
        movable: bool = False,
        move_scale: TensorCompatible = (1.0, 1.0, 1.0),
        periodic: tuple[bool, bool, bool] = (True, True, True),
        center: TensorCompatible = (0.0, 0.0, 0.0),
        verbose: bool = True,
        save: Mapping[str, str | Sequence[str]] | str | None = None,
    ) -> None:
        """Initialize from lattice vectors or lengths and angles.
        Either specify a lattice `system` with any required lengths, angles and
        modifications, or a set of `vectors`, or as the basis matrix `Rbasis`.
        Exactly one among `system`, `vectors` and `Rbasis` must be specified.

        Note that `vectors` amounts to specifying the vectors in rows in a way
        that may be common in other codes/interfaces, while `Rbasis` amounts to
        specifying them in columns, in the form they are stored internally.

        Optionally, `scale` lattice vectors by a single or separate factors.

        Parameters
        ----------
        system
            :yaml:`Specify crystal system and geometry parameters.`
            This must be a dictionary matching one of the following patterns
            (denoted using YAML input-file syntax, and where [ ] indicates optional):

            .. code-block:: text

                system:
                  name: cubic  # all angles are 90 degrees
                  a: <value>  # each lattice vector length in bohrs
                  [modification: body-centered | face-centered]

                system:
                  name: tetragonal  # all angles are 90 degrees
                  a: <value>  # first two lattice vector lengths in bohrs
                  c: <value>  # third lattice vector length in bohrs
                  [modification: body-centered]

                system:
                  name: orthorhombic  # all angles are 90 degrees
                  a: <value>  # first lattice vector length in bohrs
                  b: <value>  # second lattice vector length in bohrs
                  c: <value>  # third lattice vector length in bohrs
                  [modification: body-centered | face-centered | base-centered]

                system:
                  name: hexagonal  # angles are 90, 90 and 120 degrees
                  a: <value>  # first two lattice vector lengths in bohrs
                  c: <value>  # third lattice vector length in bohrs

                system:
                  name: rhombohedral
                  a: <value>  # each lattice vector length in bohrs
                  alpha: <value>  # in radians, all angles equal

                system:
                  name: monoclinic
                  a: <value>  # first lattice vector length in bohrs
                  b: <value>  # second lattice vector length in bohrs
                  c: <value>  # third lattice vector length in bohrs
                  beta: <value>  # angle between a and c in radians, rest 90 degrees
                  [modification: base-centered]

                system:
                  name: triclinic
                  a: <value>  # first lattice vector length in bohrs
                  b: <value>  # second lattice vector length in bohrs
                  c: <value>  # third lattice vector length in bohrs
                  alpha: <value>  # angle between b and c in radians
                  beta: <value>  # angle between a and c in radians
                  gamma: <value>  # angle between a and b in radians

            Note that all lengths are in bohrs and angles are in radians.
            In the input file, use units like Angstrom or nm explicitly for lengths,
            and deg explicitly for angles, if needed.
            If the optional modification is unspecified or None (null in yaml),
            the unmodified Bravais lattice is selected.

        vectors
            :yaml:`Three lattice vectors, each with (x, y, z) in bohrs.`
            The input is essentially a 3 x 3 matrix, with the vectors in rows.
        Rbasis
            :yaml:`Real-space basis vectors in columns.`
            Overall, the 3 x 3 transformation from fractional to Cartesian coordinates.
        scale
            :yaml:`Scale factor for lattice vectors.` Either a single number
            that uniformly scales all lattice vectors or separate factor
            :math:`[s_1, s_2, s_3]` for each lattice vector.
        compute_stress
            :yaml:`Whether to compute and report stress.`
            Enable to report stress regardless of whether lattice is `movable`.
            (Stresses are always computed when lattice is `movable`.)
        movable
            :yaml:`Whether to move lattice during geometry relaxation / dynamics.`
        move_scale
            :yaml:`Scale factor for moving each lattice vector.`
            Set to zero for some directions to constrain lattice relaxation
            or dynamics. Can also adjust the magnitude to precondition lattice
            motion relative to the ions (internal coordinates).
        periodic
            :yaml:`Whether each lattice direction is periodic.`
            Set to False for some directions for lower-dimensional / no periodicity.
        center
            :yaml:`Center of cell for periodicity break along non-periodic directions.`
            In fractional coordinates, and values along periodic directions are
            irrelevant.
        save
            :yaml:`Variables to save in checkpoints for each stage.`
            Supported variables: ``stress`` and ``strain_rate`` (in group ``minimal``
            when active).
        """
        super().__init__(save=save)
        if verbose:
            log.info("\n--- Initializing Lattice ---")

        # Get unscaled lattice vectors:
        check_only_one_specified(system=system, vectors=vectors, Rbasis=Rbasis)
        if Rbasis is not None:
            self.Rbasis = cast_tensor(Rbasis)
        elif system is not None:
            self.Rbasis = get_Rbasis(**system).to(rc.device)
        else:
            assert vectors is not None
            self.Rbasis = cast_tensor(vectors).T
            if self.Rbasis.shape != (3, 3):
                raise InvalidInputException("vectors must be a 3 x 3 matrix")

        # Apply scale:
        scale_vector = cast_tensor(scale).flatten()
        assert len(scale_vector) in (1, 3)
        self.Rbasis = (scale_vector[None, :] * self.Rbasis).contiguous()
        self.changed_from_checkpoint = False
        if checkpoint_in and ("Rbasis" in checkpoint_in.attrs):
            cp_Rbasis = cast_tensor(
                CheckpointPath.decode_attr(checkpoint_in.attrs["Rbasis"])
            )
            self.changed_from_checkpoint = not bool(
                torch.allclose(self.Rbasis, cp_Rbasis, atol=1e-12, rtol=0.0)
            )

        self.movable = movable
        self.compute_stress = compute_stress or self.movable
        self.periodic = periodic
        self.center = cast_tensor(center)
        self.move_scale = cast_tensor(move_scale)
        if checkpoint_in:
            self.strain_rate = checkpoint_in.read_optional("strain_rate")
            stress = checkpoint_in.read_optional("stress")  # converted to grad below
        else:
            self.strain_rate = None
            stress = None

        # Compute dependent quantities:
        self.update(self.Rbasis, report_change=False)
        if verbose:
            self.report(report_grad=False)
        self.requires_grad_(False, clear=True)  # initialize gradient
        if stress is not None:
            self.grad = self.volume * stress
        self._save_strain_rate = self.strain_rate is not None
        self._save_stress = self.compute_stress

    def configure_save_variables(
        self, *, has_strain_rate: bool, has_stress: bool
    ) -> None:
        """Configure which optional dynamic lattice tensors are available to save."""
        self._save_strain_rate = has_strain_rate or (self.strain_rate is not None)
        self._save_stress = has_stress

    def save_variable_groups(self) -> dict[str, str | None]:
        variables: dict[str, str | None] = {}
        if self._save_strain_rate:
            variables["strain_rate"] = "minimal"
        if self._save_stress:
            variables["stress"] = "minimal"
        return variables

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["Rbasis"] = self.Rbasis.to(rc.cpu)
        attrs["compute_stress"] = self.compute_stress
        attrs["movable"] = self.movable
        attrs["periodic"] = self.periodic
        attrs["center"] = self.center.to(rc.cpu)
        attrs["move_scale"] = self.move_scale.to(rc.cpu)
        if ("strain_rate" in variables) and (self.strain_rate is not None):
            cp_path.write("strain_rate", self.strain_rate)
        if (
            ("stress" in variables)
            and self.compute_stress
            and (not torch.isnan(self.grad).any())
        ):
            cp_path.write("stress", self.stress.detach())

    @classmethod
    def _skip_checkpoint_attrs(
        cls, attrs: Mapping[str, Any], params: Mapping[str, Any]
    ) -> tuple[str, ...]:
        """Avoid forwarding checkpoint `Rbasis` when `system` or `vectors` overrides it."""
        return ("Rbasis",) if (("system" in params) or ("vectors" in params)) else ()

    def update(
        self,
        Rbasis: torch.Tensor,
        report_change: bool = True,
        center: torch.Tensor | None = None,
    ) -> None:
        """Update lattice vectors and dependent quantities.
        If `report_change` is True, report the relative change of lattice and volume.
        """
        Gbasis = (2 * np.pi) * torch.linalg.inv(Rbasis.T)
        volume = abs(torch.linalg.det(Rbasis).item())
        if report_change:
            change_Rbasis = torch.linalg.norm(Rbasis - self.Rbasis) / torch.linalg.norm(
                self.Rbasis
            )
            change_volume = (volume - self.volume) / self.volume
            log.info(
                f"Relative change in Rbasis: {change_Rbasis:e}"
                f" and volume: {change_volume:e}"
            )
        check_perpendicular(Rbasis, self.periodic)
        self.Rbasis = Rbasis
        self.Gbasis = Gbasis
        self.volume = volume
        if center is not None:
            if report_change:
                change_center = (center - self.center).norm()
                log.info(f"RMS change in center (fractional): {change_center:e}")
            self.center = center
        self.__dict__.pop("wigner_seitz_cell", None)
        self.__dict__.pop("brillouin_zone", None)

    def report(self, report_grad: bool) -> None:
        """Report lattice vectors, and optionally stress if `report_grad`."""
        log.info(
            f"Rbasis (real-space basis [a0] in columns):\n{fmt(self.Rbasis)}\n"
            "Gbasis (reciprocal-space basis [1/a0] in columns):\n"
            f"{fmt(self.Gbasis)}"
            f"\nUnit cell volume: {self.volume}"
            f"\nPeriodicity: {self.periodic} with center: {fmt(self.center)}"
        )
        if report_grad and self.compute_stress:
            log.info(f"Stress [Eh/a0^3]:\n{fmt(self.stress)}")

    @property
    def invRbasis(self) -> torch.Tensor:
        """Inverse of `Rbasis`."""
        return self.Gbasis.T * (0.5 / np.pi)  # reuse the already computed inverse

    @property
    def invRbasisT(self) -> torch.Tensor:
        """Inverse transpose of `Rbasis`."""
        return self.Gbasis * (0.5 / np.pi)  # reuse the already computed inverse

    @property
    def invGbasis(self) -> torch.Tensor:
        """Inverse of `Gbasis`."""
        return self.Rbasis.T * (0.5 / np.pi)  # use the existing inverse

    @property
    def invGbasisT(self) -> torch.Tensor:
        """Inverse transpose of `Gbasis`."""
        return self.Rbasis * (0.5 / np.pi)  # use the existing inverse

    @property
    def stress(self) -> torch.Tensor:
        """Cartesian stress tensor [in Eh/a0^3] (3 x 3).
        Converted from `grad`, which should already have been calculated.
        """
        return self.grad / self.volume

    @property
    def requires_grad(self) -> bool:
        """Return whether gradient with respect to this object is needed."""
        return self._requires_grad

    def requires_grad_(self, requires_grad: bool = True, clear: bool = False) -> None:
        """Set whether gradient with respect to this object is needed..
        If `clear`, also clear previous gradient / set to zero as needed.
        """
        self._requires_grad = requires_grad
        if clear:
            if requires_grad:
                self.grad = torch.zeros_like(self.Rbasis)
            else:
                self.grad = torch.full_like(self.Rbasis, np.nan)

    @cached_property
    def wigner_seitz_cell(self) -> WignerSeitz:
        return WignerSeitz(self.Rbasis.detach())

    @cached_property
    def brillouin_zone(self) -> WignerSeitz:
        return WignerSeitz(self.Gbasis.detach())


def check_perpendicular(
    Rbasis: torch.Tensor, periodic: tuple[bool, ...], ORTHO_TOL: float = 1e-8
) -> None:
    """Check and raise error if lattice diretcions in `Rbasis` with differing
    `periodic` are not perpendicular to each other beyond tolerance `ORTHO_TOL`."""
    metric = rc.to_np(Rbasis.T @ Rbasis)
    inv_lengths = 1.0 / np.sqrt(np.diag(metric))
    cos_theta = inv_lengths * metric * inv_lengths[:, None]
    violations = []
    for i in range(3):
        j = (i + 1) % 3
        if (periodic[i] != periodic[j]) and (abs(cos_theta[i, j]) > ORTHO_TOL):
            violations.append((i, j))
    if violations:
        raise ValueError(
            f"Periodic/non-periodic direction pair(s) {violations} not perpendicular"
        )
