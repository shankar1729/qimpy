"""Top-level selector for ionic van der Waals dispersion corrections."""

from __future__ import annotations
from typing import Protocol

import torch

from qimpy import TreeNode, dft, rc
from qimpy.io import CheckpointPath
from ._d2 import D2
from ._d3 import D3


class VdwModel(Protocol):
    """Protocol for ionic dispersion models."""

    def __call__(self, system: dft.System) -> torch.Tensor:
        """Compute dispersion energy and accumulate forces/stresses if requested."""
        ...


class Vdw(TreeNode):
    """Select between possible ionic dispersion models."""

    model: VdwModel
    enabled: bool  #: Whether dispersion correction is active

    def __init__(
        self,
        *,
        ions: dft.ions.Ions,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        null: dict | Null | None = None,
        d2: dict | D2 | None = None,
        d3: dict | D3 | None = None,
    ) -> None:
        """Select ionic dispersion correction model (default: `Null`).

        Parameters
        ----------
        null
            :yaml:`No dispersion correction (default).`
        d2
            :yaml:`Grimme DFT-D2 dispersion correction.`
        d3
            :yaml:`Grimme DFT-D3 dispersion correction (BJ or zero damping).`
        """
        super().__init__()
        ChildOptions = TreeNode.ChildOptions
        self.add_child_one_of(
            "model",
            checkpoint_in,
            ChildOptions("null", Null, null),
            ChildOptions("d2", D2, d2, ions=ions),
            ChildOptions("d3", D3, d3, ions=ions),
            have_default=True,
        )
        self.enabled = not isinstance(self.model, Null)

    def __call__(self, system: dft.System) -> torch.Tensor:
        """Evaluate active dispersion model."""
        if not self.enabled:
            return torch.tensor(0.0, dtype=torch.double, device=rc.device)
        return self.model(system)


class Null(TreeNode):
    """No ionic dispersion correction."""

    def __init__(self, *, checkpoint_in: CheckpointPath = CheckpointPath()) -> None:
        super().__init__()
