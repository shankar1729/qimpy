from __future__ import annotations
from collections.abc import Sequence

import torch.distributed as dist

from qimpy import dft, log
from qimpy.io import CheckpointPath
from qimpy.lattice import Lattice
from . import Relax


class Fixed(Relax):
    """Fixed geometry, i.e. only optimize electronic degrees of freedom."""

    def __init__(
        self,
        *,
        group: dist.ProcessGroup,
        lattice: Lattice,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        super().__init__(
            n_iterations=0,
            history=False,
            group=group,
            lattice=lattice,
            checkpoint_in=checkpoint_in,
            verbose=False,
        )
        log.info("Action: Fixed geometry")

    def run(self, system: dft.System) -> dft.System:
        if system.electrons.fixed_H:
            # Bypass stepper and force calculations for non-SCF calculations:
            system.electrons.run(system)
            system.save_stage("end")
            return system
        return Relax.run(self, system)

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        pass  # bypass incompatible attributes from Relax
