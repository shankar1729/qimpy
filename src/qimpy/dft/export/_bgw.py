from __future__ import annotations
from collections.abc import Sequence

from qimpy import log, TreeNode, dft
from qimpy.io import CheckpointPath


class BGW(TreeNode):
    """Fixed geometry, i.e. only optimize electronic degrees of freedom."""

    filename: str  #: BGW-format HDF5 file to output

    def __init__(
        self,
        *,
        system: dft.System,
        filename: str,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Export data for BerkeleyGW.

        Parameters
        ----------
        system
            Overall electronic DFT system to export data for.
        filename
            :yaml:`Filename for BerkeleyGW output.`
        """
        super().__init__()
        self.filename = filename

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        cp_path.attrs["filename"] = self.filename

    def export(self, system: dft.System) -> None:
        """Export BGW HDF5 file."""
        log.info("Will do BGW export here.")
        raise NotImplementedError
