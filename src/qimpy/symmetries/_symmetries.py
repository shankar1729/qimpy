from functools import cached_property
from collections.abc import Sequence

import numpy as np
import torch

from qimpy import rc, log, TreeNode
from qimpy.io import CheckpointPath, fmt
from qimpy.lattice import Lattice
from . import LabeledPositions
from ._lattice import get_lattice_point_group, symmetrize_lattice, symmetrize_matrix
from ._positions import (
    _wrap,
    get_space_group,
    symmetrize_positions,
    symmetrize_forces,
)
from ._grid import check_grid_shape, get_grid_shape
from ._spherical import (
    _spinor_rotations,
    get_spherical_matrices,
    symmetrize_spherical,
)


class Symmetries(TreeNode):
    """Space group symmetries.
    Detects space group from lattice and ions, and provides methods to
    symmetrize properties such as positions, forces and densities."""

    lattice: Lattice  #: Corresponding lattice vectors
    labeled_positions: LabeledPositions | None  #: Positions determining space group
    tolerance: float  #: Relative error threshold in detecting symmetries
    n_sym: int  #: Number of space group operations
    rot: torch.Tensor  #: Rotations in fractional coordinates (n_sym x 3 x 3)
    trans: torch.Tensor  #: Translations in fractional coordinates (n_sym x 3)
    position_map: torch.Tensor  #: Index each position maps to (n_sym x n_positions)
    i_id: int  #: Index of identity operation within space group
    i_inv: list[int]  #: Indices of any inversion operations in space group
    changed_from_checkpoint: bool  #: Whether symmetries differ from checkpoint_in

    symmetrize_lattice = symmetrize_lattice
    symmetrize_matrix = symmetrize_matrix
    symmetrize_positions = symmetrize_positions
    symmetrize_forces = symmetrize_forces
    check_grid_shape = check_grid_shape
    get_grid_shape = get_grid_shape
    get_spherical_matrices = get_spherical_matrices
    symmetrize_spherical = symmetrize_spherical

    def __init__(
        self,
        *,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        lattice: Lattice,
        labeled_positions: LabeledPositions | None = None,
        axes: dict[str, tuple[np.ndarray, bool]] | None = None,
        tolerance: float = 1e-6,
        override: None | str | list | np.ndarray = None,
        verbose: bool = True,
    ) -> None:
        """Determine space group from `lattice` and `ions`.

        Parameters
        ----------
        lattice
            Lattice vectors for determining point group.
        labeled_positions
            List of covariant coordinates of eg. atoms to deduce space group.
        axes
            Global axis vectors that reduce point-group symmetries, mapping a name
            (to use in the log) to `(axis, is_pseudovector)`, where `axis` is a
            3-vector in Cartesian coordinates and `is_pseudovector` specifies whether
            `axis` transforms as a pseudovector (axial vector, e.g., magnetization
            or magnetic field) rather than a polar vector.
        tolerance
            :yaml:`Threshold for detecting symmetries.`
        override
            :yaml:`Override with identity-only or manual list of operations.`
            By default (`override` = None), use automatically-detected symmetries.
            If `override` = 'identity', disable symmetries by only keeping identity.
            Otherwise, specify a `N x 4 x 3` array or nested list of `N` operations,
            each as a `4 x 3` matrix, where the first three rows are the rotation
            `rot` and the final row is the translation `trans` of the space group
            operation. The operations are specified in lattice coordinates, which
            means that `rot` must be composed only of integers.
        """
        super().__init__()
        self.lattice = lattice
        self.labeled_positions = labeled_positions
        self.tolerance = tolerance
        self._override = override
        self.changed_from_checkpoint = False
        if verbose:
            log.info("\n--- Initializing Symmetries ---")
        if isinstance(override, str):
            assert override == "identity"
            n_ions = (
                0 if labeled_positions is None else len(labeled_positions.positions)
            )
            rot = torch.eye(3, dtype=torch.double, device=rc.device)[None]
            trans = torch.zeros((1, 3), dtype=torch.double, device=rc.device)
            position_map = torch.arange(n_ions, dtype=torch.long, device=rc.device)[
                None
            ]
            if verbose:
                log.info("Override: 1 space-group symmetry (identity)")
            if checkpoint_in and checkpoint_in._has_dataset("rot"):
                rot_cp = checkpoint_in.read("rot", report=False)
                self.changed_from_checkpoint = (rot_cp.shape != rot.shape) or (
                    not bool(torch.allclose(rot_cp, rot, atol=tolerance))
                )
        else:
            rot_found, trans_found, pos_map_found = Symmetries.detect(
                lattice,
                labeled_positions,
                {} if axes is None else axes,
                tolerance,
                verbose=verbose,
            )

            # Down-select to manual symmetries (if any):
            if override is not None:
                ops = torch.tensor(override, dtype=torch.double, device=rc.device)
                assert len(ops.shape) == 3
                assert ops.shape[-2:] == (4, 3)
                rot_in = ops[:, :3, :]
                trans_in = ops[:, 3, :]
                sel = Symmetries.find(
                    rot_found, trans_found, rot_in, trans_in, tolerance
                )
                if verbose:
                    log.info(f"Override: {len(sel)} space-group symmetries")
                rot_found = rot_found[sel]
                trans_found = trans_found[sel]
                pos_map_found = pos_map_found[sel]
                Symmetries.check_group(rot_found, trans_found, tolerance)

            if checkpoint_in and checkpoint_in._has_dataset("rot"):
                rot_cp = checkpoint_in.read("rot")
                trans_cp = checkpoint_in.read("trans")
                pos_map_cp = checkpoint_in.read("position_map")
                same_group = (rot_found.shape == rot_cp.shape) and (
                    pos_map_found.shape == pos_map_cp.shape
                )
                if same_group:
                    try:
                        sel_cp = Symmetries.find(
                            rot_found, trans_found, rot_cp, trans_cp, tolerance
                        )
                        same_group = bool(
                            torch.equal(pos_map_found[sel_cp], pos_map_cp)
                        )
                    except KeyError:
                        same_group = False
                if same_group:
                    rot, trans, position_map = rot_cp, trans_cp, pos_map_cp
                else:
                    rot, trans, position_map = rot_found, trans_found, pos_map_found
                    self.changed_from_checkpoint = True
                    if verbose:
                        log.info("Note: Symmetries updated relative to checkpoint.")
            else:
                rot, trans, position_map = rot_found, trans_found, pos_map_found

        # Set and enforce symmetries:
        self.rot = rot
        self.trans = trans
        self.position_map = position_map
        self.n_sym = self.rot.shape[0]
        if verbose:
            self.report()
        if self.n_sym > 1:
            self.enforce(
                lattice,
                None if (labeled_positions is None) else labeled_positions.positions,
                verbose=verbose,
            )
        self.i_id = Symmetries.find_identity(rot, trans, tolerance)
        self.i_inv = Symmetries.find_inversion(rot, tolerance)

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        cp_path.attrs["tolerance"] = self.tolerance
        if self._override is not None:
            cp_path.attrs["override"] = (
                self._override
                if isinstance(self._override, str)
                else np.asarray(self._override).tolist()
            )
        cp_path.write("rot", self.rot)
        cp_path.write("trans", self.trans)
        cp_path.write("position_map", self.position_map)

    @classmethod
    def from_checkpoint(cls, cp_path: CheckpointPath, lattice: Lattice) -> "Symmetries":
        """Reconstruct saved symmetries from `cp_path` without re-detection."""
        sym = cls.__new__(cls)
        TreeNode.__init__(sym)
        sym.lattice = lattice
        sym.labeled_positions = None
        sym.tolerance = float(
            CheckpointPath.decode_attr(cp_path.attrs.get("tolerance", 1e-6))
        )
        sym._override = None
        sym.changed_from_checkpoint = False
        sym.rot = cp_path.read("rot", report=False)
        sym.trans = cp_path.read("trans", report=False)
        sym.position_map = (
            cp_path.read("position_map", report=False)
            if cp_path._has_dataset("position_map")
            else torch.zeros(
                (sym.rot.shape[0], 0), dtype=torch.long, device=sym.rot.device
            )
        )
        sym.n_sym = sym.rot.shape[0]
        sym.i_id = cls.find_identity(sym.rot, sym.trans, sym.tolerance)
        sym.i_inv = cls.find_inversion(sym.rot, sym.tolerance)
        return sym

    @staticmethod
    def detect(
        lattice: Lattice,
        labeled_positions: LabeledPositions | None,
        axes: dict[str, tuple[np.ndarray, bool]],
        tolerance: float,
        *,
        verbose: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detect space group: rotations, translations and mapping of ions."""
        # Point group:
        lattice_sym = get_lattice_point_group(
            lattice.Rbasis, lattice.periodic, tolerance
        )
        n_point = lattice_sym.shape[0]
        if verbose:
            log.info(f"Found {n_point} point-group symmetries of the Bravais lattice")
        lattice_sym = Symmetries.reduce_axes(
            lattice_sym, lattice, axes, tolerance, verbose=verbose
        )

        # Space group:
        if labeled_positions is None:
            # Special case of no ions: space group = point group:
            rot = lattice_sym.clone().detach()
            trans = torch.zeros((lattice_sym.shape[0], 3), device=rot.device)
            position_map = torch.zeros(
                (lattice_sym.shape[0], 0), dtype=torch.long, device=rot.device
            )
        else:
            rot, trans, position_map = get_space_group(
                lattice_sym, lattice, labeled_positions, tolerance
            )
            if verbose:
                log.info(f"Found {rot.shape[0]} space-group symmetries with basis")

        # Reduce by lattice center along non-periodic directions:
        i_truncated = [
            i_dim
            for i_dim, is_periodic in enumerate(lattice.periodic)
            if (not is_periodic)
        ]
        if i_truncated:
            dcenter = _wrap(rot @ lattice.center + trans - lattice.center)
            sel = torch.where(dcenter[..., i_truncated].norm(dim=-1) < tolerance)[0]
            if len(sel) < rot.shape[0]:
                if verbose:
                    log.info(
                        f"Reduced to {len(sel)} space-group symmetries by lattice center"
                    )
                rot = rot[sel]
                trans = trans[sel]
                position_map = position_map[sel]
        return rot, trans, position_map

    @staticmethod
    def reduce_axes(
        lattice_sym: torch.Tensor,
        lattice: Lattice,
        axes: dict[str, tuple[np.ndarray, bool]],
        tolerance: float,
        *,
        verbose: bool = True,
    ) -> torch.Tensor:
        """Reduce lattice (point group) symmetries by any global `axes`."""
        sym_polar = (lattice.Rbasis @ lattice_sym) @ lattice.invRbasis
        det_sym = torch.linalg.det(lattice_sym).view(-1, 1, 1)
        for axis_name, (axis_np, is_pseudovector) in axes.items():
            axis = rc.from_np(np.asarray(axis_np, dtype=float))
            axis_norm = axis.norm()
            if axis_norm == 0.0:
                continue
            sym_axis = sym_polar * det_sym if is_pseudovector else sym_polar
            sel = torch.where(
                (sym_axis @ axis - axis).norm(dim=-1) < tolerance * axis_norm
            )[0]
            lattice_sym = lattice_sym[sel]
            sym_polar = sym_polar[sel]
            det_sym = det_sym[sel]
            if verbose:
                log.info(
                    f"Reduced to {len(sel)} point-group symmetries with {axis_name}"
                )
        return lattice_sym

    def report(self) -> None:
        """Print symmetry matrices."""
        for rot, trans in zip(
            self.rot.round().to(rc.cpu, dtype=torch.int), self.trans.to(rc.cpu)
        ):
            rot_str = ", ".join(fmt(row) for row in rot)
            log.info(f"- [{rot_str}, {fmt(trans)}]")
        log.debug("Ion map:\n" + fmt(self.position_map))

    def enforce(
        self, lattice: Lattice, positions: torch.Tensor | None, *, verbose: bool = True
    ) -> None:
        """Enforce symmetries exactly on lattice and ions."""
        if verbose:
            log.info("Enforcing symmetries:")
        i_truncated = [
            i_dim
            for i_dim, is_periodic in enumerate(lattice.periodic)
            if not is_periodic
        ]
        if i_truncated:
            dcenter = _wrap(self.rot @ lattice.center + self.trans - lattice.center)
            center = lattice.center.clone()
            center[i_truncated] += dcenter[:, i_truncated].mean(dim=0)
        else:
            center = None
        lattice.update(
            self.symmetrize_lattice(lattice.Rbasis),
            report_change=verbose,
            center=center,
        )
        if positions is not None:
            positions_sym = self.symmetrize_positions(positions)
            rms = (positions_sym - positions).square().mean().sqrt()
            positions[:] = positions_sym
            if verbose:
                log.info(f"RMS change in positions (fractional): {rms:e}")

    @staticmethod
    def find_identity(rot: torch.Tensor, trans: torch.Tensor, tolerance: float) -> int:
        """Find index of identity matrix in space group."""
        id = torch.eye(3, device=rot.device, dtype=rot.dtype)
        id_diff = ((rot - id) ** 2).sum(dim=(1, 2)) + (_wrap(trans) ** 2).sum(dim=1)
        i_id = int(id_diff.argmin().item())
        if id_diff[i_id] > tolerance**2:
            raise ValueError("Identity operation not found in space group.")
        return i_id

    @staticmethod
    def find_inversion(rot: torch.Tensor, tolerance: float) -> list[int]:
        """Find list of indices of space group operations with inversion."""
        id = torch.eye(3, device=rot.device, dtype=rot.dtype)
        inv_diff = ((rot + id) ** 2).sum(dim=(1, 2))
        return torch.where(inv_diff < tolerance**2)[0].tolist()

    @staticmethod
    def find(
        rot: torch.Tensor,
        trans: torch.Tensor,
        rot_in: torch.Tensor,
        trans_in: torch.Tensor,
        tolerance: float,
    ) -> list[int]:
        """Find indices of operations `(rot_in, trans_in)` within `(rot, trans)`.
        Raise KeyError if any operations are not found within specified `tolerance`."""
        diff_mat = ((rot_in[:, None] - rot[None]) ** 2).sum(dim=(2, 3))
        diff_mat += (_wrap(trans_in[:, None] - trans[None]) ** 2).sum(dim=2)
        diff_min, indices = diff_mat.min(dim=1)
        indices_not_found = torch.where(diff_min > tolerance**2)[0].tolist()
        if indices_not_found:
            raise KeyError(f"Overrides at indices {indices_not_found}")
        assert len(torch.unique(indices)) == len(indices)  # Ensure no duplicates
        return indices

    @staticmethod
    def check_group(rot: torch.Tensor, trans: torch.Tensor, tolerance: float) -> None:
        """Check that operations `(rot, trans)` form a group.
        Raises exceptions if any group condition not satisfied."""
        i_id = Symmetries.find_identity(rot, trans, tolerance)

        # Construct multiplication of all pairs of operations:
        rot_pair = torch.einsum("iab, jbc -> ijac", rot, rot)
        trans_pair = torch.einsum("iab, jb -> ija", rot, trans) + trans[:, None, :]

        # Map multiplication results back onto original:
        diff_mat = ((rot_pair[:, :, None] - rot[None, None]) ** 2).sum(dim=(3, 4))
        diff_mat += (_wrap(trans_pair[:, :, None] - trans[None, None]) ** 2).sum(dim=3)
        diff_min, indices_pair = diff_mat.min(dim=2)
        indices_not_found = torch.nonzero(diff_min > tolerance**2)
        if len(indices_not_found) > 0:
            raise KeyError(f"Group not closed for pairs {indices_not_found.tolist()}")

        # Multiplication now closed (and associative by definition); check inverse:
        inv_not_found = torch.nonzero(abs(indices_pair - i_id).min(dim=1)[0])
        if len(inv_not_found) > 0:
            raise KeyError(f"Group inverse not found for {inv_not_found.tolist()}")

    @property
    def rot_cart(self) -> torch.Tensor:
        """Symmetry rotation matrices in Cartesian coordinates."""
        return self.lattice.Rbasis @ self.rot @ self.lattice.invRbasis

    @cached_property
    def rot_spinor(self) -> torch.Tensor:
        """SU(2) spinor rotation matrices (`n_sym x 2 x 2`, complex)."""
        return _spinor_rotations(self.rot_cart)
