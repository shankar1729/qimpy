from __future__ import annotations
from typing import Sequence

import numpy as np
import torch
import torch.distributed as dist

import qimpy
from qimpy import log, rc, TreeNode
from qimpy.io import CheckpointPath, TensorCompatible
from qimpy.mpi import ProcessGrid, TaskDivision
from . import Lattice


class Kpoints(TreeNode):
    """Set of k-points in Brillouin zone."""

    group: dist.ProcessGroup  #: Process group for k-point division
    k: torch.Tensor  #: Array of k-points (N x 3)
    wk: torch.Tensor  #: Integration weights for each k (adds to 1)
    division: TaskDivision  #: Division of k-points across `comm`
    changed_from_checkpoint: bool  #: Whether k-points differ from checkpoint_in

    def __init__(
        self,
        *,
        process_grid: ProcessGrid | None = None,
        k: TensorCompatible | None = None,
        wk: TensorCompatible | None = None,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize from list of k-points and weights.

        When `process_grid` is `None`, initializes auxiliary k-points without MPI
        parallelization (using the shared `"Xkb"` auxiliary grid, useful for e.g.
        single-k symmetry-transformed bases). In single-k mode (`k.shape[0] == 1`),
        `wk` defaults to `[1.0]` if omitted.
        """
        super().__init__()

        # Load from checkpoint only if k and wk not overridden/match perfectly:
        self.changed_from_checkpoint = False
        if checkpoint_in and checkpoint_in._has_dataset("k"):
            k_cp = checkpoint_in.read("k", report=(k is None))
            wk_cp = checkpoint_in.read("wk", report=(wk is None))
            if k is None:
                k = k_cp
            if wk is None:
                wk = wk_cp
            k_t = torch.as_tensor(k, dtype=torch.double, device=rc.device)
            wk_t = torch.as_tensor(wk, dtype=torch.double, device=rc.device)
            self.changed_from_checkpoint = (
                (k_t.shape != k_cp.shape)
                or (wk_t.shape != wk_cp.shape)
                or (not bool(torch.allclose(k_t, k_cp, atol=1e-12)))
                or (not bool(torch.allclose(wk_t, wk_cp, atol=1e-12)))
            )
        assert k is not None
        k = torch.as_tensor(k, dtype=torch.double, device=rc.device)
        if (wk is None) and (k.shape[0] == 1):
            wk = torch.ones(1, dtype=torch.double, device=k.device)
        assert wk is not None
        wk = torch.as_tensor(wk, dtype=torch.double, device=k.device)
        assert abs(wk.sum() - 1.0) < 1e-14
        self.k = k
        self.wk = wk

        # Initialize process grid dimension (if -1) and split k-points:
        is_auxiliary = process_grid is None
        if process_grid is None:
            process_grid = ProcessGrid.auxiliary("kb")
        process_grid.provide_n_tasks("k", k.shape[0])
        self.group = process_grid.get_group("k")
        self.division = TaskDivision(
            n_tot=k.shape[0],
            n_procs=self.group.size(),
            i_proc=self.group.rank(),
            name=(None if is_auxiliary else "k-point"),
        )

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        cp_path.write("k", self.k)
        cp_path.write("wk", self.wk)


class Kmesh(Kpoints):
    """Uniform k-mesh sampling of Brillouin zone"""

    size: tuple[int, ...]  #: Dimensions of k-mesh
    offset: tuple[float, ...]  #: Offset of k-mesh from Gamma
    use_inversion: bool  #: Whether to use inversion in k-space to reduce k-points
    i_reduced: torch.Tensor  #: Reduced index of each k-point in mesh
    i_sym: torch.Tensor  #: Symmetry index that maps mesh points to reduced set
    invert: torch.Tensor  #: Inversion factor (1, -1) in reduction of each k

    def __init__(
        self,
        *,
        process_grid: ProcessGrid | None = None,
        symmetries: qimpy.symmetries.Symmetries,
        lattice: Lattice,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        offset: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        size: float | Sequence[int] | np.ndarray = (1, 1, 1),
        use_inversion: bool = True,
        allow_inversion: bool = True,
    ) -> None:
        """Construct k-mesh of specified `size` and `offset`.

        Parameters
        ----------
        symmetries
            Symmetry group used to reduce k-points to irreducible set.
        lattice
            Lattice specification used for automatic size determination.
        offset
            :yaml:`Offset of k-point mesh in k-mesh coordinates.`
            (That is, by offset / size in fractional reciprocal coordinates.)
            For example, use [0.5, 0.5, 0.5] for the Monkhorst-Pack scheme.
            Default: [0., 0., 0.] selects Gamma-centered mesh.
        size
            :yaml:`Number of k per dimension, or minimum supercell size.`
            If given as a list of 3 integers, number of k-points along each
            reciprocal lattice direction. Instead, a single float specifies
            the minimum real-space size of the k-point sampled supercell
            i.e. pick number of k-points along dimension i = ceil(size / L_i),
            where L_i is the length of lattice vector i (in bohrs).
            Default: [1, 1, 1] selects a single k-point = offset.
        use_inversion
            :yaml:`Whether to use inversion in k-space to reduce k-points.`
            This corresponds to complex conjugation in real space, and only
            matters for systems without inversion symmetry in real space.
            Default: True; should only need to disable this when interfacing
            with codes that do not support this symmetry eg. BerkeleyGW.
        """
        # Determine whether k-mesh can be loaded from checkpoint:
        use_inversion_effective = bool(use_inversion) and bool(allow_inversion)
        reuse_checkpoint = False
        if checkpoint_in and checkpoint_in._has_dataset("i_reduced"):
            # Symmetries and all k-mesh parameters must agree:
            attrs = checkpoint_in.attrs
            reuse_checkpoint = (
                (not symmetries.changed_from_checkpoint)
                and (not isinstance(size, float))
                and (
                    tuple(int(s) for s in size)
                    == tuple(int(s) for s in CheckpointPath.decode_attr(attrs["size"]))
                )
                and bool(
                    np.allclose(
                        np.asarray(offset, dtype=float),
                        np.asarray(CheckpointPath.decode_attr(attrs["offset"]), float),
                        atol=1e-12,
                    )
                )
                and (
                    use_inversion_effective
                    == bool(CheckpointPath.decode_attr(attrs["use_inversion"]))
                )
            )
        if reuse_checkpoint:
            self.size = tuple(int(s) for s in size)  # type: ignore[union-attr]
            self.offset = tuple(float(o) for o in offset)
            self.use_inversion = use_inversion_effective
            self.i_reduced = checkpoint_in.read("i_reduced")
            self.i_sym = checkpoint_in.read("i_sym")
            self.invert = checkpoint_in.read("invert")
            super().__init__(process_grid=process_grid, checkpoint_in=checkpoint_in)
            return

        # Select size from real-space dimension if needed:
        if np.ndim(size) == 0:
            sup_length = float(size)  # type: ignore[arg-type]
            L_i = torch.linalg.norm(lattice.Rbasis, dim=0)  # lattice lengths
            size = np.where(
                lattice.periodic,
                rc.to_np(torch.ceil(sup_length / L_i).to(torch.int)),
                1,
            )
            log.info(
                f"Selecting {size[0]} x {size[1]} x {size[2]} k-mesh"
                f" for supercell size >= {sup_length:g} bohrs"
            )

        # Check types and sizes:
        offset = np.array(offset, dtype=float)
        size = np.array(size, dtype=int)
        assert offset.shape == (3,)
        assert size.shape == (3,)
        assert np.all(size >= 1)
        kmesh_method_str = (
            "centered at Gamma"
            if (np.linalg.norm(offset) == 0.0)
            else ("offset by " + np.array2string(offset, separator=", "))
        )
        log.info(
            f"Creating {size[0]} x {size[1]} x {size[2]} uniform"
            f" k-mesh {kmesh_method_str}"
        )

        # Check that offset is resolvable:
        min_offset = symmetries.tolerance  # detectable at that threshold
        if np.any(np.logical_and(offset != 0, np.abs(offset) < min_offset)):
            raise ValueError(f"Nonzero offset < {min_offset:g} symmetry tolerance")

        # Compute mapping of arbitrary k-points to mesh:
        def mesh_map(k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Sizes and dimensions on torch:
            assert isinstance(size, np.ndarray)
            size_i = rc.from_np(size)
            size_f = size_i.to(torch.double)  # need as both int and float
            offset_f = rc.from_np(offset)
            stride_i = torch.tensor([size[1] * size[2], size[2], 1], device=rc.device)
            # Compute mesh coordinates:
            mesh_coord = k * size_f - offset_f
            int_coord = torch.round(mesh_coord)
            on_mesh = ((mesh_coord - int_coord).abs() < min_offset).all(dim=-1)
            mesh_index = ((int_coord.to(torch.int) % size_i) * stride_i).sum(dim=-1)
            return on_mesh, torch.where(on_mesh, mesh_index, not_found_index)

        # Check whether to add explicit inversion:
        if (not allow_inversion) and use_inversion:
            log.info("Disabling k-inversion symmetry for spinorial spin-polarized mode")
            use_inversion = False
        if use_inversion and not symmetries.i_inv:
            rot = torch.cat((symmetries.rot, -symmetries.rot))
        else:
            rot = symmetries.rot

        # Transform every k-point under every symmetry:
        not_found_index = int(size.prod())
        self.size = tuple(size)  # used by self.mesh
        self.offset = tuple(offset)  # used by self.mesh
        mesh = self.mesh
        # --- k-points transform by rot.T, so no transpose on right-multiply
        on_mesh, mesh_index = mesh_map(mesh @ rot)
        is_sym = on_mesh.all(dim=-1)
        if not is_sym[: symmetries.n_sym].all():
            log.info(
                "WARNING: k-mesh symmetries are a subgroup of size "
                + str(int(is_sym[: symmetries.n_sym].count_nonzero().item()))
            )
        mesh_index = torch.where(is_sym[:, None], mesh_index, not_found_index)
        first_equiv, i_sym = mesh_index.min(dim=0)  # first equiv k and sym
        reduced_index, i_reduced, reduced_counts = first_equiv.unique(
            return_inverse=True, return_counts=True
        )
        k = mesh[reduced_index]  # k in irreducible wedge
        wk = reduced_counts / size.prod()  # corresponding weights
        log.info(
            f"Reduced {size.prod()} points on k-mesh to" f" {len(k)} under symmetries"
        )
        # --- store mapping from full k-mesh to reduced set:
        self.use_inversion = use_inversion
        self.i_reduced = i_reduced.reshape(self.size)  # index into k
        self.i_sym = i_sym.reshape(self.size)  # symmetry number to get to k
        # --- seperate combined symmetry index into symmetry and inversion:
        self.invert = torch.where(self.i_sym >= symmetries.n_sym, -1, +1)
        self.i_sym = self.i_sym % symmetries.n_sym
        if self.invert.min() < 0:
            log.info("Note: used k-inversion (conjugation) symmetry")

        # Initialize base class:
        super().__init__(process_grid=process_grid, k=k, wk=wk)
        if checkpoint_in:
            self.changed_from_checkpoint = True

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        super()._save_checkpoint(cp_path, variables)
        cp_path.attrs["size"] = self.size
        cp_path.attrs["offset"] = self.offset
        cp_path.attrs["use_inversion"] = self.use_inversion
        cp_path.write("i_reduced", self.i_reduced)
        cp_path.write("i_sym", self.i_sym)
        cp_path.write("invert", self.invert)

    @property
    def mesh(self) -> torch.Tensor:
        """Full k-mesh (flattened)."""
        grids1d = [
            (offset_i + torch.arange(size_i, device=rc.device)) / size_i
            for offset_i, size_i in zip(self.offset, self.size)
        ]
        mesh = torch.stack(torch.meshgrid(*tuple(grids1d), indexing="ij")).view(3, -1).T
        mesh -= torch.floor(0.5 + mesh)  # wrap to [-0.5, 0.5)
        return mesh


class Kpath(Kpoints):
    """Path of k-points traversing Brillouin zone.
    Typically used only for band structure calculations."""

    labels: dict[int, str]  #: Special k-point indices and corresponding labels
    k_length: torch.Tensor  #: Cumulative k-path length till each k

    def __init__(
        self,
        *,
        process_grid: ProcessGrid | None = None,
        lattice: Lattice,
        dk: float = 0.0,
        points: list | None = None,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize k-path with spacing `dk` connecting `points`.

        Parameters
        ----------
        lattice
            Lattice specification for converting k-points from
            reciprocal fractional coordinates (input) to Cartesian
            for determining path lengths.
        dk
            :yaml:`Maximum distance between adjacent points on k-path.`
            (Units: :math:`a_0^{-1}`.)
        points
            :yaml:`List of special k-points [kx, ky, kz, label] along path.`
            Each point should contain three fractional coordinates (float)
            and optionally a string label for this point for use in
            band structure plots.
        """
        if (
            checkpoint_in
            and checkpoint_in._has_dataset("labels")
            and (dk == 0.0)
            and (points is None)
            and (not lattice.changed_from_checkpoint)
        ):
            labels = checkpoint_in.read_str("labels").split(",")
            label_indices = list(checkpoint_in["label_indices"])  # type: ignore
            self.labels = dict(zip(label_indices, labels))
            self.k_length = checkpoint_in.read("k_length")
            super().__init__(process_grid=process_grid, checkpoint_in=checkpoint_in)
            return
        assert dk
        assert points is not None

        # Check types, sizes and separate labels from points:
        dk = float(dk)
        labels = [(point[3] if (len(point) > 3) else "") for point in points]
        kverts = torch.tensor(
            [point[:3] for point in points], dtype=torch.double, device=rc.device
        )
        log.info(
            f"Creating k-path with dk = {dk:g} connecting"
            f" {kverts.shape[0]} special points"
        )

        # Create path one segment at a time:
        k_list = [kverts[:1]]
        self.labels = {0: labels[0]}
        k_length = [torch.zeros(1, device=rc.device)]
        nk_tot = 1
        distance_tot = 0.0
        dkverts = kverts.diff(dim=0)
        distances = torch.sqrt(((dkverts @ lattice.Gbasis.T) ** 2).sum(dim=1))
        for i, distance in enumerate(distances):
            nk = int(torch.ceil(distance / dk).item())  # for this segment
            t = torch.arange(1, nk + 1, device=rc.device) / nk
            k_list.append(kverts[i] + t[:, None] * dkverts[i])
            nk_tot += nk
            self.labels[nk_tot - 1] = labels[i + 1]  # label at end of segment
            k_length.append(distance_tot + distance * t)
            distance_tot += distance
        k = torch.cat(k_list)
        wk = torch.full((nk_tot,), 1.0 / nk_tot, device=rc.device)
        self.k_length = torch.cat(k_length)
        log.info(f"Created {nk_tot} k-points on k-path of" f" length {distance_tot:g}")

        # Initialize base class:
        super().__init__(process_grid=process_grid, k=k, wk=wk)
        if checkpoint_in:
            self.changed_from_checkpoint = True

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        super()._save_checkpoint(cp_path, variables)
        cp_path.write_str("labels", ",".join(self.labels.values()))
        cp_path.write("label_indices", torch.tensor(list(self.labels.keys())))
        cp_path.write("k_length", self.k_length)
