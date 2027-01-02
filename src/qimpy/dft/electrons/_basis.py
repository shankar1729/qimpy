from __future__ import annotations
from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from qimpy import rc, log, TreeNode
from qimpy.io import CheckpointPath
from qimpy.mpi import TaskDivision, ProcessGrid, globalreduce
from qimpy.math import ceildiv
from qimpy.lattice import Lattice, Kpoints
from qimpy.symmetries import Symmetries
from qimpy.grid import Grid
from qimpy.dft.ions import Ions
from ._basis_ops import _apply_gradient, _apply_ke, _apply_potential, _collect_density
from ._basis_real import BasisReal


class Basis(TreeNode):
    """Plane-wave basis for electronic wavefunctions."""

    group: dist.ProcessGroup  #: Basis/bands process group
    group_kb: dist.ProcessGroup  #: Overall k-points and basis/bands process group
    lattice: Lattice  #: Lattice vectors of unit cell
    ions: Ions  #: Ionic system: implicit in basis for ultrasoft / PAW
    kpoints: Kpoints  #: Corresponding k-point set
    n_spins: int  #: Default number of spin channels
    n_spinor: int  #: Default number of spinorial components
    k: torch.Tensor  #: Subset of k handled by this basis (due to MPI division)
    wk: torch.Tensor  #: Subset of weights corresponding to `k`
    w_sk: torch.Tensor  #: Combined spin and k-point weights
    real_wavefunctions: bool  #: Whether wavefunctions are real
    ke_cutoff: float  #: Kinetic energy cutoff
    grid: Grid  #: Wavefunction grid (always process-local)
    iG: torch.Tensor  #: Plane waves in reciprocal lattice coordinates
    n: torch.Tensor  #: Number of plane waves for each `k`
    n_min: int  #: Minimum of `n` across all `k` (including on other processes)
    n_max: int  #: Maximum of `n` across all `k` (including on other processes)
    n_avg: float  #: Average `n` across all `k` (weighted by `wk`)
    n_tot: int  #: Actual common `n` stored for each `k` including padding
    fft_index: torch.Tensor  #: Index of each plane wave in reciprocal grid
    fft_block_size: int  #: Number of bands to FFT together
    mpi_block_size: int  #: Number of bands to MPI transfer together
    PadIndex = tuple[
        slice, torch.Tensor, slice, slice, torch.Tensor
    ]  #: Indexing datatype for `pad_index` and `pad_index_mine`
    pad_index: PadIndex  #: Which basis entries are padding (beyond `n`)
    pad_index_mine: PadIndex  #: Subset of `pad_index` on this process
    division: TaskDivision  #: Division of basis across `group`
    mine: slice  #: Slice of basis entries local to this process
    real: BasisReal  #: Extra indices for real wavefunctions
    changed_from_checkpoint: bool  #: Whether basis was rebuilt relative to checkpoint
    _is_auxiliary: bool
    _single_k_cache: dict[tuple[float, ...], Basis]

    apply_gradient = _apply_gradient
    apply_ke = _apply_ke
    apply_potential = _apply_potential
    collect_density = _collect_density

    def __init__(
        self,
        *,
        process_grid: ProcessGrid | None,
        lattice: Lattice,
        ions: Ions,
        symmetries: Symmetries | None,
        kpoints: Kpoints,
        n_spins: int,
        n_spinor: int,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        ke_cutoff: float = 20.0,
        real_wavefunctions: bool = False,
        grid: Grid | dict | None = None,
        fft_block_size: int = 0,
        mpi_block_size: int = 0,
    ) -> None:
        """Initialize plane-wave basis with `ke_cutoff`.

        Parameters
        ----------
        lattice
            Lattice whose reciprocal lattice vectors define plane-wave basis.
        ions
            Ions that specify the pseudopotential portion of the basis;
            the basis implicitly depends on the ion positions for ultrasoft
            or PAW due to the augmentation of all operators at each ion.
        symmetries
            Symmetries with which the wavefunction grid should be commensurate.
        kpoints
            Set of k-points to initialize basis for. Note that the basis is
            only initialized for k-points to be operated on by current process
            i.e. for k = kpoints.k[kpoints.i_start : kpoints.i_stop].
        n_spins
            Default number of spin channels for wavefunctions in this basis.
        n_spinor
            Default number of spinor components for wavefunctions in this
            basis. Also used only to check support for real_wavefunctions.
        ke_cutoff
            :yaml:`Wavefunction kinetic energy cutoff in Hartrees.`
        real_wavefunctions
            :yaml:`Whether to use real wavefunctions (instead of complex).`
            This is only supported for non-spinorial, Gamma-point-only
            calculations, where conjugate symmetry allows real wavefunctions.
        grid
            :yaml:`Override parameters of grid for wavefunction operations.`
        fft_block_size
            :yaml:`Number of wavefunction bands to FFT simultaneously.`
            Higher numbers require more memory, but can achieve
            better occupancy of GPUs or high-core-count CPUs.
            The default of 0 auto-selects the block size based on the number
            of bands and k-points being processed by each process.
        mpi_block_size
            :yaml:`Number of wavefunction bands to MPI transfer simultaneously.`
            Lower numbers may allow better overlap between computation and transfers,
            which is beneficial if MPI implementation supports asynchronous progress
            and/or with accelerators that compute asynchronously in separate streams.
            Higher numbers mitigate MPI latency, but may require more memory.
            This number is automatically rounded up to nearest multiple of
            `fft_block_size * group.size()`. The default of 0 selects the block size
            based on the number of bands and k-points being processed by each process.
        """
        super().__init__()
        self._is_auxiliary = process_grid is None
        if process_grid is None:
            process_grid = ProcessGrid.auxiliary("kb")
        elif rc.n_procs > 1:
            ProcessGrid.auxiliary("kb")  # warm up collectively for single_k calls
        self._single_k_cache = {}
        self.group = process_grid.get_group("b")
        self.group_kb = process_grid.get_group("kb")
        self.lattice = lattice
        self.ions = ions
        self.kpoints = kpoints
        self.n_spins = n_spins
        self.n_spinor = n_spinor
        self.fft_block_size = int(fft_block_size)
        self.mpi_block_size = int(mpi_block_size)

        # Select subset of k-points relevant on this process:
        k_mine = slice(kpoints.division.i_start, kpoints.division.i_stop)
        self.k = kpoints.k[k_mine]
        self.wk = kpoints.wk[k_mine]
        w_spin = 2 // (self.n_spins * self.n_spinor)  # spin weight
        self.w_sk = w_spin * self.wk.view(1, -1, 1)  # combined k and spin

        # Check real wavefunction support:
        self.real_wavefunctions = real_wavefunctions
        if self.real_wavefunctions:
            if n_spinor == 2:
                raise ValueError(
                    "real-wavefunctions not compatible with spinorial calculations"
                )
            if kpoints.division.n_procs > 1:
                raise ValueError(
                    "real-wavefunctions not compatible with k-point parallelization"
                )
            if kpoints.k.norm().item():  # i.e. not all k = 0 (Gamma)
                raise ValueError(
                    "real-wavefunctions only compatible with"
                    " Gamma-point-only calculations"
                )

        # Initialize grid to match cutoff:
        self.ke_cutoff = float(ke_cutoff)
        if isinstance(grid, Grid):
            self.grid = grid
        else:
            assert symmetries is not None
            log.info("\nInitializing wavefunction grid:")
            self.add_child(
                "grid",
                Grid,
                grid,
                checkpoint_in,
                lattice=lattice,
                symmetries=symmetries,
                group=None,  # Never parallel
                ke_cutoff_wavefunction=self.ke_cutoff,
                log_prefix="  ",
            )

        # Determine whether basis can be loaded from checkpoint:
        self.changed_from_checkpoint = False
        reuse_checkpoint = False
        if (
            checkpoint_in
            and (not self._is_auxiliary)
            and checkpoint_in._has_dataset("n")
            and checkpoint_in._has_dataset("fft_index")
            and (not lattice.changed_from_checkpoint)
            and (not getattr(kpoints, "changed_from_checkpoint", False))
        ):
            attrs = checkpoint_in.attrs
            cp_grid = checkpoint_in.member("grid")
            rbasis_match = (
                bool(
                    torch.allclose(
                        lattice.Rbasis,
                        torch.as_tensor(
                            CheckpointPath.decode_attr(attrs["Rbasis"]),
                            dtype=torch.double,
                            device=lattice.Rbasis.device,
                        ),
                        atol=1e-12,
                        rtol=0.0,
                    )
                )
                if ("Rbasis" in attrs)
                else True
            )
            # Only reuse checkpoint if basis, lattice and grid match fully:
            reuse_checkpoint = (
                rbasis_match
                and ("ke_cutoff" in attrs)
                and ("real_wavefunctions" in attrs)
                and bool(cp_grid)
                and ("shape" in cp_grid.attrs)
                and (
                    abs(
                        self.ke_cutoff
                        - float(CheckpointPath.decode_attr(attrs["ke_cutoff"]))
                    )
                    < 1e-12
                )
                and (
                    self.real_wavefunctions
                    == bool(CheckpointPath.decode_attr(attrs["real_wavefunctions"]))
                )
                and (
                    tuple(self.grid.shape)
                    == tuple(
                        int(s)
                        for s in CheckpointPath.decode_attr(cp_grid.attrs["shape"])
                    )
                )
            )

        # Initialize or read indices, along with process-grid-dependent padding:
        # Both paths set iG, fft_index, n and its statistics (min, max, avg and tot)
        if reuse_checkpoint:
            self._read_indices(checkpoint_in)
            self._Rbasis_init = (
                torch.as_tensor(
                    CheckpointPath.decode_attr(checkpoint_in.attrs["Rbasis"]),
                    dtype=torch.double,
                    device=lattice.Rbasis.device,
                )
                if ("Rbasis" in checkpoint_in.attrs)
                else lattice.Rbasis.clone()
            )
        else:
            if (
                checkpoint_in
                and (not self._is_auxiliary)
                and checkpoint_in._has_dataset("n")
            ):
                log.info(
                    "  Reinitializing plane-wave basis indices "
                    "(cell, grid, k-points, or cutoff changed)"
                )
                self.changed_from_checkpoint = True
            self._initialize_indices()
            self._Rbasis_init = lattice.Rbasis.clone()
        self.pad_index = self._get_pad_index(0, self.n_tot)

        # Divide basis on group:
        div = TaskDivision(
            n_tot=self.n_tot,
            n_procs=self.group.size(),
            i_proc=self.group.rank(),
            name=(None if self._is_auxiliary else "padded basis"),
        )
        self.division = div
        self.mine = slice(div.i_start, div.i_stop)
        self.pad_index_mine = self._get_pad_index(div.i_start, div.i_stop)

        if self.real_wavefunctions and kpoints.division.n_mine:
            self.real = BasisReal(self)

    @property
    def n_avg_weighted(self) -> float:
        """`n_avg` accounting for real-basis weights if any."""
        return self.real.Gweight_tot if self.real_wavefunctions else self.n_avg

    @property
    def n_ideal(self) -> float:
        """Ideal `n_avg_weighted` based on `ke_cutoff` G-sphere volume."""
        return ((2.0 * self.ke_cutoff) ** 1.5) * self.lattice.volume / (6 * np.pi**2)

    def get_gradient(self, basis_slice: slice = slice(None)) -> torch.Tensor:
        """Kinetic energy (KE) of each plane wave in basis in :math:`E_h`

        Parameters
        ----------
        basis_slice
            Selection of basis functions to get KE for (default: full basis)

        Returns
        -------
        torch.Tensor
            TODO, dimensions: `nk_mine` x len(`basis_slice`)
        """
        G = (self.iG[:, basis_slice] + self.k[:, None, :]) @ self.lattice.Gbasis.T
        return 1.0j * G

    def get_ke(self, basis_slice: slice = slice(None)) -> torch.Tensor:
        """Kinetic energy (KE) of each plane wave in basis in :math:`E_h`

        Parameters
        ----------
        basis_slice
            Selection of basis functions to get KE for (default: full basis)

        Returns
        -------
        torch.Tensor
            KE for each plane-wave, dimensions: `nk_mine` x len(`basis_slice`)
        """
        G = (self.iG[:, basis_slice] + self.k[:, None, :]) @ self.lattice.Gbasis.T
        return 0.5 * G.square().sum(dim=-1)

    def get_ke_stress(self, basis_slice: slice = slice(None)) -> torch.Tensor:
        """Kinetic energy (KE) stress tensor of each plane wave in basis in :math:`E_h`

        Parameters
        ----------
        basis_slice
            Selection of basis functions to get KE for (default: full basis)

        Returns
        -------
        torch.Tensor
            KE tensor for each plane-wave,
             dimensions: `nk_mine` x len(`basis_slice`) x 3 x 3
        """
        G = (self.iG[:, basis_slice] + self.k[:, None, :]) @ self.lattice.Gbasis.T
        return -G.unsqueeze(2) * G.unsqueeze(3)  # 3 x 3 outer product

    def get_fft_block_size(self, n_batch: int, n_bands: int) -> int:
        """Number of FFTs to perform together. Equals `fft_block_size`, if that is
        non-zero, and uses a heuristic based on batch dimension and number of bands."""
        if self.fft_block_size:
            block_size = self.fft_block_size
        else:
            if not (n_batch and n_bands):
                return 1  # Irrelevant since no FFTs to perform anyway
            # TODO: better heuristics on how much data to FFT at once
            min_data = 16_000_000 if rc.use_accelerator else 100_000
            min_block = ceildiv(min_data, n_batch * math.prod(self.grid.shape))
            max_block = ceildiv(n_bands, 16)  # based on memory limit
            block_size = min(min_block, max_block)
        # Report selected block-size once:
        if not Basis._fft_block_size_reported:
            log.info(f"Selected block-size for band FFT: {block_size}")
            Basis._fft_block_size_reported = True
        return block_size

    def get_mpi_block_size(
        self, n_batch: int, n_bands: int, fft_block_size: int
    ) -> int:
        """Number of bands to MPI transfer together for `collect_density` and
        `apply_potential`. Uses `mpi_block_size`, if that is non-zero, and uses a
        heuristic based on batch dimension and number of bands. The final number is
        coerced to a multiple of `fft_block_size * group.size()` or rounded up to
        `n_bands`, if it is already close to that limit."""
        if self.mpi_block_size:
            mpi_block_size = self.mpi_block_size
        else:
            if not (n_batch and n_bands):
                return 1  # Irrelevant since nothing to transfer anyway
            # TODO: better heuristics on how much data to MPI-transfer at once
            min_data = 2_000_000  # TODO: incorporate MPI latency info somehow
            mpi_block_size = ceildiv(min_data, n_batch * self.n_tot)
        # Enforce multiple of fft_block_size * group.size():
        divisor = fft_block_size * self.division.n_procs
        mpi_block_size = ceildiv(mpi_block_size, divisor) * divisor
        # Round up to n_bands if not enough blocks:
        if mpi_block_size * 2 > n_bands:
            mpi_block_size = n_bands  # no gain in working with <= 2 blocks
        # Report selected block-size once for each mode:
        if not Basis._mpi_block_size_reported:
            log.info(f"Selected block-size for band MPI: {mpi_block_size}")
            Basis._mpi_block_size_reported = True
        return mpi_block_size

    _fft_block_size_reported = False  #: Make sure FFT block size reported once
    _mpi_block_size_reported = False  #: Make sure MPI block size reported once

    @classmethod
    def _skip_checkpoint_attrs(
        cls, attrs: Mapping[str, Any], params: Mapping[str, Any]
    ) -> tuple[str, ...]:
        """Avoid forwarding internal basis Rbasis snapshot as an init kwarg."""
        return ("Rbasis",)

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["ke_cutoff"] = self.ke_cutoff
        attrs["real_wavefunctions"] = self.real_wavefunctions
        attrs["fft_block_size"] = self.fft_block_size
        attrs["mpi_block_size"] = self.mpi_block_size
        attrs["Rbasis"] = self._Rbasis_init.to(rc.cpu)

        # Write basis count and fft index:
        kdiv = self.kpoints.division
        cp_path.write("n", self.n, division=kdiv, dim=0)
        cp_path.write(
            "fft_index",
            self.fft_index,
            division=kdiv,
            dim=0,
            shape=(kdiv.n_tot, self.n_max),
        )

    def _set_n(self, n: torch.Tensor) -> None:
        """Set n and its stats (min, max, avg and tot)."""
        group = self.kpoints.group
        self.n = n
        self.n_min = int(globalreduce.min(n, group).item())
        self.n_max = int(globalreduce.max(n, group).item())
        n_procs_b = self.group.size()
        self.n_tot = ceildiv(self.n_max, n_procs_b) * n_procs_b
        self.n_avg = float(globalreduce.sum(self.n * self.wk, group))
        if not self._is_auxiliary:
            log.info(
                f"n_basis:  min: {self.n_min}  max: {self.n_max}"
                f"  avg: {self.n_avg:.3f}  ideal: {self.n_ideal:.3f}"
            )

    def single_k(self, k: torch.Tensor) -> Basis:
        """Return a cached auxiliary unparallelized single-k `Basis` at `k`."""
        k_vec = k.to(dtype=torch.double, device=rc.device).view(3)
        key = tuple((np.round(k_vec.detach().cpu().numpy(), 12) + 0.0).tolist())
        if key not in self._single_k_cache:
            kpoints = Kpoints(process_grid=None, k=k_vec[None])
            self._single_k_cache[key] = Basis(
                process_grid=None,
                lattice=self.lattice,
                ions=self.ions,
                symmetries=None,
                kpoints=kpoints,
                n_spins=self.n_spins,
                n_spinor=self.n_spinor,
                ke_cutoff=self.ke_cutoff,
                real_wavefunctions=self.real_wavefunctions and not bool(k_vec.any()),
                grid=self.grid,
                fft_block_size=self.fft_block_size,
                mpi_block_size=self.mpi_block_size,
            )
        return self._single_k_cache[key]

    def _initialize_indices(self) -> None:
        """Initialize iG, fft_index, n and its stats based on ke_cutoff."""
        iG = self.grid.get_mesh("H" if self.real_wavefunctions else "G").view(-1, 3)
        self.iG = iG  # used by get_ke below
        within_cutoff = self.get_ke() < self.ke_cutoff  # mask of which iG to keep
        self._set_n(within_cutoff.count_nonzero(dim=1))
        # Set indices from basis set to FFT grid, including padding up to n_tot:
        n_fft = iG.shape[0]  # number of points on FFT grid
        assert self.n_tot <= n_fft  # make sure padding doesn't exceed grid
        fft_range = torch.arange(n_fft, device=rc.device)
        priority = torch.where(within_cutoff, 0, n_fft) + fft_range[None, :]
        self.fft_index = priority.argsort(dim=1)[:, : self.n_tot]  # ke<cutoff to front
        self.iG = iG[self.fft_index]

    def _read_indices(self, checkpoint_in: CheckpointPath) -> None:
        """Read fft_index and n from checkpoint, and then set iG and n stats."""
        # Read portion of n and fft_index belonging to this process:
        kdiv = self.kpoints.division
        self._set_n(checkpoint_in.read("n", division=kdiv, dim=0))
        fft_index = checkpoint_in.read("fft_index", division=kdiv, dim=0)
        # Introduce padding from n_max to n_tot (which depends on parallelization)
        iG = self.grid.get_mesh("H" if self.real_wavefunctions else "G").view(-1, 3)
        n_fft = iG.shape[0]  # number of points on FFT grid
        assert self.n_tot <= n_fft  # make sure padding doesn't exceed grid
        # --- start out with high values in priority for all indices
        # --- then replace the ones in fft_index such that they appear in order
        priority = n_fft + torch.arange(n_fft, device=rc.device).repeat(kdiv.n_mine, 1)
        ik = torch.arange(kdiv.n_mine, device=rc.device)[:, None]
        priority[ik, fft_index] = torch.arange(self.n_max, device=rc.device)
        self.fft_index = priority.argsort(dim=1)[:, : self.n_tot]
        self.iG = iG[self.fft_index]

    def _get_pad_index(self, index_start: int, index_stop: int) -> PadIndex:
        """Get tuple for indexing padded entries in wavefunctions,
        for range of basis indices, index_start to index_stop."""
        indices = torch.arange(index_start, index_stop, device=rc.device)
        pad_k, pad_G = torch.where(indices >= self.n[:, None])
        return slice(None), pad_k, slice(None), slice(None), pad_G  # add s, b, spinor
