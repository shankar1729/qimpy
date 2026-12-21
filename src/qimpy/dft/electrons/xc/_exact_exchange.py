from __future__ import annotations
from typing import NamedTuple
import math

import numpy as np
import torch
import torch.distributed as dist

from qimpy import TreeNode, dft, rc
from qimpy.grid import FieldC, FieldR, Grid
from qimpy.io import CheckpointContext, CheckpointPath
from qimpy.lattice import Kmesh
from qimpy.mpi import ProcessGrid, get_block_slices
from qimpy.math import special
from qimpy.profiler import stopwatch
from .. import Wavefunction, WavefunctionTransform, Basis


class ExactExchange(TreeNode):
    """Exact (Fock) exchange functional (spherical truncated kernel)."""

    scale_factor: float  #: Exact-exchange mixing weight (`a_xx`)
    fft_block_size: int  #: Block size for band FFTs (0 selects automatically)
    occupied: Occupied  #: Occupied C, f with mappings to full k-mesh

    def __init__(
        self,
        *,
        scale_factor: float = 0.0,
        f_cut: float = 1.0e-6,
        fft_block_size: int = 0,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize exact exchange parameters.

        Parameters
        ----------
        scale_factor
            :yaml:`Mixing weight of exact exchange.`
        f_cut
            :yaml:`Threshold to consider band occupied.`
            Unoccupied bands are optimized away from energy calculation,
            but are still accounted for in Hamiltonian calculation.
        fft_block_size
            :yaml:`Number of bands per FFT block (0 selects automatically).`
        """
        super().__init__()
        self.scale_factor = float(scale_factor)
        self.f_cut = float(f_cut)
        self.fft_block_size = int(fft_block_size)

    def __bool__(self) -> bool:
        return bool(self.scale_factor)

    def _get_fft_block_size(self, n_spin: int, grid_shape: tuple[int, ...]) -> int:
        """Return configured `fft_block_size` or heuristic based on pair-grid size."""
        if self.fft_block_size:
            return self.fft_block_size
        target_elems = 16_000_000 if rc.use_accelerator else 500_000
        return max(
            1, math.isqrt(max(1, target_elems // (n_spin * math.prod(grid_shape))))
        )

    def _save_checkpoint(
        self, cp_path: CheckpointPath, context: CheckpointContext
    ) -> list[str]:
        if self.scale_factor:
            cp_path.attrs["scale_factor"] = self.scale_factor
            cp_path.attrs["fft_block_size"] = self.fft_block_size
            return ["scale_factor", "fft_block_size"]
        return []

    def update_density(self, system: dft.System) -> None:
        """Cache occupied state from `system.electrons` for exchange."""
        if self.scale_factor:
            self.occupied = Occupied(system, getattr(self, "occupied", None))

    def update_potential(self, system: dft.System, requires_grad: bool = True) -> None:
        pass

    @stopwatch
    def update_energy(self, system: dft.System) -> None:
        """Compute exact-exchange energy `EXX` from cached `(C_occ, f_occ)`."""
        if not self.scale_factor:
            return
        assert hasattr(self, "occupied")
        system.energy["EXX"] = self._apply(
            self.occupied.C, f=self.occupied.f, accumulate_HC=None
        ).detach()

    @stopwatch
    def add_hamiltonian(self, C: Wavefunction, HC: Wavefunction) -> None:
        """Apply exact-exchange Hamiltonian to `C`, accumulating into `HC`."""
        if not self.scale_factor:
            return
        self._apply(C, f=None, accumulate_HC=HC)

    @stopwatch
    def accumulate_geometry_grad(
        self, system: dft.System, C_occ: Wavefunction, wf: torch.Tensor
    ) -> None:
        """Validate geometry gradients (exact exchange has no ionic-position term)."""
        if self.scale_factor and system.lattice.requires_grad:
            raise NotImplementedError("ExactExchange lattice stress")

    def _apply(
        self,
        C: Wavefunction,
        *,
        f: torch.Tensor | None,
        accumulate_HC: Wavefunction | None,
    ) -> torch.Tensor:
        """Evaluate EXX energy (when `f` is set) and/or apply `HC += V_x C`.
        Note that two sets of `C` and `f` are involved that could differ in general.
        The one in `self.occupied` belongs to a k-mesh (and can be BZ-integrated),
        while the one passed in here could be the same, or could even be on a different
        set of k-points, including a Kpath for band structure calculations.
        Within the implementation below, quantities for the mesh version are suffixed
        by `_occ`, while quantities corresponding to C and f above are unsuffixed.
        """
        # Parameters corresponding to `C` and `f`:
        basis = C.basis
        kpoints = basis.kpoints
        k_div = kpoints.division
        grid = basis.grid
        real_wf = basis.real_wavefunctions
        FieldSpace = FieldR if real_wf else FieldC
        need_split_basis = (C.band_division is None) and (basis.division.n_procs > 1)
        C_split = C.split_bands().wait() if need_split_basis else C
        HC_split = C_split.zeros_like() if accumulate_HC is not None else None
        n_spin, nk, n_bands, n_spinor, _ = C_split.coeff.shape
        block_size = self._get_fft_block_size(n_spin, grid.shape)

        # Occupied mesh (could be different k-points, but grid and real_wf must agree):
        assert hasattr(self, "occupied")
        basis_occ = self.occupied.C.basis
        kpoints_occ = basis_occ.kpoints
        k_div_occ = kpoints_occ.division
        assert basis_occ.grid is grid
        assert basis_occ.real_wavefunctions == real_wf
        coeff_occ = self.occupied.C.coeff.contiguous()
        f_occ = self.occupied.f.contiguous()
        n_bands_occ, _, n_basis_occ = coeff_occ.shape[2:]
        group = self.occupied.group

        # Collect owned sizes of coeff_occ on all processes:
        sizes_occ = torch.tensor(
            [[k_div_occ.i_start, k_div_occ.i_stop, n_bands_occ, n_basis_occ]],
            dtype=torch.long,
            device=rc.device,
        )
        sizes_occ_all = torch.empty(
            (group.size(), 4), dtype=torch.long, device=rc.device
        )
        dist.all_gather_into_tensor(sizes_occ_all, sizes_occ, group=group)

        # Loop over `other` = portion of `occ` belonging to `j_process`:
        EXX = torch.tensor(0.0, dtype=torch.double, device=rc.device)
        for j_process, sizes_other in enumerate(sizes_occ_all.tolist()):
            # Dimensions of other:
            ik_other_start, ik_other_stop, n_bands_other, n_basis_other = sizes_other
            nk_other = ik_other_stop - ik_other_start
            if not (nk_other and n_bands_other and n_basis_other):
                continue

            # Make other C, f available on all processes:
            if group.rank() == j_process:
                coeff_other = coeff_occ
                f_other = f_occ
            else:
                dims = (n_spin, nk_other, n_bands_other, n_spinor, n_basis_other)
                coeff_other = torch.empty(dims, dtype=coeff_occ.dtype, device=rc.device)
                f_other = torch.empty(dims[:3], dtype=f_occ.dtype, device=rc.device)
            coeff_other_view = torch.view_as_real(coeff_other)  # broadcast needs real
            dist.broadcast(coeff_other_view, group=group, group_src=j_process)
            dist.broadcast(f_other, group=group, group_src=j_process)
            other = Other(coeff_other, f_other, ik_other_start)

            for ik_mine in range(nk):
                ik = k_div.i_start + ik_mine
                k = kpoints.k[ik]
                wk = float(kpoints.wk[ik])
                fft_index = basis.fft_index[ik_mine]
                n_bands_active = n_bands
                if (f is not None) and (accumulate_HC is None):
                    active_b = torch.where((f[:, ik_mine] > self.f_cut).any(dim=0))[0]
                    if not active_b.numel():
                        continue
                    n_bands_active = int(active_b[-1].item()) + 1  # f descending order

                # Loop over block of bands of (C, f):
                for b_slice in get_block_slices(n_bands_active, block_size):
                    # Fourier transform block together:
                    coeff_slice = C_split.coeff[:, ik_mine, b_slice].transpose(0, 1)
                    Ipsi = _band_ifft(grid, coeff_slice, fft_index, real_wf)
                    f_b = None if f is None else f[:, ik_mine, b_slice]
                    IHpsi = None if HC_split is None else torch.zeros_like(Ipsi)
                    EXX += self._apply_block(Ipsi, f_b, IHpsi, k, wk, other, block_size)
                    if IHpsi is not None:
                        assert HC_split is not None
                        Hpsi_data = (~FieldSpace(grid, data=IHpsi)).data.flatten(-3)
                        Hcoeff = Hpsi_data[:, :, :, fft_index].transpose(0, 1)
                        HC_split.coeff[:, ik_mine, b_slice] += Hcoeff

        if accumulate_HC is not None:
            assert HC_split is not None
            HC_result = HC_split.split_basis().wait() if need_split_basis else HC_split
            HC_result.constrain()
            accumulate_HC += HC_result

        if f is not None:
            dist.all_reduce(EXX, group=group)
        return EXX

    def _apply_block(
        self,
        Ipsi_k1: torch.Tensor,
        fb1: torch.Tensor | None,
        grad_Ipsi_k1: torch.Tensor | None,
        k1: torch.Tensor,
        w_k1: float,
        other: tuple[torch.Tensor, torch.Tensor, int],
        block_size: int,
    ) -> torch.Tensor:
        """Apply exact exchange to one real-space `b1` block against `other`."""
        grid = self.occupied.C.basis.grid
        real_wf = not Ipsi_k1.is_complex()
        FieldSpace = FieldR if real_wf else FieldC
        V = grid.lattice.volume
        coeff_other, f_other, ik_other_start = other
        nk_other = f_other.shape[1]
        w_k2 = self.occupied.wk_full
        prefac_E = -0.5 * self.scale_factor * self.occupied.w_spin * w_k1 * w_k2
        EXX_block = torch.zeros((), dtype=torch.double, device=Ipsi_k1.device)

        active_by_k2 = [
            torch.where(f_other[:, ik2_other].any(dim=0))[0]
            for ik2_other in range(nk_other)
        ]
        k2p_entries = [
            (ik2_other, active_b2, k2p, basis_k2p, transform)
            for ik2_other, active_b2 in enumerate(active_by_k2)
            if active_b2.numel()
            for k2p, basis_k2p, transform in self.occupied.unfold[
                ik_other_start + ik2_other
            ]
        ]

        for ik2_other, active_b2, k2p, basis_k2p, transform in k2p_entries:
            kernel = self.occupied.kernel(k1 - k2p)
            fft_k2p = basis_k2p.fft_index[0]
            for b2_slice in get_block_slices(len(active_b2), block_size):
                b2_idx = active_b2[b2_slice]
                fb2 = f_other[:, ik2_other, b2_idx]
                coeff_b2 = transform.transform_coeff(coeff_other[:, ik2_other, b2_idx])
                Ipsi_k2 = _band_ifft(grid, coeff_b2.transpose(0, 1), fft_k2p, real_wf)
                In = (
                    torch.einsum("asSxyz, bsSxyz -> absxyz", Ipsi_k1, Ipsi_k2.conj())
                    / V
                )
                n_pair = FieldSpace(grid, data=In)
                Kn = n_pair.convolve(kernel)
                if fb1 is not None:
                    EXX_block += (
                        prefac_E
                        * fb1.T[:, None, :]
                        * fb2.T[None, :, :]
                        * (n_pair ^ Kn).real
                    ).sum()
                if grad_Ipsi_k1 is not None:
                    weighted_Ipsi_k2 = Ipsi_k2 * (
                        -self.scale_factor * w_k2 * fb2.T[:, :, None, None, None, None]
                    )
                    grad_Ipsi_k1 += torch.einsum(
                        "absxyz, bsSxyz -> asSxyz", Kn.data, weighted_Ipsi_k2
                    )
        return EXX_block


def _band_ifft(
    grid: Grid, coeff: torch.Tensor, fft_index: torch.Tensor, real_wf: bool
) -> torch.Tensor:
    """Inverse-FFT wavefunctions `(*batch, n_spin, n_spinor, n_basis)` to real space."""
    batch_shape = coeff.shape[:-1]
    grid_G_shape = grid.shapeH if real_wf else grid.shape
    Cb = torch.zeros(
        (int(np.prod(grid_G_shape)), *batch_shape),
        dtype=coeff.dtype,
        device=coeff.device,
    )
    Cb[fft_index] = coeff.movedim(-1, 0)
    return grid.ifft(Cb.movedim(0, -1).view(batch_shape + grid_G_shape))


class Other(NamedTuple):
    """Collection of occupied properties from other process."""

    coeff: torch.Tensor  #: Wavefunction coefficients
    f: torch.Tensor  #: Occupation factors
    ik_start: int  #: Offset into overall reduced k-mesh (in `Occupied`)


class Unfold(NamedTuple):
    """Point in full k-mesh with basis and transform from reduced k-mesh."""

    k: torch.Tensor  #: k-point in full k-mesh
    basis: dft.electrons.Basis  #: corresponding single-k basis
    transform: WavefunctionTransform  #: transform from reduced k-mesh


class Occupied:
    """Occupied wavefunctions and factors, with full k-mesh mappings.
    This is effectively the density/moment for ExactExchange as a Functional."""

    C: Wavefunction
    f: torch.Tensor
    w_spin: float | int
    wk_full: float  #: k-point weight in full k-mesh
    group: dist.ProcessGroup  #: group for division of k-mesh
    unfold: list[list[Unfold]]  #: list of unfoldings per reduced k-point
    kernel: ExchangeKernel  #: exchange kernel regularized for occupied k-mesh size

    def __init__(
        self, system: dft.System, prev_occupied: Occupied | None = None
    ) -> None:
        """Initialize from `system`, re-using `prev_occupied` wherever possible."""
        el = system.electrons
        basis = el.basis
        kpoints = basis.kpoints
        assert isinstance(kpoints, Kmesh)

        # Store occupied wavefunctions and factors:
        n_bands = el.fillings.n_bands
        C_occ = el.C[:, :, :n_bands]
        C_occ_split = C_occ if C_occ.band_division else C_occ.split_bands().wait()
        b_div = C_occ_split.band_division
        b_slice = slice(None) if b_div is None else slice(b_div.i_start, b_div.i_stop)
        self.C = C_occ_split
        self.f = el.fillings.f[:, :, b_slice]
        self.w_spin = el.w_spin
        self.wk_full = 1.0 / np.prod(kpoints.size)
        self.group = el.group

        # Reuse non-trivial members wherever possible:
        if (prev_occupied is not None) and (basis is prev_occupied.C.basis):
            self.kernel = prev_occupied.kernel
            self.unfold = prev_occupied.unfold
            return

        # Initialize kernel:
        self.kernel = ExchangeKernel(basis)

        # Calculate unfolding to full k-mesh from all reduced k-points:
        ProcessGrid.auxiliary("kb")  # collective warm-up of ProcessGrid/submeshes
        symmetries = basis.grid.symmetries
        k_full = kpoints.mesh
        i_reduced = kpoints.i_reduced.flatten()
        i_sym_arr = kpoints.i_sym.flatten()
        invert_arr = kpoints.invert.flatten()
        self.unfold = [[] for _ in range(kpoints.k.shape[0])]
        for ik, (k_i, unfold_i) in enumerate(zip(kpoints.k, self.unfold)):
            basis_i = basis.single_k(k_i)
            for ik_full in torch.where(i_reduced == ik)[0].tolist():
                i_sym = int(i_sym_arr[ik_full].item())
                invert = int(invert_arr[ik_full].item())
                k_full_i = k_full[ik_full]
                basis_full_i = basis.single_k(k_full_i)
                transform = WavefunctionTransform(
                    symmetries, i_sym, invert, basis_i, 0, basis_full_i, 0
                )
                unfold_i.append(Unfold(k_full_i, basis_full_i, transform))


class ExchangeKernel:
    """Regularized exchange kernel for a given full k-mesh basis.
    Currently, hard-coded to spherical truncation.

    TODO: generalize and link this with Coulomb."""

    basis: Basis
    iG: torch.Tensor

    def __init__(self, basis: Basis) -> None:
        assert isinstance(basis.kpoints, Kmesh)
        self.iG = basis.grid.get_mesh("H" if basis.real_wavefunctions else "G")
        self.basis = basis

    def __call__(self, delta_k: torch.Tensor) -> torch.Tensor:
        """Return exchange kernel for specified delta_k (fractional coordinates)."""
        grid = self.basis.grid
        supercell_volume = grid.lattice.volume * np.prod(self.basis.kpoints.size)
        radius = (3.0 * supercell_volume / (4.0 * np.pi)) ** (1.0 / 3)
        q = ((self.iG + delta_k) @ grid.lattice.Gbasis.T).norm(dim=-1)
        j0 = special.jl_by_xl(0, 0.5 * radius * q)[0]
        return (2 * np.pi * (radius**2)) * j0.square()
