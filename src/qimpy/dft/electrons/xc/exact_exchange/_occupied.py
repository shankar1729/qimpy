from __future__ import annotations
from typing import NamedTuple

import numpy as np
import torch
import torch.distributed as dist

from qimpy import dft, rc
from qimpy.grid.coulomb import ExchangeKernel, Regularization
from qimpy.lattice import Kmesh
from qimpy.mpi import ProcessGrid
from qimpy.profiler import StopWatch
from ... import Wavefunction, WavefunctionTransform
from ._augmentation import PairAugmentation


class Other(NamedTuple):
    """Collection of occupied properties from other process."""

    coeff: torch.Tensor  #: Wavefunction coefficients
    f: torch.Tensor  #: Occupation factors
    ik_start: int  #: Offset into overall reduced k-mesh (in `Occupied`)
    proj_full: torch.Tensor | None = None  #: Unfolded projections on full k-mesh
    kp_offsets: list[int] | None = None  #: Offsets into `proj_full` per local k


class Occupied:
    """Occupied wavefunctions and factors, with full k-mesh mappings.
    This is effectively the density/moment for ExactExchange as a Functional."""

    C: Wavefunction
    f: torch.Tensor
    w_spin: float | int
    wk_full: float  #: k-point weight in full k-mesh
    group: dist.ProcessGroup  #: group for division of k-mesh
    transforms: list[list[WavefunctionTransform]]  #: list of transforms per reduced k
    kernel: ExchangeKernel  #: exchange kernel regularized for occupied k-mesh size
    augmentation: PairAugmentation | None  #: USPP pair-density augmentation helper
    proj_full: torch.Tensor | None  #: Packed unfolded projector overlaps
    kp_offsets: list[int] | None  #: Start offsets in `proj_full` per owned reduced k

    def __init__(
        self,
        system: dft.System,
        prev_occupied: Occupied | None = None,
        *,
        C_occ: Wavefunction | None = None,
        f_occ: torch.Tensor | None = None,
        regularization: Regularization = "wigner-seitz-truncated",
        omega: float = 0.0,
    ) -> None:
        """Initialize from `system` (or explicit `C_occ`, `f_occ`), re-using `prev_occupied`."""
        el = system.electrons
        if C_occ is None:
            n_bands = el.fillings.n_bands
            C_occ = el.C[:, :, :n_bands]
            f_occ = el.fillings.f
        assert f_occ is not None
        basis = C_occ.basis
        kpoints = basis.kpoints
        assert isinstance(kpoints, Kmesh)

        # Store occupied wavefunctions and factors:
        C_occ_split = C_occ if C_occ.band_division else C_occ.split_bands().wait()
        b_div = C_occ_split.band_division
        b_slice = slice(None) if b_div is None else slice(b_div.i_start, b_div.i_stop)
        self.C = C_occ_split
        self.f = f_occ[:, :, b_slice]
        self.w_spin = el.w_spin
        self.wk_full = 1.0 / np.prod(kpoints.size)
        self.group = el.group

        # Reuse non-trivial members wherever possible:
        if (prev_occupied is not None) and (basis is prev_occupied.C.basis):
            self.kernel = prev_occupied.kernel
            self.transforms = prev_occupied.transforms
            self.augmentation = prev_occupied.augmentation
        else:
            # Initialize kernel and transforms:
            watch = StopWatch("ExactExchange.occupied_init")
            coulomb = system.coulomb
            self.kernel = ExchangeKernel(
                grid=basis.grid,
                k_size=kpoints.size,
                regularization=regularization,
                omega=omega,
                embed=coulomb.embed,
                analytic=coulomb.analytic,
                radius=coulomb.radius,
            )
            self.augmentation = (
                PairAugmentation(basis.grid, basis.ions, el.n_spins, el.n_spinor)
                if basis.ions.has_ultrasoft
                else None
            )

            # Calculate transforms to full k-mesh from all reduced k-points:
            ProcessGrid.auxiliary("kb")  # collective warm-up of ProcessGrid/submeshes
            symmetries = basis.grid.symmetries
            k_full = kpoints.mesh
            i_reduced = kpoints.i_reduced.flatten()
            i_sym_arr = kpoints.i_sym.flatten()
            invert_arr = kpoints.invert.flatten()
            self.transforms = [[] for _ in range(kpoints.k.shape[0])]
            for ik, (k_i, transforms_i) in enumerate(zip(kpoints.k, self.transforms)):
                basis_i = basis.single_k(k_i)
                for ik_full in torch.where(i_reduced == ik)[0].tolist():
                    k_full_i = k_full[ik_full]
                    if basis.real_wavefunctions:
                        i_sym, invert = symmetries.i_id, 1
                    else:
                        i_sym = int(i_sym_arr[ik_full].item())
                        invert = int(invert_arr[ik_full].item())
                    basis_full_i = basis.single_k(k_full_i)
                    transform = WavefunctionTransform(
                        symmetries, i_sym, invert, basis_i, 0, basis_full_i, 0
                    )
                    transforms_i.append(transform)
            watch.stop()

        # Compute unfolded projector overlaps for ultrasoft augmentation (depends on C and beta):
        if self.augmentation is not None:
            proj_occ = self.C.proj  # (n_spin, nk_mine, n_proj_s_tot, n_bands_mine)
            proj_list: list[torch.Tensor] = []
            kp_offsets = [0]
            k_div = kpoints.division
            for ik_mine in range(k_div.n_mine):
                ik = k_div.i_start + ik_mine
                coeff_k = self.C.coeff[:, ik_mine]
                for transform in self.transforms[ik]:
                    if transform.is_identity:
                        proj_kp = proj_occ[:, ik_mine]
                    else:
                        beta_dst = basis.ions._get_projectors(
                            transform.basis_dst, full_basis=True
                        )
                        beta_slice = beta_dst.coeff[0, 0, :, 0, transform.dst_index]
                        coeff_p = transform.transform_coeff(coeff_k, skip_index=True)
                        proj_kp = torch.einsum(
                            "pg, sbSg -> spSb", beta_slice.conj(), coeff_p
                        ).flatten(1, 2)
                    proj_list.append(proj_kp)
                kp_offsets.append(len(proj_list))
            n_spin, _, n_proj_s, n_bands_mine = proj_occ.shape
            self.proj_full = (
                torch.stack(proj_list)
                if proj_list
                else torch.empty(
                    (0, n_spin, n_proj_s, n_bands_mine),
                    dtype=torch.cdouble,
                    device=rc.device,
                )
            )
            self.kp_offsets = kp_offsets
        else:
            self.proj_full = None
            self.kp_offsets = None
