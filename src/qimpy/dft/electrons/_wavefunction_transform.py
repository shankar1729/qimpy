from __future__ import annotations

import numpy as np
import torch

from qimpy import rc
from qimpy.math import cis, bmm
from qimpy.symmetries import Symmetries
from . import Basis, Wavefunction


class WavefunctionTransform:
    """Symmetry transformation of :class:`Wavefunction` between two k-points."""

    basis_src: Basis
    ik_src: int
    basis_dst: Basis
    ik_dst: int
    invert: int
    is_identity: bool
    n_src: int
    dst_index: torch.Tensor
    fft_index_dst: torch.Tensor
    phase: torch.Tensor | None
    spinor_rot: torch.Tensor | None

    def __init__(
        self,
        symmetries: Symmetries,
        i_sym: int,
        invert: int,
        basis_src: Basis,
        ik_src: int,
        basis_dst: Basis,
        ik_dst: int,
    ) -> None:
        """Initialize symmetry transform from `(basis_src, ik_src)` to `(basis_dst, ik_dst)`.

        Applies active symmetry `(rot[i_sym], trans[i_sym])` and optional time-reversal
        (`invert = -1`) satisfying `invert * (k_dst @ rot) = k_src` modulo a reciprocal
        lattice vector, matching the convention in :class:`qimpy.lattice.Kmesh`.
        """
        assert invert in (-1, 1)
        assert basis_src.grid.shape == basis_dst.grid.shape
        assert basis_src.n_spinor == basis_dst.n_spinor
        self.basis_src = basis_src
        self.ik_src = ik_src
        self.basis_dst = basis_dst
        self.ik_dst = ik_dst
        self.invert = invert

        rot = symmetries.rot[i_sym]
        rot_inv = torch.linalg.inv(rot).round().to(torch.double)
        k_src = basis_src.k[ik_src]
        k_dst = basis_dst.k[ik_dst]
        k_mapped = invert * (k_src @ rot_inv)
        offset = torch.round(k_mapped - k_dst).to(torch.long)
        err = float((k_mapped - k_dst - offset).abs().max().item())
        if err >= symmetries.tolerance:
            raise ValueError(
                f"k-points {k_src.tolist()} and {k_dst.tolist()} not related "
                f"by symmetry {i_sym} (invert={invert}): residual {err:.3e}"
            )

        self.n_src = int(basis_src.n[ik_src].item())
        n_dst = int(basis_dst.n[ik_dst].item())
        trans = symmetries.trans[i_sym]

        # Bypass indexing for identity transformation:
        self.is_identity = (
            bool((rot == torch.eye(3, device=rot.device)).all().item())
            and (invert == 1)
            and not bool((trans.abs() > symmetries.tolerance).any().item())
            and not bool(offset.any().item())
            and (self.n_src == n_dst)
        )
        if self.is_identity:
            self.fft_index_dst = basis_dst.fft_index[ik_dst, : self.n_src]
            self.phase = None
            self.spinor_rot = None
            return
        if basis_src.real_wavefunctions or basis_dst.real_wavefunctions:
            raise NotImplementedError(
                "Non-trivial symmetry transform requires complex wavefunctions"
            )

        # Map active source plane waves into destination basis:
        iG_src = basis_src.iG[ik_src, : self.n_src]
        iG_dst = invert * bmm(iG_src, rot_inv.to(iG_src.dtype)) + offset[None, :]
        shape = torch.tensor(basis_dst.grid.shape, dtype=torch.long, device=rc.device)
        strides = torch.tensor(
            [int(shape[1] * shape[2]), int(shape[2]), 1],
            dtype=torch.long,
            device=rc.device,
        )
        grid_index_dst = bmm(iG_dst % shape, strides)
        self.fft_index_dst = grid_index_dst
        grid_to_basis = torch.full(
            (int(shape.prod()),), -1, dtype=torch.long, device=rc.device
        )
        grid_to_basis[basis_dst.fft_index[ik_dst, :n_dst]] = torch.arange(
            n_dst, dtype=torch.long, device=rc.device
        )
        self.dst_index = grid_to_basis[grid_index_dst]
        assert int(self.dst_index.min().item()) >= 0

        # Non-symmorphic translation phase exp(-2 pi i (G_dst + k_dst) . trans):
        if bool((trans.abs() > symmetries.tolerance).any().item()):
            self.phase = cis(
                (-2.0 * np.pi) * ((iG_dst.to(torch.double) + k_dst[None, :]) @ trans)
            )
        else:
            self.phase = None

        # Spinor rotation (and time-reversal i*sigma_y when invert == -1):
        if basis_src.n_spinor == 2:
            U_spin = symmetries.rot_spinor[i_sym]
            if invert == -1:
                T_spin = torch.tensor(
                    [[0.0, -1.0], [1.0, 0.0]], dtype=torch.cdouble, device=rc.device
                )
                U_spin = U_spin @ T_spin
            self.spinor_rot = U_spin
        else:
            self.spinor_rot = None

    def transform_coeff(
        self,
        coeff_src: torch.Tensor,
        coeff_dst: torch.Tensor | None = None,
        *,
        skip_index: bool = False,
    ) -> torch.Tensor:
        """Transform `coeff_src` `(..., n_spinor, n_basis_src)` to `basis_dst` layout.
        If `skip_index` is True, apply conjugation, spinor rotation, and translation
        phase without scattering to `basis_dst` indices (for use with `fft_index_dst`).
        """
        assert not (skip_index and (coeff_dst is not None))
        coeff = coeff_src[..., : self.n_src]
        if self.is_identity:
            if skip_index or (
                (coeff_dst is None) and (self.n_src == self.basis_dst.n_tot)
            ):
                return coeff
            if coeff_dst is None:
                coeff_dst = torch.zeros(
                    (*coeff.shape[:-1], self.basis_dst.n_tot),
                    dtype=coeff.dtype,
                    device=coeff.device,
                )
            elif self.n_src < self.basis_dst.n_tot:
                coeff_dst.zero_()
            coeff_dst[..., : self.n_src] = coeff
            return coeff_dst
        if self.invert == -1:
            coeff = coeff.conj()
        if self.spinor_rot is not None:
            coeff = torch.einsum("UV, ...Vb -> ...Ub", self.spinor_rot, coeff)
        if self.phase is not None:
            coeff = coeff * self.phase
        if skip_index:
            return coeff
        if coeff_dst is None:
            coeff_dst = torch.zeros(
                (*coeff.shape[:-1], self.basis_dst.n_tot),
                dtype=coeff.dtype,
                device=coeff.device,
            )
        else:
            coeff_dst.zero_()
        coeff_dst[..., self.dst_index] = coeff
        return coeff_dst

    def __call__(self, C_src: Wavefunction) -> Wavefunction:
        """Transform k-point `ik_src` of `C_src` into a `Wavefunction` on `basis_dst`."""
        assert (C_src.band_division is not None) or (
            self.basis_src.division.n_procs == 1
        )
        assert (C_src.band_division is not None) or (
            self.basis_dst.division.n_procs == 1
        )
        C_dst = Wavefunction(
            self.basis_dst,
            band_division=C_src.band_division,
            n_bands=C_src.n_bands(),
            n_spins=C_src.coeff.shape[0],
            n_spinor=C_src.coeff.shape[3],
        )
        self.transform_coeff(C_src.coeff[:, self.ik_src], C_dst.coeff[:, self.ik_dst])
        C_dst._proj_invalidate()
        return C_dst
