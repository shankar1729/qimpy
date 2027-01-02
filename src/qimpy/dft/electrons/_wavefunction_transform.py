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
    src_index: torch.Tensor | None
    src_conj: torch.Tensor | None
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
        *,
        allow_basis_change: bool = False,
    ) -> None:
        """Initialize symmetry transform from `(basis_src, ik_src)` to `(basis_dst, ik_dst)`.

        Applies active symmetry `(rot[i_sym], trans[i_sym])` and optional time-reversal
        (`invert = -1`) satisfying `invert * (k_dst @ rot) = k_src` modulo a reciprocal
        lattice vector, matching the convention in :class:`qimpy.lattice.Kmesh`.
        If `allow_basis_change` is True, drop modes outside `basis_dst` and support
        different FFT grid shapes or real/complex representations.
        """
        assert invert in (-1, 1)
        if not allow_basis_change:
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

        # Bypass indexing for identity when source and destination bases are identical:
        self.is_identity = (
            bool((rot == torch.eye(3, device=rot.device)).all().item())
            and (invert == 1)
            and not bool((trans.abs() > symmetries.tolerance).any().item())
            and not bool(offset.any().item())
            and (self.n_src == n_dst)
            and (basis_src.grid.shape == basis_dst.grid.shape)
            and (basis_src.real_wavefunctions == basis_dst.real_wavefunctions)
            and (
                (not allow_basis_change)
                or bool(
                    torch.equal(
                        basis_src.iG[ik_src, : self.n_src],
                        basis_dst.iG[ik_dst, :n_dst],
                    )
                )
            )
        )
        if self.is_identity:
            self.src_index = None
            self.src_conj = None
            self.fft_index_dst = basis_dst.fft_index[ik_dst, : self.n_src]
            self.phase = None
            self.spinor_rot = None
            return
        if (not allow_basis_change) and (
            basis_src.real_wavefunctions or basis_dst.real_wavefunctions
        ):
            raise NotImplementedError(
                "Non-trivial symmetry transform requires complex wavefunctions"
            )

        # Build source G-vectors (expanding Hermitian conjugates for real source):
        iG_src_raw = basis_src.iG[ik_src, : self.n_src]
        src_raw_idx = torch.arange(self.n_src, dtype=torch.long, device=rc.device)
        if basis_src.real_wavefunctions:
            neg_sel = torch.where(iG_src_raw[:, 2] > 0)[0]
            iG_src = torch.cat((iG_src_raw, -iG_src_raw[neg_sel]), dim=0)
            src_raw_idx = torch.cat((src_raw_idx, neg_sel), dim=0)
            src_conj: torch.Tensor | None = torch.cat(
                (
                    torch.zeros(self.n_src, dtype=torch.bool, device=rc.device),
                    torch.ones(len(neg_sel), dtype=torch.bool, device=rc.device),
                ),
                dim=0,
            )
        else:
            iG_src = iG_src_raw
            src_conj = None

        # Map active source plane waves into destination basis:
        iG_dst = invert * bmm(iG_src, rot_inv.to(iG_src.dtype)) + offset[None, :]
        space_dst = "H" if basis_dst.real_wavefunctions else "G"
        grid_shape_dst = torch.tensor(
            (
                basis_dst.grid.shapeH
                if basis_dst.real_wavefunctions
                else basis_dst.grid.shape
            ),
            dtype=torch.long,
            device=rc.device,
        )
        strides = torch.tensor(
            [int(grid_shape_dst[1] * grid_shape_dst[2]), int(grid_shape_dst[2]), 1],
            dtype=torch.long,
            device=rc.device,
        )
        wrapped_dst = torch.stack(
            (
                iG_dst[:, 0] % grid_shape_dst[0],
                iG_dst[:, 1] % grid_shape_dst[1],
                iG_dst[:, 2] % grid_shape_dst[2],
            ),
            dim=-1,
        )
        grid_index_dst = bmm(wrapped_dst, strides)
        grid_to_basis = torch.full(
            (int(grid_shape_dst.prod()),), -1, dtype=torch.long, device=rc.device
        )
        grid_to_basis[basis_dst.fft_index[ik_dst, :n_dst]] = torch.arange(
            n_dst, dtype=torch.long, device=rc.device
        )
        dst_basis_index = grid_to_basis[grid_index_dst]
        if allow_basis_change:
            mesh_dst = basis_dst.grid.get_mesh(space_dst, mine=False).reshape(-1, 3)
            # Filter both unwrapped FFT box bounds (prevent wrap aliasing) and KE sphere:
            in_grid = (mesh_dst[grid_index_dst] == iG_dst).all(dim=-1)
            in_sphere = dst_basis_index >= 0
            valid = in_grid & in_sphere
            self.src_index = src_raw_idx[valid]
            self.src_conj = None if (src_conj is None) else src_conj[valid]
            self.dst_index = dst_basis_index[valid]
            self.fft_index_dst = grid_index_dst[valid]
            iG_dst = iG_dst[valid]
        else:
            assert int(dst_basis_index.min().item()) >= 0
            self.src_index = None
            self.src_conj = None
            self.dst_index = dst_basis_index
            self.fft_index_dst = grid_index_dst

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

        # Gather active source modes (expanding Hermitian conjugates if needed):
        if self.src_index is None:
            coeff = coeff_src[..., : self.n_src]
        else:
            coeff = coeff_src[..., self.src_index]
            if self.src_conj is not None:
                coeff = torch.where(self.src_conj, coeff.conj(), coeff)

        # Fast path when source and destination bases and symmetries match identically:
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

        # Apply time-reversal conjugation, spinor rotation, and translation phase:
        if self.invert == -1:
            coeff = coeff.conj()
        if self.spinor_rot is not None:
            coeff = torch.einsum("UV, ...Vb -> ...Ub", self.spinor_rot, coeff)
        if self.phase is not None:
            coeff = coeff * self.phase
        if skip_index:
            return coeff

        # Scatter transformed coefficients into destination basis layout:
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
