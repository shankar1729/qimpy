from __future__ import annotations
from typing import NamedTuple
import math

import numpy as np
import torch
import torch.distributed as dist

from qimpy import rc
from qimpy.grid import FieldC, FieldG, FieldH, FieldR, Grid
from qimpy.mpi import get_block_slices
from qimpy.profiler import StopWatch
from ... import Wavefunction, WavefunctionTransform
from ._occupied import Occupied, Other


def apply(
    occupied: Occupied,
    C: Wavefunction,
    *,
    f: torch.Tensor | None,
    accumulate_HC: Wavefunction | None,
    scale_factor: float,
    f_cut: float,
    fft_block_size: int = 0,
    need_stress: bool = False,
    accumulate_pos: torch.Tensor | None = None,
    accumulate_proj: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Evaluate EXX energy (when `f` is set) and/or apply `HC += V_x C`.
    Note that two sets of `C` and `f` are involved that could differ in general.
    The one in `occupied` belongs to a k-mesh (and can be BZ-integrated),
    while the one passed in here could be the same, or could even be on a different
    set of k-points, including a Kpath for band structure calculations.
    Within the implementation below, quantities for the mesh version are suffixed
    by `_occ`, while quantities corresponding to `C` and `f` above are unsuffixed.
    """
    watch = StopWatch(f"ExactExchange.apply{'(stress)' if need_stress else ''}")
    # Parameters corresponding to `C` and `f`:
    basis = C.basis
    kpoints = basis.kpoints
    k_div = kpoints.division
    grid = basis.grid
    real_wf = basis.real_wavefunctions
    need_split_basis = (C.band_division is None) and (basis.division.n_procs > 1)
    C_split = C.split_bands().wait() if need_split_basis else C
    HC_split = C_split.zeros_like() if accumulate_HC is not None else None
    n_spin, nk, n_bands, n_spinor, _ = C_split.coeff.shape
    block_size = _get_fft_block_size(fft_block_size, n_spin, grid.shape)

    # Occupied mesh (could be different k-points/real_wf, but grid shape must agree):
    basis_occ = occupied.C.basis
    kpoints_occ = basis_occ.kpoints
    k_div_occ = kpoints_occ.division
    assert basis_occ.grid.shape == grid.shape
    coeff_occ = occupied.C.coeff.contiguous()
    f_occ = occupied.f.contiguous()
    n_bands_occ, _, n_basis_occ = coeff_occ.shape[2:]
    group = occupied.group
    aug = occupied.augmentation
    n_kp_occ = 0 if (occupied.proj_full is None) else int(occupied.proj_full.shape[0])
    proj_split = (
        None if (aug is None) else (C_split.proj if need_split_basis else C.proj)
    )
    if accumulate_proj is not None:
        assert (accumulate_HC is None) and (proj_split is not None)
        HC_proj: torch.Tensor | None = accumulate_proj
    elif (proj_split is None) or (HC_split is None):
        HC_proj = None
    else:
        HC_proj = torch.zeros_like(proj_split)
    pos_grad = (
        torch.zeros_like(accumulate_pos) if (accumulate_pos is not None) else None
    )

    # Collect owned sizes of coeff_occ on all processes:
    sizes_occ = torch.tensor(
        [
            [
                k_div_occ.i_start,
                k_div_occ.i_stop,
                n_bands_occ,
                n_basis_occ,
                n_kp_occ,
            ]
        ],
        dtype=torch.long,
        device=rc.device,
    )
    sizes_occ_all = torch.empty((group.size(), 5), dtype=torch.long, device=rc.device)
    dist.all_gather_into_tensor(sizes_occ_all, sizes_occ, group=group)

    # Loop over `other` = portion of `occupied` belonging to `j_process`:
    EXX = torch.tensor(0.0, dtype=torch.double, device=rc.device)
    lattice_grad = (
        torch.zeros((3, 3), dtype=torch.double, device=rc.device)
        if need_stress
        else None
    )
    apply_block = _ApplyBlock(
        occupied,
        f_cut=f_cut,
        scale_factor=scale_factor,
        block_size=block_size,
        real_wf=real_wf,
        EXX=EXX,
        lattice_grad=lattice_grad,
        pos_grad=pos_grad,
    )
    for j_process, sizes_other in enumerate(sizes_occ_all.tolist()):
        (
            ik_other_start,
            ik_other_stop,
            n_bands_other,
            n_basis_other,
            n_kp_other,
        ) = sizes_other
        nk_other = ik_other_stop - ik_other_start
        if not (nk_other and n_bands_other and n_basis_other):
            continue

        # Make other C, f (and unfolded projections if USPP) available on all processes:
        if group.rank() == j_process:
            coeff_other = coeff_occ
            f_other = f_occ
            proj_other = (
                None
                if (occupied.proj_full is None)
                else occupied.proj_full.contiguous()
            )
        else:
            dims = (n_spin, nk_other, n_bands_other, n_spinor, n_basis_other)
            coeff_other = torch.empty(dims, dtype=coeff_occ.dtype, device=rc.device)
            f_other = torch.empty(dims[:3], dtype=f_occ.dtype, device=rc.device)
            if occupied.proj_full is not None:
                n_proj_s = occupied.proj_full.shape[2]
                proj_other = torch.empty(
                    (n_kp_other, n_spin, n_proj_s, n_bands_other),
                    dtype=occupied.proj_full.dtype,
                    device=rc.device,
                )
            else:
                proj_other = None
        coeff_other_view = torch.view_as_real(coeff_other)  # broadcast needs real
        dist.broadcast(coeff_other_view, group=group, group_src=j_process)
        dist.broadcast(f_other, group=group, group_src=j_process)
        if proj_other is not None:
            if n_kp_other:
                dist.broadcast(
                    torch.view_as_real(proj_other), group=group, group_src=j_process
                )
            kp_offsets_other = [0]
            for ik_o in range(ik_other_start, ik_other_stop):
                kp_offsets_other.append(
                    kp_offsets_other[-1] + len(occupied.transforms[ik_o])
                )
        else:
            kp_offsets_other = None
        other = Other(
            coeff_other, f_other, ik_other_start, proj_other, kp_offsets_other
        )
        other_plan = apply_block.prepare_other(other)

        for ik_mine in range(nk):
            ik = k_div.i_start + ik_mine
            k = kpoints.k[ik]
            wk = float(kpoints.wk[ik])
            fft_index = basis.fft_index[ik_mine]
            n_bands_active = n_bands
            if (f is not None) and (accumulate_HC is None):
                if not (n_bands_active := _count_active_bands(f[:, ik_mine], f_cut)):
                    continue

            # Loop over block of bands of (C, f):
            for b_slice in get_block_slices(n_bands_active, block_size):
                coeff_slice = C_split.coeff[:, ik_mine, b_slice].transpose(0, 1)
                Ipsi = _band_ifft(grid, coeff_slice, fft_index, real_wf)
                f_b = None if f is None else f[:, ik_mine, b_slice]
                IHpsi = None if HC_split is None else torch.zeros_like(Ipsi)
                proj_slices = (slice(None), ik_mine, slice(None), b_slice)
                proj_b = None if (proj_split is None) else proj_split[proj_slices]
                HC_proj_b = None if (HC_proj is None) else HC_proj[proj_slices]
                apply_block(other_plan, k, wk, Ipsi, f_b, IHpsi, proj_b, HC_proj_b)
                if IHpsi is not None:
                    assert HC_split is not None
                    FieldSpace_C = FieldR if real_wf else FieldC
                    Hpsi_data = (~FieldSpace_C(grid, data=IHpsi)).data.flatten(-3)
                    Hcoeff = Hpsi_data[:, :, :, fft_index].transpose(0, 1)
                    HC_split.coeff[:, ik_mine, b_slice] += Hcoeff

    if accumulate_HC is not None:
        assert HC_split is not None
        if HC_proj is not None:
            HC_split += C_split.beta @ HC_proj
        HC_result = HC_split.split_basis().wait() if need_split_basis else HC_split
        HC_result.constrain()
        accumulate_HC += HC_result

    if f is not None:
        dist.all_reduce(EXX, group=group)
    if lattice_grad is not None:
        dist.all_reduce(lattice_grad, group=group)
    if pos_grad is not None:
        assert accumulate_pos is not None
        dist.all_reduce(pos_grad, group=group)
        accumulate_pos += pos_grad
    watch.stop()
    return EXX, lattice_grad


class _ApplyBlock:
    """Callable evaluating EXX contributions for one real-space `(b_slice, k)` block."""

    def __init__(
        self,
        occupied: Occupied,
        *,
        f_cut: float,
        scale_factor: float,
        block_size: int,
        real_wf: bool,
        EXX: torch.Tensor,
        lattice_grad: torch.Tensor | None,
        pos_grad: torch.Tensor | None,
    ) -> None:
        self.occupied = occupied
        self.aug = occupied.augmentation
        self.kernel = occupied.kernel
        self.grid = occupied.C.basis.grid
        self.inv_volume = 1.0 / self.grid.lattice.volume
        self.f_cut = f_cut
        self.block_size = block_size
        self.real_wf_occ = occupied.C.basis.real_wavefunctions
        is_complex_pair = not (real_wf and self.real_wf_occ)
        self.FieldSpace: type[FieldR | FieldC] = FieldC if is_complex_pair else FieldR
        self.FieldRecip: type[FieldG | FieldH] = FieldG if is_complex_pair else FieldH
        self.prefac_H = -scale_factor * occupied.wk_full
        self.w_spin = occupied.w_spin
        self.EXX = EXX
        self.lattice_grad = lattice_grad
        self.pos_grad = pos_grad
        self.need_geom = (lattice_grad is not None) or (pos_grad is not None)

    def prepare_other(self, other: Other) -> _OtherPlan:
        """Build full-mesh k-point transform plan for an occupied chunk."""
        kp_entries: list[_KPointEntry] = []
        for ik_other, f_other_i in enumerate(other.f.transpose(0, 1)):
            if not (n_active := _count_active_bands(f_other_i, self.f_cut)):
                continue
            i_kp_base = 0 if (other.kp_offsets is None) else other.kp_offsets[ik_other]
            for i_tr, transform in enumerate(
                self.occupied.transforms[other.ik_start + ik_other]
            ):
                kp_entries.append(
                    _KPointEntry(
                        ik_other=ik_other,
                        n_active_bands=n_active,
                        transform=transform,
                        i_kp_other=i_kp_base + i_tr,
                    )
                )
        return _OtherPlan(other=other, kp_entries=kp_entries)

    def __call__(
        self,
        other_plan: _OtherPlan,
        k: torch.Tensor,
        wk: float,
        Ipsi: torch.Tensor,
        f: torch.Tensor | None,
        IHpsi: torch.Tensor | None,
        proj: torch.Tensor | None,
        HC_proj: torch.Tensor | None,
    ) -> None:
        """Apply exact exchange to one real-space `b1` block against `other_plan`."""
        other, kp_entries = other_plan
        coeff_other, f_other, _, proj_other, _ = other
        aug = self.aug
        aug_active = (aug is not None) and (proj is not None)
        P_list = aug.prepare_proj(proj) if aug_active else None
        prefac_E = 0.5 * self.prefac_H * self.w_spin * wk
        Ipsi_by_V = self.inv_volume * Ipsi
        need_V = (
            (f is not None)
            or (IHpsi is not None)
            or (aug_active and ((HC_proj is not None) or self.need_geom))
        )

        # Loop over full-mesh kp (k') and occupied band blocks bp (b'):
        for kp_entry in kp_entries:
            kp = kp_entry.transform.basis_dst.k[0]
            delta_k = tuple((k - kp).tolist())

            for bp_slice in get_block_slices(kp_entry.n_active_bands, self.block_size):
                fp = f_other[:, kp_entry.ik_other, bp_slice]
                coeff_p = kp_entry.transform.transform_coeff(
                    coeff_other[:, kp_entry.ik_other, bp_slice], skip_index=True
                )
                Ipsi_p = _band_ifft(
                    self.grid,
                    coeff_p.transpose(0, 1),
                    kp_entry.transform.fft_index_dst,
                    self.real_wf_occ,
                )

                # Compute pair density `n_tot` in real or reciprocal space:
                Ipsi_cur = (
                    Ipsi_by_V.to(Ipsi_p.dtype)
                    if (Ipsi_p.is_complex() and not Ipsi_by_V.is_complex())
                    else Ipsi_by_V
                )
                if Ipsi_by_V.is_complex() and not Ipsi_p.is_complex():
                    Ipsi_p = Ipsi_p.to(Ipsi_by_V.dtype)
                In = torch.einsum("asSxyz, bsSxyz -> absxyz", Ipsi_cur, Ipsi_p.conj())
                n_pair: FieldR | FieldC = self.FieldSpace(self.grid, data=In)
                if P_list is not None:
                    # Augment pair density based on projections:
                    assert (aug is not None) and (proj_other is not None)
                    P_list_p: list[torch.Tensor] | None = aug.prepare_proj(
                        proj_other[kp_entry.i_kp_other, :, :, bp_slice]
                    )
                    assert P_list_p is not None
                    if self.kernel.embedder is None:
                        # Stay in real space for non-embedded kernels:
                        n_tot: FieldR | FieldC | FieldH | FieldG = ~n_pair
                        aug.augment(n_tot, P_list, P_list_p, delta_k)
                    else:
                        # Switch to reciprocal space for embedded kernels (reduce FFTs):
                        n_aug_tilde: FieldH | FieldG = self.FieldRecip(
                            self.grid, shape_batch=In.shape[:3]
                        )
                        aug.augment(n_aug_tilde, P_list, P_list_p, delta_k)
                        n_tot = n_pair + (~n_aug_tilde)
                else:
                    P_list_p = None
                    n_tot = n_pair

                # Evaluate energy, needed Hamiltonian, projector and geometry gradients:
                if need_V:
                    V_tot = self.kernel(n_tot, delta_k)
                    if f is not None:
                        E_pair = (n_tot ^ V_tot).real
                        self.EXX += prefac_E * torch.einsum(
                            "sa, sb, abs ->", f, fp, E_pair
                        )
                    if IHpsi is not None:
                        V_real = (~V_tot) if V_tot.is_tilde else V_tot
                        _accumulate_soft_IHpsi(IHpsi, V_real, Ipsi_p, fp, self.prefac_H)
                    if (P_list is not None) and (
                        (HC_proj is not None) or self.need_geom
                    ):
                        # Augmentation contribution to projector and geometry gradients:
                        assert (aug is not None) and (P_list_p is not None)
                        V_tilde: FieldH | FieldG = V_tot if V_tot.is_tilde else ~V_tot
                        if HC_proj is not None:
                            aug.accumulate_proj_grad(
                                V_tilde, P_list_p, fp, self.prefac_H, HC_proj, delta_k
                            )
                        if self.need_geom:
                            assert f is not None
                            aug.accumulate_geometry_grad(
                                V_tilde,
                                P_list,
                                P_list_p,
                                f,
                                fp,
                                prefac_E,
                                delta_k,
                                pos_grad=self.pos_grad,
                                lattice_grad=self.lattice_grad,
                            )
                if self.lattice_grad is not None:
                    assert f is not None
                    S_pair = self.kernel.stress(n_tot, n_tot, delta_k)
                    self.lattice_grad += prefac_E * torch.einsum(
                        "sa, sb, ijabs -> ij", f, fp, S_pair
                    )


def _get_fft_block_size(
    fft_block_size: int, n_spin: int, grid_shape: tuple[int, ...]
) -> int:
    """Return configured `fft_block_size` or heuristic based on pair-grid size."""
    if fft_block_size:
        return fft_block_size
    target_elems = 16_000_000 if rc.use_accelerator else 500_000
    return max(1, math.isqrt(max(1, target_elems // (n_spin * math.prod(grid_shape)))))


def _count_active_bands(f: torch.Tensor, f_cut: float) -> int:
    active = torch.where((f > f_cut).any(dim=0))[0]
    if not active.numel():
        return 0
    return int(active[-1].item()) + 1  # f in descending order


def _accumulate_soft_IHpsi(
    IHpsi: torch.Tensor,
    V_pair: FieldR | FieldC,
    Ipsi_p: torch.Tensor,
    fp: torch.Tensor,
    prefac_H: float,
) -> None:
    """Accumulate soft pair-potential application onto real-space `IHpsi`."""
    dIHpsi = torch.einsum(
        "absxyz, bsSxyz -> asSxyz",
        V_pair.data,
        Ipsi_p * (prefac_H * fp.T[:, :, None, None, None, None]),
    )
    if not IHpsi.is_complex() and dIHpsi.is_complex():
        dIHpsi = dIHpsi.real
    IHpsi += dIHpsi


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


class _KPointEntry(NamedTuple):
    """One unfolded k'-mesh partner entry in an exact-exchange block."""

    ik_other: int
    n_active_bands: int
    transform: WavefunctionTransform
    i_kp_other: int


class _OtherPlan(NamedTuple):
    """Broadcasted occupied chunk and its unfolded `k'`-mesh transforms."""

    other: Other
    kp_entries: list[_KPointEntry]
