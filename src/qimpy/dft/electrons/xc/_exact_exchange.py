from __future__ import annotations

import math

import numpy as np
import torch
import torch.distributed as dist

from qimpy import TreeNode, dft, rc
from qimpy.grid import FieldC, FieldR, Grid
from qimpy.io import CheckpointContext, CheckpointPath
from qimpy.lattice import Kmesh
from qimpy.mpi import ProcessGrid, get_block_slices
from qimpy.profiler import StopWatch
from .. import Wavefunction, WavefunctionTransform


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


def _spherical_kernel(Rc: float, q: torch.Tensor, Gbasis: torch.Tensor) -> torch.Tensor:
    """Compute spherically truncated Coulomb kernel `4*pi*(1 - cos(q*Rc))/q^2`."""
    q_cart = q @ Gbasis.T
    q_norm = q_cart.square().sum(dim=-1).sqrt()
    return (2.0 * np.pi * (Rc**2)) * torch.sinc(q_norm * (Rc / (2.0 * np.pi))).square()


class ExactExchange(TreeNode):
    """Exact (Fock) exchange functional (spherical truncated kernel)."""

    scale_factor: float  #: Exact-exchange mixing weight (`a_xx`)
    fft_block_size: int  #: Block size for band FFTs (0 selects automatically)
    _C_occ: Wavefunction | None
    _f_occ: torch.Tensor | None
    _w_spin: int
    _group: dist.ProcessGroup | None
    _unfold_basis: dft.electrons.Basis | None
    _unfold_kpoints: Kmesh | None
    _unfold: list[
        list[tuple[torch.Tensor, dft.electrons.Basis, WavefunctionTransform | None]]
    ]

    def __init__(
        self,
        *,
        scale_factor: float = 0.0,
        fft_block_size: int = 0,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize exact exchange parameters.

        Parameters
        ----------
        scale_factor
            :yaml:`Mixing weight of exact exchange.`
        fft_block_size
            :yaml:`Number of bands per FFT block (0 selects automatically).`
        """
        super().__init__()
        self.scale_factor = float(scale_factor)
        self.fft_block_size = int(fft_block_size)
        self._C_occ = None
        self._f_occ = None
        self._w_spin = 1
        self._group = None
        self._unfold_basis = None
        self._unfold_kpoints = None
        self._unfold = []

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
        """Cache occupied `(C_occ, f_occ)` from `system.electrons` for exchange."""
        if not self.scale_factor:
            return
        el = system.electrons
        basis = el.basis
        kpoints = basis.kpoints
        assert isinstance(kpoints, Kmesh)
        n_bands = el.fillings.n_bands
        C_occ = el.C[:, :, :n_bands]
        C_occ_split = C_occ if C_occ.band_division else C_occ.split_bands().wait()
        b_div = C_occ_split.band_division
        b_slice = slice(None) if b_div is None else slice(b_div.i_start, b_div.i_stop)
        self._C_occ = C_occ_split
        self._f_occ = el.fillings.f[:, :, b_slice]
        self._w_spin = el.w_spin
        self._group = el.group
        self._setup_unfold(basis)

    def _setup_unfold(self, occ_basis: dft.electrons.Basis) -> None:
        """Cache symmetry unfolding `(k2', basis_k2', transform)` per reduced `k2`."""
        kpoints = occ_basis.kpoints
        assert isinstance(kpoints, Kmesh)
        if (self._unfold_basis is occ_basis) and (self._unfold_kpoints is kpoints):
            return
        # Ensure auxiliary single-k ProcessGrid/submeshes are warmed collectively:
        ProcessGrid.auxiliary("kb")
        symmetries = occ_basis.grid.symmetries
        eye3 = torch.eye(3, dtype=symmetries.rot.dtype, device=rc.device)
        grids1d = [
            (kpoints.offset[i] + torch.arange(kpoints.size[i], device=rc.device))
            / kpoints.size[i]
            for i in range(3)
        ]
        k_full = (
            torch.stack(torch.meshgrid(*tuple(grids1d), indexing="ij")).view(3, -1).T
        )
        k_full -= torch.floor(0.5 + k_full)
        i_reduced = kpoints.i_reduced.flatten()
        i_sym_arr = kpoints.i_sym.flatten()
        invert_arr = kpoints.invert.flatten()

        unfold: list[
            list[tuple[torch.Tensor, dft.electrons.Basis, WavefunctionTransform | None]]
        ] = [[] for _ in range(kpoints.k.shape[0])]
        for ik2 in range(kpoints.k.shape[0]):
            k2 = kpoints.k[ik2]
            basis_k2 = occ_basis.single_k(k2)
            for ik_full in torch.where(i_reduced == ik2)[0].tolist():
                i_sym = int(i_sym_arr[ik_full].item())
                invert = int(invert_arr[ik_full].item())
                k2p = k_full[ik_full]
                basis_k2p = occ_basis.single_k(k2p)
                is_identity = (
                    bool((symmetries.rot[i_sym] == eye3).all().item())
                    and not bool(
                        (symmetries.trans[i_sym].abs() > symmetries.tolerance)
                        .any()
                        .item()
                    )
                    and (invert == 1)
                    and not bool(torch.round(k2 - k2p).any().item())
                )
                xform = (
                    None
                    if is_identity
                    else WavefunctionTransform(
                        symmetries, i_sym, invert, basis_k2, 0, basis_k2p, 0
                    )
                )
                unfold[ik2].append((k2p, basis_k2p, xform))
        self._unfold_basis = occ_basis
        self._unfold_kpoints = kpoints
        self._unfold = unfold

    def update_potential(self, system: dft.System, requires_grad: bool = True) -> None:
        pass

    def update_energy(self, system: dft.System) -> None:
        """Compute exact-exchange energy `EXX` from cached `(C_occ, f_occ)`."""
        if not self.scale_factor:
            return
        assert (self._C_occ is not None) and (self._f_occ is not None)
        system.energy["EXX"] = self._apply(
            self._C_occ, f_in=self._f_occ, accumulate_HC=None
        ).detach()

    def add_hamiltonian(self, C: Wavefunction, HC: Wavefunction) -> None:
        """Apply exact-exchange Hamiltonian to `C`, accumulating into `HC`."""
        if not self.scale_factor:
            return
        self._apply(C, f_in=None, accumulate_HC=HC)

    def accumulate_geometry_grad(
        self, system: dft.System, C_occ: Wavefunction, wf: torch.Tensor
    ) -> None:
        """Validate geometry gradients (exact exchange has no ionic-position term)."""
        if self.scale_factor and system.lattice.requires_grad:
            raise NotImplementedError("ExactExchange lattice stress")

    def _apply(
        self,
        C_in: Wavefunction,
        *,
        f_in: torch.Tensor | None,
        accumulate_HC: Wavefunction | None,
    ) -> torch.Tensor:
        """Evaluate EXX energy (when `f_in` is set) and/or apply `V_x` to `C_in`."""
        assert (self._C_occ is not None) and (self._f_occ is not None)
        assert self._group is not None
        watch = StopWatch("ExactExchange.apply")

        basis = C_in.basis
        occ_basis = self._C_occ.basis
        grid = basis.grid
        assert occ_basis.grid is grid
        real_wf = basis.real_wavefunctions
        FieldSpace = FieldR if real_wf else FieldC
        in_kpoints = basis.kpoints
        occ_kpoints = occ_basis.kpoints
        assert isinstance(occ_kpoints, Kmesh)
        nk_full = int(np.prod(occ_kpoints.size))
        G = grid.get_mesh("H" if real_wf else "G")
        Rc = (3.0 * grid.lattice.volume * nk_full / (4.0 * np.pi)) ** (1.0 / 3)

        need_split_basis = (C_in.band_division is None) and (basis.division.n_procs > 1)
        C_in_split = C_in.split_bands().wait() if need_split_basis else C_in
        HC_split = C_in_split.zeros_like() if accumulate_HC is not None else None

        n_spin, nk_in, n_bands_in, n_spinor, _ = C_in_split.coeff.shape
        block_size = self._get_fft_block_size(n_spin, grid.shape)
        in_k_div = in_kpoints.division
        occ_k_div = occ_kpoints.division
        occ_coeff = self._C_occ.coeff.contiguous()
        occ_f = self._f_occ.contiguous()
        n_bands_occ, _, n_basis_occ = occ_coeff.shape[2:]
        group = self._group

        EXX = torch.tensor(0.0, dtype=torch.double, device=rc.device)
        i_sizes = torch.tensor(
            [occ_k_div.i_start, occ_k_div.i_stop, n_bands_occ, n_basis_occ],
            dtype=torch.long,
            device=rc.device,
        )
        for j_process in range(group.size()):
            j_sizes = (
                i_sizes if j_process == group.rank() else torch.empty_like(i_sizes)
            )
            dist.broadcast(j_sizes, group=group, group_src=j_process)
            k_other_start, k_other_stop, n_bands_other, n_basis_other = j_sizes.tolist()
            nk_other = k_other_stop - k_other_start
            if not (nk_other and n_bands_other and n_basis_other):
                continue

            if group.rank() == j_process:
                C_other = occ_coeff
                f_other = occ_f
            else:
                C_other = torch.empty(
                    (n_spin, nk_other, n_bands_other, n_spinor, n_basis_other),
                    dtype=occ_coeff.dtype,
                    device=rc.device,
                )
                f_other = torch.empty(
                    (n_spin, nk_other, n_bands_other),
                    dtype=occ_f.dtype,
                    device=rc.device,
                )
            dist.broadcast(
                torch.view_as_real(C_other), group=group, group_src=j_process
            )
            dist.broadcast(f_other, group=group, group_src=j_process)

            other = (C_other, f_other, k_other_start)
            for ik1_mine in range(nk_in):
                ik1 = in_k_div.i_start + ik1_mine
                k1 = in_kpoints.k[ik1]
                w_k1 = float(in_kpoints.wk[ik1])
                fft_k1 = basis.fft_index[ik1_mine]
                if (f_in is not None) and (accumulate_HC is None):
                    active_b1 = torch.where(f_in[:, ik1_mine].any(dim=0))[0]
                    if not active_b1.numel():
                        continue
                    b1_blocks: list[slice | torch.Tensor] = [
                        active_b1[s]
                        for s in get_block_slices(len(active_b1), block_size)
                    ]
                else:
                    b1_blocks = list(get_block_slices(n_bands_in, block_size))

                for b1_idx in b1_blocks:
                    Ipsi_k1 = _band_ifft(
                        grid,
                        C_in_split.coeff[:, ik1_mine, b1_idx].transpose(0, 1),
                        fft_k1,
                        real_wf,
                    )
                    fb1 = f_in[:, ik1_mine, b1_idx] if f_in is not None else None
                    grad_Ipsi_k1 = (
                        torch.zeros_like(Ipsi_k1) if HC_split is not None else None
                    )
                    EXX += self._apply_block(
                        grid,
                        real_wf,
                        G,
                        Rc,
                        nk_full,
                        Ipsi_k1,
                        fb1,
                        grad_Ipsi_k1,
                        k1,
                        w_k1,
                        other,
                        block_size,
                    )
                    if grad_Ipsi_k1 is not None:
                        assert HC_split is not None
                        grad_coeff = (
                            ~FieldSpace(grid, data=grad_Ipsi_k1)
                        ).data.flatten(-3)
                        HC_split.coeff[:, ik1_mine, b1_idx] += grad_coeff[
                            :, :, :, fft_k1
                        ].transpose(0, 1)

        if f_in is not None:
            dist.all_reduce(EXX, group=group)
        if accumulate_HC is not None:
            assert HC_split is not None
            HC_result = HC_split.split_basis().wait() if need_split_basis else HC_split
            HC_result.constrain()
            accumulate_HC += HC_result
        watch.stop()
        return EXX

    def _apply_block(
        self,
        grid: Grid,
        real_wf: bool,
        G: torch.Tensor,
        Rc: float,
        nk_full: int,
        Ipsi_k1: torch.Tensor,
        fb1: torch.Tensor | None,
        grad_Ipsi_k1: torch.Tensor | None,
        k1: torch.Tensor,
        w_k1: float,
        other: tuple[torch.Tensor, torch.Tensor, int],
        block_size: int,
    ) -> torch.Tensor:
        """Apply exact exchange to one real-space `b1` block against `other`."""
        FieldSpace = FieldR if real_wf else FieldC
        V = grid.lattice.volume
        C_other, f_other, k_other_start = other
        nk_other = f_other.shape[1]
        w_k2 = 1.0 / nk_full
        prefac_E = -0.5 * self.scale_factor * self._w_spin * w_k1 * w_k2
        EXX_block = torch.zeros((), dtype=torch.double, device=Ipsi_k1.device)

        active_by_k2 = [
            torch.where(f_other[:, ik2_other].any(dim=0))[0]
            for ik2_other in range(nk_other)
        ]
        k2p_entries = [
            (ik2_other, active_b2, k2p, basis_k2p, xform)
            for ik2_other, active_b2 in enumerate(active_by_k2)
            if active_b2.numel()
            for k2p, basis_k2p, xform in self._unfold[k_other_start + ik2_other]
        ]

        for ik2_other, active_b2, k2p, basis_k2p, xform in k2p_entries:
            kernel = _spherical_kernel(Rc, k1 - k2p + G, grid.lattice.Gbasis)
            fft_k2p = basis_k2p.fft_index[0]
            n_k2p = int(basis_k2p.n[0].item())
            for b2_slice in get_block_slices(len(active_b2), block_size):
                b2_idx = active_b2[b2_slice]
                fb2 = f_other[:, ik2_other, b2_idx]
                coeff_b2 = C_other[:, ik2_other, b2_idx]
                if xform is not None:
                    coeff_b2 = xform.transform_coeff(coeff_b2)
                else:
                    coeff_b2 = coeff_b2[..., :n_k2p]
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
