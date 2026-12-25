from __future__ import annotations
from typing import NamedTuple
import math

import numpy as np
import torch
import torch.distributed as dist

from qimpy import TreeNode, dft, rc
from qimpy.grid import FieldC, FieldG, FieldH, FieldR, Grid
from qimpy.grid.coulomb import ExchangeKernel, Regularization
from qimpy.io import CheckpointContext, CheckpointPath
from qimpy.lattice import Kmesh
from qimpy.math import abs_squared, dagger
from qimpy.mpi import ProcessGrid, get_block_slices, globalreduce
from qimpy.profiler import stopwatch, StopWatch
from .. import Wavefunction, WavefunctionTransform
from ._exact_exchange_augmentation import PairAugmentation


class ExactExchange(TreeNode):
    """Exact (Fock) exchange functional."""

    scale_factor: float  #: Exact-exchange mixing weight (`a_xx`)
    f_cut: float  #: Occupation cutoff below which bands are excluded from calculation
    fft_block_size: int  #: Block size for band FFTs (0 selects automatically)
    regularization: Regularization  #: Regularization or truncation scheme
    omega: float  #: Range-separation screening parameter (0 for unscreened)
    use_ace: bool  #: Whether to use ACE compression during SCF
    occupied: Occupied  #: Occupied C, f with mappings to full k-mesh
    ace: Wavefunction | None  #: ACE projector representation when active

    def __init__(
        self,
        *,
        scale_factor: float = 0.0,
        f_cut: float = 1.0e-6,
        fft_block_size: int = 0,
        regularization: Regularization = "wigner-seitz-truncated",
        omega: float = 0.0,
        use_ace: bool = True,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize exact exchange parameters.

        Parameters
        ----------
        scale_factor
            Mixing weight of exact exchange (set internally by XC functional).
        f_cut
            :yaml:`Threshold to consider band occupied.`
            Unoccupied bands are optimized away from energy calculation,
            but are still accounted for in Hamiltonian calculation.
        fft_block_size
            :yaml:`Number of bands per FFT block (0 selects automatically).`
        regularization
            :yaml:`Coulomb singularity regularization / truncation scheme.`
        omega
            Range-separation screening parameter, or 0 for unscreened
            (set internally by XC functional).
        use_ace
            :yaml:`Use Adaptively Compressed Exchange (ACE) during SCF.`
        """
        super().__init__()
        self.scale_factor = float(scale_factor)
        self.f_cut = float(f_cut)
        self.fft_block_size = int(fft_block_size)
        self.regularization = regularization
        self.omega = float(omega)
        self.use_ace = bool(use_ace)
        self.ace = None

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
            cp_path.attrs["f_cut"] = self.f_cut
            cp_path.attrs["fft_block_size"] = self.fft_block_size
            cp_path.attrs["regularization"] = self.regularization
            cp_path.attrs["use_ace"] = self.use_ace
            return ["f_cut", "fft_block_size", "regularization", "use_ace"]
        return []

    def update_ace(self, system: dft.System) -> None:
        """Build ACE projector representation for current `(C, fillings)`."""
        if not self.scale_factor:
            return
        el = system.electrons
        self.ace = None
        self.occupied = Occupied(
            system,
            getattr(self, "occupied", None),
            regularization=self.regularization,
            omega=self.omega,
        )
        W = el.C.zeros_like()
        self._apply(el.C, f=None, accumulate_HC=W, scale_factor=-1.0)
        watch = StopWatch("ExactExchange.ace_build")
        M = (el.C ^ W).wait()
        M = 0.5 * (M + dagger(M))
        eigs, V = torch.linalg.eigh(M)
        eig_cut = 1e-14 * eigs.detach().amax(dim=-1, keepdim=True).clamp(min=1e-14)
        inv_sqrt = torch.where(eigs > eig_cut, eigs.clamp(min=1e-30).rsqrt(), 0.0)
        M_inv_sqrt = V @ (inv_sqrt[..., None] * dagger(V))
        self.ace = W @ M_inv_sqrt
        self.ace.constrain()
        watch.stop()

    def clear_ace(self) -> None:
        """Disable cached ACE projector representation."""
        self.ace = None

    def load_fixed_hamiltonian(self, system: dft.System, system_H: dft.System) -> None:
        """Load occupied `(C, fillings)` on `Kmesh` from `system_H` for fixed-H runs."""
        if not self.scale_factor:
            return
        self.clear_ace()
        el = system.electrons
        el_H = system_H.electrons
        if not el_H._n_bands_done:
            raise ValueError(
                "ExactExchange fixed_H calculation requires converged wavefunctions "
                "'C' (save_wavefunction=True in checkpoint or a converged System)."
            )
        if not isinstance(el_H.kpoints, Kmesh):
            raise ValueError(
                "ExactExchange fixed_H reference system must contain a 'k-mesh' kpoints group."
            )
        if (el_H.n_spins != el.n_spins) or (el_H.n_spinor != el.n_spinor):
            raise ValueError(
                f"ExactExchange fixed_H reference spin/spinor "
                f"{(el_H.n_spins, el_H.n_spinor)} does not match {(el.n_spins, el.n_spinor)}."
            )
        if el_H.basis.grid.shape != el.basis.grid.shape:
            raise ValueError(
                f"ExactExchange fixed_H wavefunction grid shape {el_H.basis.grid.shape} "
                f"does not match {el.basis.grid.shape}."
            )
        n_bands_occ = min(el_H._n_bands_done, el_H.fillings.n_bands)
        C_occ = el_H.C[:, :, :n_bands_occ]
        f_occ = el_H.fillings.f[:, :, :n_bands_occ]
        prev_occupied = getattr(self, "occupied", None)
        if (
            (exx_H := el_H.xc.exact_exchange) is not None
            and hasattr(exx_H, "occupied")
            and (exx_H.regularization == self.regularization)
            and (exx_H.omega == self.omega)
            and (system.coulomb.embed == system_H.coulomb.embed)
            and (system.coulomb.analytic == system_H.coulomb.analytic)
            and (system.coulomb.radius == system_H.coulomb.radius)
        ):
            prev_occupied = exx_H.occupied
        self.occupied = Occupied(
            system,
            prev_occupied,
            C_occ=C_occ,
            f_occ=f_occ,
            regularization=self.regularization,
            omega=self.omega,
        )

    def update_density(self, system: dft.System) -> None:
        """Cache occupied state from `system.electrons` for exchange."""
        if self.scale_factor and (self.ace is None):
            self.occupied = Occupied(
                system,
                getattr(self, "occupied", None),
                regularization=self.regularization,
                omega=self.omega,
            )

    def update_potential(self, system: dft.System, requires_grad: bool = True) -> None:
        pass

    def update_energy(self, system: dft.System) -> None:
        """Compute exact-exchange energy `EXX` from cached `(C_occ, f_occ)` or ACE."""
        if not self.scale_factor:
            return
        assert hasattr(self, "occupied")
        el = system.electrons
        if (self.ace is not None) and (el.C.basis is self.ace.basis):
            watch = StopWatch("ExactExchange.ace_energy")
            C_occ = el.C[:, :, : el.fillings.n_bands]
            Z = (self.ace ^ C_occ).wait()
            EXX = (
                -0.5
                * self.scale_factor
                * globalreduce.sum(
                    abs_squared(Z).sum(dim=2) * el.basis.w_sk * el.fillings.f,
                    el.kpoints.group,
                )
            )
            watch.stop()
        else:
            EXX, _ = self._apply(self.occupied.C, f=self.occupied.f, accumulate_HC=None)
        system.energy["EXX"] = EXX.detach()

    def add_hamiltonian(self, C: Wavefunction, HC: Wavefunction) -> None:
        """Apply exact-exchange Hamiltonian to `C`, accumulating into `HC`."""
        if not self.scale_factor:
            return
        if (self.ace is not None) and (C.basis is self.ace.basis):
            self._add_ace_hamiltonian(C, HC)
        else:
            self._apply(C, f=None, accumulate_HC=HC)

    @stopwatch(name="ExactExchange.ace_hamiltonian")
    def _add_ace_hamiltonian(self, C: Wavefunction, HC: Wavefunction) -> None:
        """Apply frozen ACE projector Hamiltonian `-scale_factor * |zeta><zeta| C`."""
        assert self.ace is not None
        if (C.band_division is not None) and (C.basis.division.n_procs > 1):
            C_basis = C.split_basis().wait()
            HC_basis = C_basis.zeros_like()
            HC_basis -= self.scale_factor * (self.ace @ (self.ace ^ C_basis).wait())
            HC += HC_basis.split_bands().wait()
        else:
            HC -= self.scale_factor * (self.ace @ (self.ace ^ C).wait())

    def accumulate_geometry_grad(
        self, system: dft.System, C_occ: Wavefunction, wf: torch.Tensor
    ) -> None:
        """Accumulate exact-exchange forces, stresses, and projector gradients."""
        ions = system.ions
        need_stress = system.lattice.requires_grad
        need_pos = ions.positions.requires_grad
        need_proj = ions.beta.requires_grad
        if (not self.scale_factor) or not (need_stress or need_pos or need_proj):
            return
        assert hasattr(self, "occupied")
        aug = self.occupied.augmentation
        if (aug is None) and (not need_stress):
            return

        need_aug_pos = (aug is not None) and need_pos
        need_aug_proj = (aug is not None) and need_proj
        pos_grad = (
            torch.zeros_like(ions.positions, requires_grad=False)
            if need_aug_pos
            else None
        )
        HC_proj = (
            torch.zeros(
                self.occupied.C.proj.shape,
                dtype=self.occupied.C.proj.dtype,
                device=rc.device,
            )
            if need_aug_proj
            else None
        )
        with torch.no_grad():
            EXX, lattice_grad = self._apply(
                self.occupied.C,
                f=self.occupied.f,
                accumulate_HC=None,
                need_stress=need_stress,
                accumulate_pos=pos_grad,
                accumulate_proj=HC_proj,
            )
            if need_stress:
                assert (lattice_grad is not None) and (system.lattice.grad is not None)
                system.lattice.grad += (
                    lattice_grad + torch.eye(3, device=rc.device) * EXX
                )
            if pos_grad is not None:
                assert ions.positions.grad is not None
                ions.positions.grad += pos_grad
            if HC_proj is not None:
                self._accumulate_beta_grad(ions, wf, HC_proj)

    def _accumulate_beta_grad(
        self,
        ions: dft.ions.Ions,
        wf: torch.Tensor,
        HC_proj: torch.Tensor,
    ) -> None:
        """Map `HC_proj` to `ions.beta.grad` with factor 2 for symmetric unfolded leg."""
        C_split = self.occupied.C
        b_div = C_split.band_division
        b_slice = slice(None) if (b_div is None) else slice(b_div.i_start, b_div.i_stop)
        beta_C_grad = HC_proj * wf[:, :, None, b_slice]
        n_spinor = C_split.coeff.shape[3]
        beta_C_grad_s = (
            beta_C_grad.unflatten(2, (-1, n_spinor))
            if (n_spinor > 1)
            else beta_C_grad[:, :, :, None, :]
        )
        d_beta = torch.einsum(
            "skbSg, skpSb -> kpg", C_split.coeff, beta_C_grad_s.conj()
        ).contiguous()
        basis_div = C_split.basis.division
        if basis_div.n_procs > 1:
            dist.all_reduce(torch.view_as_real(d_beta), group=C_split.basis.group)
            d_beta = d_beta[:, :, basis_div.i_start : basis_div.i_stop]
        d_beta_wf = Wavefunction(ions.beta.basis, coeff=d_beta[None, :, :, None, :])
        if getattr(ions.beta, "grad", None) is not None:
            ions.beta.grad += d_beta_wf
        else:
            ions.beta.grad = d_beta_wf

    def _apply(
        self,
        C: Wavefunction,
        *,
        f: torch.Tensor | None,
        accumulate_HC: Wavefunction | None,
        need_stress: bool = False,
        scale_factor: float | None = None,
        accumulate_pos: torch.Tensor | None = None,
        accumulate_proj: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Evaluate EXX energy (when `f` is set) and/or apply `HC += V_x C`.
        Note that two sets of `C` and `f` are involved that could differ in general.
        The one in `self.occupied` belongs to a k-mesh (and can be BZ-integrated),
        while the one passed in here could be the same, or could even be on a different
        set of k-points, including a Kpath for band structure calculations.
        Within the implementation below, quantities for the mesh version are suffixed
        by `_occ`, while quantities corresponding to C and f above are unsuffixed.
        """
        watch = StopWatch(f"ExactExchange.apply{'(stress)' if need_stress else ''}")
        scale_val = self.scale_factor if (scale_factor is None) else scale_factor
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
        block_size = self._get_fft_block_size(n_spin, grid.shape)

        # Occupied mesh (could be different k-points/real_wf, but grid shape must agree):
        assert hasattr(self, "occupied")
        occ = self.occupied
        basis_occ = occ.C.basis
        kpoints_occ = basis_occ.kpoints
        k_div_occ = kpoints_occ.division
        assert basis_occ.grid.shape == grid.shape
        coeff_occ = occ.C.coeff.contiguous()
        f_occ = occ.f.contiguous()
        n_bands_occ, _, n_basis_occ = coeff_occ.shape[2:]
        group = occ.group
        aug = occ.augmentation
        n_kp_occ = 0 if (occ.proj_full is None) else int(occ.proj_full.shape[0])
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
        sizes_occ_all = torch.empty(
            (group.size(), 5), dtype=torch.long, device=rc.device
        )
        dist.all_gather_into_tensor(sizes_occ_all, sizes_occ, group=group)

        # Loop over `other` = portion of `occ` belonging to `j_process`:
        EXX = torch.tensor(0.0, dtype=torch.double, device=rc.device)
        lattice_grad = (
            torch.zeros((3, 3), dtype=torch.double, device=rc.device)
            if need_stress
            else None
        )
        apply_block = _ApplyBlock(
            occ,
            f_cut=self.f_cut,
            scale_factor=scale_val,
            block_size=block_size,
            real_wf=real_wf,
            EXX=EXX,
            lattice_grad=lattice_grad,
            pos_grad=pos_grad,
        )
        for j_process, sizes_other in enumerate(sizes_occ_all.tolist()):
            # Dimensions of other:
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
                    None if (occ.proj_full is None) else occ.proj_full.contiguous()
                )
            else:
                dims = (n_spin, nk_other, n_bands_other, n_spinor, n_basis_other)
                coeff_other = torch.empty(dims, dtype=coeff_occ.dtype, device=rc.device)
                f_other = torch.empty(dims[:3], dtype=f_occ.dtype, device=rc.device)
                if occ.proj_full is not None:
                    n_proj_s = occ.proj_full.shape[2]
                    proj_other = torch.empty(
                        (n_kp_other, n_spin, n_proj_s, n_bands_other),
                        dtype=occ.proj_full.dtype,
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
                        kp_offsets_other[-1] + len(occ.transforms[ik_o])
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
                    if not (
                        n_bands_active := _count_active_bands(f[:, ik_mine], self.f_cut)
                    ):
                        continue

                # Loop over block of bands of (C, f):
                for b_slice in get_block_slices(n_bands_active, block_size):
                    # Fourier transform block together:
                    coeff_slice = C_split.coeff[:, ik_mine, b_slice].transpose(0, 1)
                    Ipsi = _band_ifft(grid, coeff_slice, fft_index, real_wf)
                    f_b = None if f is None else f[:, ik_mine, b_slice]
                    IHpsi = None if HC_split is None else torch.zeros_like(Ipsi)
                    proj_b = (
                        None
                        if (proj_split is None)
                        else proj_split[:, ik_mine, :, b_slice]
                    )
                    HC_proj_b = (
                        None if (HC_proj is None) else HC_proj[:, ik_mine, :, b_slice]
                    )
                    apply_block(
                        other_plan,
                        k,
                        wk,
                        Ipsi,
                        f_b,
                        IHpsi,
                        proj_b,
                        HC_proj_b,
                    )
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


class _OtherPlan(NamedTuple):
    """Broadcasted occupied chunk and its unfolded `k'`-mesh transforms."""

    other: Other
    kp_entries: list[tuple[int, int, WavefunctionTransform, int]]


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
        """Build full-mesh `(ik_other, n_active_bands, transform, i_kp_other)` plan."""
        kp_entries: list[tuple[int, int, WavefunctionTransform, int]] = []
        for ik_other, f_other_i in enumerate(other.f.transpose(0, 1)):
            if not (n_active := _count_active_bands(f_other_i, self.f_cut)):
                continue
            i_kp_base = 0 if (other.kp_offsets is None) else other.kp_offsets[ik_other]
            for i_tr, transform in enumerate(
                self.occupied.transforms[other.ik_start + ik_other]
            ):
                kp_entries.append((ik_other, n_active, transform, i_kp_base + i_tr))
        return _OtherPlan(other=other, kp_entries=kp_entries)

    def __call__(
        self,
        other_plan: _OtherPlan,
        k: torch.Tensor,
        wk: float,
        Ipsi: torch.Tensor,
        f: torch.Tensor | None,
        IHpsi: torch.Tensor | None,
        proj_b: torch.Tensor | None,
        HC_proj_b: torch.Tensor | None,
    ) -> None:
        """Apply exact exchange to one real-space `b1` block against `other_plan`."""
        other, kp_entries = other_plan
        coeff_other, f_other, _, proj_other, _ = other
        aug = self.aug
        aug_active = (aug is not None) and (proj_b is not None)
        P_a_list = aug.prepare_proj(proj_b) if aug_active else None
        prefac_E = 0.5 * self.prefac_H * self.w_spin * wk
        Ipsi_by_V = self.inv_volume * Ipsi
        need_V = (
            (f is not None)
            or (IHpsi is not None)
            or (aug_active and ((HC_proj_b is not None) or self.need_geom))
        )

        # Loop over full-mesh kp (k') and occupied band blocks bp (b'):
        for ik_other, n_active_bands, transform, i_kp_other in kp_entries:
            kp = transform.basis_dst.k[0]
            delta_k = tuple((k - kp).tolist())

            for bp_slice in get_block_slices(n_active_bands, self.block_size):
                fp = f_other[:, ik_other, bp_slice]
                coeff_p = transform.transform_coeff(
                    coeff_other[:, ik_other, bp_slice], skip_index=True
                )
                Ipsi_p = _band_ifft(
                    self.grid,
                    coeff_p.transpose(0, 1),
                    transform.fft_index_dst,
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
                if P_a_list is not None:
                    assert (aug is not None) and (proj_other is not None)
                    P_b_list: list[torch.Tensor] | None = aug.prepare_proj(
                        proj_other[i_kp_other, :, :, bp_slice]
                    )
                    assert P_b_list is not None
                    if self.kernel.embedder is None:
                        n_tot: FieldR | FieldC | FieldH | FieldG = ~n_pair
                        aug.augment(n_tot, P_a_list, P_b_list, delta_k)
                    else:
                        n_aug_tilde: FieldH | FieldG = self.FieldRecip(
                            self.grid, shape_batch=In.shape[:3]
                        )
                        aug.augment(n_aug_tilde, P_a_list, P_b_list, delta_k)
                        n_tot = n_pair + (~n_aug_tilde)
                else:
                    P_b_list = None
                    n_tot = n_pair

                # Unified evaluation of potential, energy, Hamiltonian, projector, and geometry grads:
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
                    if (P_a_list is not None) and (
                        (HC_proj_b is not None) or self.need_geom
                    ):
                        assert (aug is not None) and (P_b_list is not None)
                        V_tilde: FieldH | FieldG = V_tot if V_tot.is_tilde else ~V_tot
                        if HC_proj_b is not None:
                            aug.accumulate_proj_grad(
                                V_tilde, P_b_list, fp, self.prefac_H, HC_proj_b, delta_k
                            )
                        if self.need_geom:
                            assert f is not None
                            aug.accumulate_geometry_grad(
                                V_tilde,
                                P_a_list,
                                P_b_list,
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
