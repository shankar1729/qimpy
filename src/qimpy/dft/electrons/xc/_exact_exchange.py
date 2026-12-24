from __future__ import annotations
from typing import NamedTuple
import math

import numpy as np
import torch
import torch.distributed as dist

from qimpy import TreeNode, dft, rc
from qimpy.grid import FieldC, FieldR, Grid
from qimpy.grid.coulomb import ExchangeKernel, Regularization
from qimpy.io import CheckpointContext, CheckpointPath
from qimpy.lattice import Kmesh
from qimpy.math import abs_squared, dagger
from qimpy.mpi import ProcessGrid, get_block_slices, globalreduce
from qimpy.profiler import stopwatch, StopWatch
from .. import Basis, Wavefunction, WavefunctionTransform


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

    def load_fixed_hamiltonian(self, system: dft.System, cp_H: CheckpointPath) -> None:
        """Load SCF `(C_occ, fillings)` on `Kmesh` from checkpoint for fixed-H runs."""
        if not self.scale_factor:
            return
        self.clear_ace()
        if not (cp_C := cp_H.member("C")):
            raise ValueError(
                "ExactExchange fixed_H calculation requires checkpoint with saved "
                "wavefunctions 'C' (save_wavefunction=True)."
            )
        cp_kp = cp_H.relative("kpoints")
        if cp_kp.attrs.get("variant_name") != "k-mesh":
            raise ValueError(
                "ExactExchange fixed_H checkpoint must contain a 'k-mesh' kpoints group."
            )

        el = system.electrons
        process_grid_occ = ProcessGrid(
            "rkb", (int(system.process_grid.shape[0]), -1, -1)
        )
        kp_attrs = {
            k.replace("-", "_"): v
            for k, v in cp_kp.attrs.items()
            if k != "variant_name"
        }
        if "use_inversion" in kp_attrs:
            kp_attrs["use_inversion"] = bool(kp_attrs["use_inversion"])
        kpoints_occ = Kmesh(
            process_grid=process_grid_occ,
            symmetries=system.symmetries,
            lattice=system.lattice,
            checkpoint_in=cp_kp,
            **kp_attrs,
        )
        cp_basis = cp_H.relative("basis")
        basis_attrs = {k.replace("-", "_"): v for k, v in cp_basis.attrs.items()}
        if "real_wavefunctions" in basis_attrs:
            basis_attrs["real_wavefunctions"] = bool(basis_attrs["real_wavefunctions"])
        basis_occ = Basis(
            process_grid=process_grid_occ,
            lattice=system.lattice,
            ions=system.ions,
            symmetries=system.symmetries,
            kpoints=kpoints_occ,
            n_spins=el.n_spins,
            n_spinor=el.n_spinor,
            grid=el.basis.grid,
            checkpoint_in=cp_basis,
            **basis_attrs,
        )
        checkpoint, path_C = cp_C
        assert checkpoint is not None
        c_shape = checkpoint[path_C].shape
        if (c_shape[0] != el.n_spins) or (c_shape[3] != el.n_spinor):
            raise ValueError(
                f"ExactExchange fixed_H checkpoint C spin/spinor shape "
                f"{(c_shape[0], c_shape[3])} does not match {(el.n_spins, el.n_spinor)}."
            )
        n_bands_occ = int(c_shape[2])
        C_occ = Wavefunction(basis_occ, n_bands=n_bands_occ)
        C_occ.read(cp_C)

        cp_f = cp_H.relative("fillings/f")
        f_dset = checkpoint[cp_f.path]
        k_div_occ = kpoints_occ.division
        f_occ = checkpoint.read_slice(
            f_dset,
            (0, k_div_occ.i_start, 0),
            (el.n_spins, k_div_occ.n_mine, n_bands_occ),
        )
        self.occupied = Occupied(
            system,
            getattr(self, "occupied", None),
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
        """Accumulate exact-exchange lattice stress into `system.lattice.grad`."""
        if (not self.scale_factor) or (not system.lattice.requires_grad):
            return
        assert hasattr(self, "occupied")
        assert system.lattice.grad is not None
        EXX, lattice_grad = self._apply(
            self.occupied.C, f=self.occupied.f, accumulate_HC=None, need_stress=True
        )
        assert lattice_grad is not None
        system.lattice.grad += lattice_grad + torch.eye(3, device=rc.device) * EXX

    def _apply(
        self,
        C: Wavefunction,
        *,
        f: torch.Tensor | None,
        accumulate_HC: Wavefunction | None,
        need_stress: bool = False,
        scale_factor: float | None = None,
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

        # Occupied mesh (could be different k-points/real_wf, but grid must agree):
        assert hasattr(self, "occupied")
        basis_occ = self.occupied.C.basis
        kpoints_occ = basis_occ.kpoints
        k_div_occ = kpoints_occ.division
        assert basis_occ.grid is grid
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
        lattice_grad = (
            torch.zeros((3, 3), dtype=torch.double, device=rc.device)
            if need_stress
            else None
        )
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
                    if not (n_bands_active := self._count_active_bands(f[:, ik_mine])):
                        continue

                # Loop over block of bands of (C, f):
                for b_slice in get_block_slices(n_bands_active, block_size):
                    # Fourier transform block together:
                    coeff_slice = C_split.coeff[:, ik_mine, b_slice].transpose(0, 1)
                    Ipsi = _band_ifft(grid, coeff_slice, fft_index, real_wf)
                    f_b = None if f is None else f[:, ik_mine, b_slice]
                    IHpsi = None if HC_split is None else torch.zeros_like(Ipsi)
                    self._apply_block(
                        EXX,
                        lattice_grad,
                        Ipsi,
                        f_b,
                        IHpsi,
                        k,
                        wk,
                        other,
                        block_size,
                        scale_val,
                    )
                    if IHpsi is not None:
                        assert HC_split is not None
                        FieldSpace_C = FieldR if real_wf else FieldC
                        Hpsi_data = (~FieldSpace_C(grid, data=IHpsi)).data.flatten(-3)
                        Hcoeff = Hpsi_data[:, :, :, fft_index].transpose(0, 1)
                        HC_split.coeff[:, ik_mine, b_slice] += Hcoeff

        if accumulate_HC is not None:
            assert HC_split is not None
            HC_result = HC_split.split_basis().wait() if need_split_basis else HC_split
            HC_result.constrain()
            accumulate_HC += HC_result

        if f is not None:
            dist.all_reduce(EXX, group=group)
        if lattice_grad is not None:
            dist.all_reduce(lattice_grad, group=group)
        watch.stop()
        return EXX, lattice_grad

    def _apply_block(
        self,
        EXX: torch.Tensor,
        lattice_grad: torch.Tensor | None,
        Ipsi: torch.Tensor,
        f: torch.Tensor | None,
        IHpsi: torch.Tensor | None,
        k: torch.Tensor,
        wk: float,
        other: Other,
        block_size: int,
        scale_factor: float,
    ) -> None:
        """Apply exact exchange to one real-space `b1` block against `other`."""
        grid = self.occupied.C.basis.grid
        real_wf = not Ipsi.is_complex()
        real_wf_occ = self.occupied.C.basis.real_wavefunctions
        FieldSpace = FieldR if (real_wf and real_wf_occ) else FieldC
        coeff_other, f_other, ik_other_start = other
        wk_other = self.occupied.wk_full
        prefac_H = -scale_factor * wk_other
        prefac_E = 0.5 * prefac_H * self.occupied.w_spin * wk
        Ipsi_by_V = (1 / grid.lattice.volume) * Ipsi

        # Plan for full-mesh kp (k') covered by k_other:
        kp_entries: list[tuple[int, int, WavefunctionTransform]] = []
        for ik_other, f_other_i in enumerate(f_other.transpose(0, 1)):
            if not (n_active_bands := self._count_active_bands(f_other_i)):
                continue
            for transform in self.occupied.transforms[ik_other_start + ik_other]:
                kp_entries.append((ik_other, n_active_bands, transform))

        # Loop over full-mesh kp (k') covered by k_other:
        for ik_other, n_active_bands, transform in kp_entries:
            kp = transform.basis_dst.k[0]
            delta_k = tuple((k - kp).tolist())

            # Loop over blocks of bp (b') transformed together:
            for bp_slice in get_block_slices(n_active_bands, block_size):
                fp = f_other[:, ik_other, bp_slice]
                coeff_p = transform.transform_coeff(
                    coeff_other[:, ik_other, bp_slice], skip_index=True
                )
                Ipsi_p = _band_ifft(
                    grid, coeff_p.transpose(0, 1), transform.fft_index_dst, real_wf_occ
                )

                # Compute pair density and its Coulomb potential:
                Ipsi_cur = (
                    Ipsi_by_V.to(Ipsi_p.dtype)
                    if (Ipsi_p.is_complex() and not Ipsi_by_V.is_complex())
                    else Ipsi_by_V
                )
                if Ipsi_by_V.is_complex() and not Ipsi_p.is_complex():
                    Ipsi_p = Ipsi_p.to(Ipsi_by_V.dtype)
                In = torch.einsum("asSxyz, bsSxyz -> absxyz", Ipsi_cur, Ipsi_p.conj())
                n_pair = FieldSpace(grid, data=In)
                # Collect energy, stress, and Hamiltonian contributions as needed:
                if (f is not None) or (IHpsi is not None):
                    V_pair = self.occupied.kernel(n_pair, delta_k)
                    if f is not None:
                        E_pair = (n_pair ^ V_pair).real
                        EXX += prefac_E * torch.einsum("sa, sb, abs ->", f, fp, E_pair)
                    if IHpsi is not None:
                        dIHpsi = torch.einsum(
                            "absxyz, bsSxyz -> asSxyz",
                            V_pair.data,
                            Ipsi_p * (prefac_H * fp.T[:, :, None, None, None, None]),
                        )
                        if not IHpsi.is_complex() and dIHpsi.is_complex():
                            dIHpsi = dIHpsi.real
                        IHpsi += dIHpsi
                if lattice_grad is not None:
                    assert f is not None
                    S_pair = self.occupied.kernel.stress(n_pair, n_pair, delta_k)
                    lattice_grad += prefac_E * torch.einsum(
                        "sa, sb, ijabs -> ij", f, fp, S_pair
                    )

    def _count_active_bands(self, f: torch.Tensor) -> int:
        active = torch.where((f > self.f_cut).any(dim=0))[0]
        if not active.numel():
            return 0
        return int(active[-1].item()) + 1  # f in descending order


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
            return

        # Initialize kernel:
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
