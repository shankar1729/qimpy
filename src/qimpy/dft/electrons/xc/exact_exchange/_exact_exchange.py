from __future__ import annotations

import torch
import torch.distributed as dist

from qimpy import TreeNode, dft, rc
from qimpy.grid.coulomb import Regularization
from qimpy.io import CheckpointContext, CheckpointPath
from qimpy.lattice import Kmesh
from qimpy.math import abs_squared, dagger
from qimpy.mpi import globalreduce
from qimpy.profiler import StopWatch, stopwatch
from ... import Wavefunction
from ._apply import apply
from ._occupied import Occupied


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
        """Delegate exchange evaluation / action onto `self.occupied`."""
        return apply(
            self.occupied,
            C,
            f=f,
            accumulate_HC=accumulate_HC,
            scale_factor=self.scale_factor if (scale_factor is None) else scale_factor,
            f_cut=self.f_cut,
            fft_block_size=self.fft_block_size,
            need_stress=need_stress,
            accumulate_pos=accumulate_pos,
            accumulate_proj=accumulate_proj,
        )
