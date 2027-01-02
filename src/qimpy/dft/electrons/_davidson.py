from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist

from qimpy import rc, log, TreeNode, dft
from qimpy.profiler import stopwatch
from qimpy.io import CheckpointPath
from qimpy.mpi import Waitable, globalreduce
from qimpy.math import eighg, dagger
from . import Wavefunction

MAX_THRESHOLD = 1.0e-6  #: Upper bound on adaptive eigenvalue thresholds for stability


class Davidson(TreeNode):
    """Davidson diagonalization of Hamiltonian in `electrons`."""

    electrons: dft.electrons.Electrons  #: Electronic system to diagonalize
    n_iterations: int  #: Number of diagonalization iterations
    eig_threshold: float  #: Eigenvalue convergence threshold (in :math:`E_h`)
    _line_prefix: str
    _norm_cut: float
    _i_iter: int
    _HC: Wavefunction  #: Used for coordination with sub-classes

    def __init__(
        self,
        *,
        electrons: dft.electrons.Electrons,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        n_iterations: int = 100,
        eig_threshold: float = 1e-8,
    ) -> None:
        """Initialize diagonalizer with stopping criteria.

        Parameters
        ----------
        n_iterations
            :yaml:`Number of diagonalization iterations.`
            This only affects fixed-Hamiltonian calculations because the
            self-consistent field method overrides this when diagonalizing
            in an inner loop.
        eig_threshold
            :yaml:`Convergence threshold on eigenvalues in Hartrees.`
            Stop when the maximum change in any eigenvalue between iterations
            falls below this threshold. This only affects fixed-Hamiltonian
            calculations because the self-consistent field method overrides
            this when diagonalizing in an inner loop.
        """
        super().__init__()
        self.electrons = electrons
        self.n_iterations = n_iterations
        self.eig_threshold = eig_threshold
        self._line_prefix = "Davidson"
        self._norm_cut = np.sqrt(
            electrons.basis.n_tot * 1e-15  # estimate round-off
        )  # to spot null bands in _regularize
        self._i_iter = 0
        self._reg_seed = 0

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["n_iterations"] = self.n_iterations
        attrs["eig_threshold"] = self.eig_threshold

    def __repr__(self) -> str:
        return (
            f"Davidson(n_iterations: {self.n_iterations},"
            f" eig_threshold: {self.eig_threshold:g})"
        )

    def _report(
        self,
        n_eigs_done: int = 0,
        inner_loop: bool = False,
        converged: bool = False,
        converge_failed: bool = False,
    ) -> None:
        """Report iteration progress / convergence in standardized form"""
        if inner_loop and (not self._i_iter):
            return  # skip zero'th iteration when Eband is not printed
        line_prefix = ("  " if inner_loop else "") + self._line_prefix
        line = f"{line_prefix}: {self._i_iter}"
        if not inner_loop:
            line += f"  Eband: {self.get_Eband():+.11f}"
        if self.electrons.deig_max != np.inf:
            line += f"  deig_max: {self.electrons.deig_max:.2e}"
        if n_eigs_done:
            line += f"  n_eigs_done: {n_eigs_done}"
        line += f"  t[s]: {rc.clock():.2f}"
        log.info(line)
        if converged and (not inner_loop):
            log.info(f"{line_prefix}: Converged")
        if converge_failed and (not inner_loop):
            log.info(f"{line_prefix}: Failed to converge")

    @stopwatch
    def precondition(self, Cerr: Wavefunction, KEref: torch.Tensor) -> Wavefunction:
        """Inverse-kinetic preconditioner on the Cerr in eigenpairs,
        using the per-band kinetic energy KEref"""
        basis = self.electrons.basis
        x = basis.get_ke(basis.mine)[None, :, None, None, :] / KEref[..., None, None]
        x += torch.exp(-x)  # don't modify x ~ 0
        return Cerr / x

    def _regularize(self, C: Wavefunction, norm: torch.Tensor, i_iter: int) -> None:
        """Regularize low-norm bands of C by randomizing them with distinct seeds."""
        # Find low-norm bands:
        if C.basis.division.n_procs > 1:
            # guard against machine-precision differences between procs
            dist.broadcast(norm, group=C.basis.group, group_src=0)
        low_norm = norm < self._norm_cut
        i_spin, i_k, i_band = torch.where(low_norm)
        if not len(i_spin):
            return  # no regularization needed
        # Randomize with a monotonic seed so consecutive cycles do not repeat vectors:
        self._reg_seed += 1
        C.randomize_selected(i_spin, i_k, i_band, self._reg_seed)
        norm[i_spin, i_k, i_band] = C.band_norm()[i_spin, i_k, i_band]

    def get_Eband(self) -> float:
        """Compute the sum over band eigenvalues, averaged over k"""
        electrons = self.electrons
        n_bands = electrons.fillings.n_bands
        return globalreduce.sum(
            electrons.basis.w_sk * electrons.eig[..., :n_bands],
            electrons.kpoints.group,
        ).item()

    def _check_deig(
        self, deig: torch.Tensor, eig_threshold: float
    ) -> tuple[float, int]:
        """Return maximum change in eigenvalues and how many
        eigenvalues are converged at all spin and k"""
        n_bands = self.electrons.fillings.n_bands
        deig_max = globalreduce.max(deig[..., :n_bands], self.electrons.group).item()
        pending = torch.where(
            (deig[..., :n_bands] > eig_threshold).flatten(0, 1).any(dim=0)
        )[0]
        n_eigs_done = min(
            int(globalreduce.min(pending, self.electrons.group).item()), n_bands
        )
        return deig_max, n_eigs_done

    def __call__(
        self, n_iterations: int | None = None, eig_threshold: float | None = None
    ) -> None:
        """Diagonalize Kohn-Sham Hamiltonian in electrons.
        Also available as :meth:`__call__` to make `Davidson` callable.
        """
        el = self.electrons
        n_bands = el.fillings.n_bands
        n_bands_max = n_bands + el.fillings.n_bands_extra
        helper = type(self) is not Davidson
        inner_loop = not (
            helper or ((n_iterations is None) and (eig_threshold is None))
        )
        n_iterations = n_iterations if n_iterations else self.n_iterations
        eig_threshold = (
            min(eig_threshold, MAX_THRESHOLD) if eig_threshold else self.eig_threshold
        )
        n_eigs_target = el.fillings.n_bands_min if inner_loop else n_bands

        # Initialize subspace:
        if 2 * n_bands_max >= el.basis.n_min:
            raise ValueError(
                f"n_bands + n_bands_extra = {n_bands_max} exceeds"
                f" min(n_basis)/2 = {el.basis.n_min // 2} in Davidson"
            )
        HC = el.hamiltonian(el.C)
        el.eig, V = torch.linalg.eigh((el.C ^ HC).wait())  # subspace eigs
        el.deig_max = np.inf  # don't know eig accuracy yet
        el.C = el.C @ V  # switch to eigen-basis
        HC = HC @ V  # switch to eigen-basis
        self._i_iter = 0
        self._report(inner_loop=inner_loop)
        n_eigs_done = 0

        for self._i_iter in range(self._i_iter + 1, n_iterations + 1):
            n_bands_cur = el.C.n_bands()

            # Compute subspace expansion after dropping converged eigenpairs:
            # --- select unconverged eigenpairs
            eig_sel = el.eig[:, :, n_eigs_done:, None, None]
            C_sel = el.C[:, :, n_eigs_done:] if n_eigs_done else el.C
            HC_sel = HC[:, :, n_eigs_done:] if n_eigs_done else HC
            # --- compute subspace expansion
            KEref = C_sel.band_ke()  # reference KE for preconditioning
            Cexp = self.precondition(HC_sel - C_sel.overlap() * eig_sel, KEref)
            norm_exp = Cexp.band_norm()
            self._regularize(Cexp, norm_exp, self._i_iter)
            Cexp *= 1.0 / norm_exp[..., None, None]
            Cexp.constrain()
            n_bands_exp = Cexp.n_bands()
            n_bands_new = n_bands_cur + n_bands_exp

            # Combine current and expansion subspace:
            Cnew = el.C.cat(Cexp, clear=True)  # this clears el.C and Cexp memory
            Cexp = Cnew[:, :, n_bands_cur:]  # re-set to a view of the concatenation

            # Expansion subspace overlaps:
            C_OC = torch.eye(n_bands_cur, device=V.device)[None, None]
            C_OC_new = TileExpansion(C_OC, Cnew.dot_O(Cexp))

            # Expansion subspace Hamiltonian:
            HCexp = el.hamiltonian(Cexp)
            del Cexp
            C_HC = torch.diag_embed(el.eig)
            C_HC_new = TileExpansion(C_HC, Cnew ^ HCexp)

            # Solve expanded subspace generalized eigenvalue problem:
            eig_new, V_new = eighg(C_HC_new, C_OC_new.wait())
            n_bands_next = min(n_bands_new, n_bands_max)  # number to retain
            V_new = V_new[..., :n_bands_next]  # drop extra bands
            Vcur, Vexp = V_new.split((n_bands_cur, n_bands_exp), dim=2)

            # Update C and HC to optimum n_bands_next subspace from Cnew:
            el.C = Cnew @ V_new
            del Cnew
            HC = HC @ Vcur
            HC += HCexp @ Vexp
            del HCexp
            deig = torch.abs(el.eig - eig_new[..., :n_bands_cur])
            el.eig = eig_new[..., :n_bands_next]

            # Test convergence and report:
            el.deig_max, n_eigs_done = self._check_deig(deig, eig_threshold)
            converged = n_eigs_done >= n_eigs_target
            converge_failed = (self._i_iter == n_iterations) and (
                not (helper or converged)
            )
            self._report(
                inner_loop=inner_loop,
                n_eigs_done=n_eigs_done,
                converged=converged,
                converge_failed=converge_failed,
            )
            if converged:
                break
        if helper:
            self._HC = HC  # continue efficiently with another algorithm

    diagonalize = __call__


@dataclass
class TileExpansion:
    """Helper class to tile current and expansion subspace matrices for Davidson.
    Implements Waitable protocol to support delayed evaluation."""

    C_XC: torch.Tensor  #: C^X(C) for operator X (typically O or H)
    Cnew_XCexp: Waitable[
        torch.Tensor
    ]  #: future result of Cnew^X(Cexp), where Cnew = cat(C, Cexp)

    def wait(self) -> torch.Tensor:
        Cnew_XCexp = self.Cnew_XCexp.wait()
        n_spins, nk_mine, n_bands_new, n_bands_exp = Cnew_XCexp.shape
        n_bands_cur = n_bands_new - n_bands_exp
        C_XCexp, Cexp_XCexp = Cnew_XCexp.split((n_bands_cur, n_bands_exp), dim=2)
        result = torch.zeros(
            (n_spins, nk_mine, n_bands_new, n_bands_new),
            device=C_XCexp.device,
            dtype=C_XCexp.dtype,
        )
        result[:, :, :n_bands_cur, :n_bands_cur] += self.C_XC  # add to broadcast
        result[:, :, :n_bands_cur, n_bands_cur:] = C_XCexp
        result[:, :, n_bands_cur:, :n_bands_cur] = dagger(C_XCexp)
        result[:, :, n_bands_cur:, n_bands_cur:] = Cexp_XCexp
        return result
