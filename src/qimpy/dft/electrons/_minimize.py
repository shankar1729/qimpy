from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
import math
import os

import numpy as np
import torch
import torch.distributed as dist

from qimpy import dft, log, rc
import qimpy.algorithms
from qimpy.io import CheckpointPath
from qimpy.math import dagger, ortho_matrix
from qimpy.mpi import globalreduce
from . import Wavefunction


@dataclass
class Gradient:
    """Gradient and search direction for electronic minimization."""

    C: Wavefunction  #: Wavefunction gradient/direction component
    H_aux: torch.Tensor | None = None  #: Optional auxiliary/subspace matrix component
    kpoints_group: dist.ProcessGroup | None = None  #: Group for reduction over k

    def _check_compatible(self, other: Gradient) -> None:
        assert (self.H_aux is None) == (other.H_aux is None)

    def __add__(self, other: Gradient) -> Gradient:
        self._check_compatible(other)
        H_aux = None if self.H_aux is None else (self.H_aux + other.H_aux)  # type: ignore
        return Gradient(
            C=self.C + other.C, H_aux=H_aux, kpoints_group=self.kpoints_group
        )

    def __iadd__(self, other: Gradient) -> Gradient:
        self._check_compatible(other)
        self.C += other.C
        if self.H_aux is not None:
            self.H_aux += other.H_aux  # type: ignore
        return self

    def __sub__(self, other: Gradient) -> Gradient:
        self._check_compatible(other)
        H_aux = None if self.H_aux is None else (self.H_aux - other.H_aux)  # type: ignore
        return Gradient(
            C=self.C - other.C, H_aux=H_aux, kpoints_group=self.kpoints_group
        )

    def __isub__(self, other: Gradient) -> Gradient:
        self._check_compatible(other)
        self.C -= other.C
        if self.H_aux is not None:
            self.H_aux -= other.H_aux  # type: ignore
        return self

    def __mul__(self, other: float) -> Gradient:
        H_aux = None if self.H_aux is None else (self.H_aux * other)
        return Gradient(C=self.C * other, H_aux=H_aux, kpoints_group=self.kpoints_group)

    __rmul__ = __mul__

    def __imul__(self, other: float) -> Gradient:
        self.C *= other
        if self.H_aux is not None:
            self.H_aux *= other
        return self

    def vdot(self, other: Gradient) -> torch.Tensor:
        """Real vector-space inner product across `(C, H_aux)` and MPI ranks."""
        self._check_compatible(other)
        C_dot = (self.C ^ other.C).wait().diagonal(dim1=-2, dim2=-1).real.sum()
        result = 2.0 * C_dot
        if self.H_aux is not None:
            result = result + _haux_vdot_local(self.H_aux, other.H_aux)  # type: ignore
        if (self.kpoints_group is not None) and (self.kpoints_group.size() > 1):
            dist.all_reduce(result, group=self.kpoints_group)
        return result


class Minimize(qimpy.algorithms.Minimize[Gradient]):
    """Variational total/free-energy minimization of electronic wavefunctions."""

    system: dft.System  #: Current system being optimized
    subspace_rotation_factor: float  #: Preconditioning scale for subspace/aux steps
    subspace_rotation_adjust: bool  #: Whether to dynamically tune rotation factor
    _has_smearing: bool
    _scalar_fillings: bool
    _need_haux: bool
    _n_dim: int
    _rot_exists: bool
    _rot_prev: torch.Tensor
    _rot_prev_C: torch.Tensor
    _rot_prev_C_inv: torch.Tensor
    _Knorm_tot: float
    _sra: _SubspaceRotationAdjust | None

    def __init__(
        self,
        *,
        group: dist.ProcessGroup,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        n_iterations: int = 100,
        energy_threshold: float = 1e-8,
        gradient_threshold: float = 0.0,
        n_consecutive: int = 2,
        method: str = "cg",
        cg_type: str = "fletcher-reeves",
        line_minimize: str = "auto",
        n_history: int = 15,
        converge_on: str | int = "any",
        subspace_rotation_factor: float = 1.0,
        subspace_rotation_adjust: bool = True,
    ) -> None:
        """Initialize variational electronic minimization parameters.

        Parameters
        ----------
        n_iterations
            :yaml:`Maximum number of minimization iterations.`
        energy_threshold
            :yaml:`Energy convergence threshold in Hartrees.`
            Stop when energy difference between consecutive iterations falls
            below this threshold.
        gradient_threshold
            :yaml:`Normalized preconditioned gradient convergence threshold.`
            Compared against :math:`|g|_K = \\sqrt{|g \\cdot Kg| / N_\\mathrm{dim}}`.
            Default ``0.0`` disables gradient-based stopping so only
            `energy_threshold` applies under ``converge_on='any'``.
        n_consecutive
            :yaml:`Number of consecutive iterations each threshold must be satisfied.`
        method
            :yaml:`Minimization algorithm: CG, L-BFGS, or Gradient.`
        cg_type
            :yaml:`CG variant: Fletcher-Reeves, Polak-Ribiere, or Hestenes-Stiefel.`
        line_minimize
            :yaml:`Line minimization scheme: Auto, Constant, Quadratic, or Wolfe.`
        n_history
            :yaml:`Maximum history size (only used for L-BFGS).`
        converge_on
            :yaml:`Converge on 'any', 'all', or a specific number of thresholds.`
        subspace_rotation_factor
            :yaml:`Preconditioning factor for subspace/auxiliary-Hamiltonian steps.`
        subspace_rotation_adjust
            :yaml:`Whether to dynamically adjust subspace_rotation_factor.`
        """
        self.subspace_rotation_factor = float(subspace_rotation_factor)
        if not (self.subspace_rotation_factor > 0.0):
            raise ValueError("subspace_rotation_factor must be positive")
        self.subspace_rotation_adjust = bool(subspace_rotation_adjust)
        super().__init__(
            checkpoint_in=checkpoint_in,
            group=group,
            name="ElecMinimize",
            n_iterations=int(n_iterations),
            energy_threshold=float(energy_threshold),
            extra_thresholds={"|grad|_K": float(gradient_threshold)},
            n_consecutive=int(n_consecutive),
            method=method,
            cg_type=cg_type,
            line_minimize=line_minimize,
            n_history=int(n_history),
            converge_on=converge_on,
        )
        log.info(
            f"\nElecMinimize: method: {self.method}"
            + (f" ({self.cg_type})" if self.method == "cg" else "")
            + f"  line_minimize: {self.line_minimize}"
            + f"  n_iterations: {self.n_iterations}"
            + f"  thresholds: energy: {self.energy_threshold:g}"
            + f"  |grad|_K: {self.extra_thresholds['|grad|_K']:g}"
            + f"  converge_on: {self.converge_on}"
            + f"  n_consecutive: {self.n_consecutive}"
        )

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["n_iterations"] = self.n_iterations
        attrs["energy_threshold"] = self.energy_threshold
        attrs["gradient_threshold"] = self.extra_thresholds["|grad|_K"]
        attrs["n_consecutive"] = self.n_consecutive
        attrs["method"] = self.method
        attrs["cg_type"] = self.cg_type
        attrs["line_minimize"] = self.line_minimize
        attrs["n_history"] = self.n_history
        attrs["converge_on"] = self.converge_on
        attrs["subspace_rotation_factor"] = self.subspace_rotation_factor
        attrs["subspace_rotation_adjust"] = self.subspace_rotation_adjust

    def update(self, system: dft.System) -> None:
        """Bind `system` and prepare auxiliary fillings / rotation state."""
        self.system = system
        el = system.electrons
        n_bands = el.fillings.n_bands
        if el.C.n_bands() > n_bands:
            el.C = el.C[:, :, :n_bands]
            el.eig = el.eig[:, :, :n_bands]

        self._has_smearing = el.fillings.smearing is not None
        if self._has_smearing:
            self._scalar_fillings = False
            if np.isnan(el.deig_max):
                if el.fillings.mu_constrain:
                    raise ValueError(
                        "Grand-canonical electronic minimization with smearing requires "
                        "initialized eigenvalues (from LCAO or a checkpoint with 'eig')."
                    )
                log.info(
                    "Initializing auxiliary Hamiltonian from subspace Hamiltonian."
                )
                el.update_density(system)
                el.update_potential(system, requires_grad=True)
                H_sub = (el.C ^ el.hamiltonian(el.C)).wait()
                H_sub = 0.5 * (H_sub + dagger(H_sub))
                el.eig, V = torch.linalg.eigh(H_sub)
                el.C = el.C @ V
                el.deig_max = np.inf
        else:
            f = el.fillings.f
            f_span = (
                (f.max(dim=-1).values - f.min(dim=-1).values).max()
                if f.numel()
                else torch.tensor(0.0, device=rc.device)
            )
            self._scalar_fillings = (
                globalreduce.max(f_span, el.kpoints.group).item() <= 1e-14
            )
            if not self._scalar_fillings:
                log.info(
                    "Enabling subspace rotations for non-scalar constant fillings."
                )
        self._need_haux = self._has_smearing or (not self._scalar_fillings)

        # Count real optimization degrees of freedom for normalized |grad|_K:
        n_k_basis = globalreduce.sum(el.basis.n, el.kpoints.group).item()
        c_mult = 1 if el.basis.real_wavefunctions else 2
        self._n_dim = max(
            1,
            int(n_k_basis) * el.n_spins * el.n_spinor * n_bands * c_mult
            + (
                el.n_spins * el.kpoints.division.n_tot * (n_bands**2)
                if self._need_haux
                else 0
            ),
        )
        self._init_rotations()
        self._sra = (
            _SubspaceRotationAdjust(self, el.kpoints.group) if self._need_haux else None
        )
        self._Knorm_tot = 0.0

    def _init_rotations(self) -> None:
        """Reset accumulated subspace rotation tracking to identity."""
        el = self.system.electrons
        n_bands = el.fillings.n_bands
        eye = torch.eye(n_bands, dtype=el.C.coeff.dtype, device=rc.device)
        nk_mine = el.C.coeff.shape[1]
        self._rot_prev = eye.expand(el.n_spins, nk_mine, n_bands, n_bands).clone()
        self._rot_prev_C = self._rot_prev.clone()
        self._rot_prev_C_inv = self._rot_prev.clone()
        self._rot_exists = False

    def optimize(self) -> None:
        """Run variational electronic minimization and align eigenstates."""
        if os.environ.get("QIMPY_FDTEST_ELEC", "0") in {"1", "yes"}:
            self._run_fd_test()
        self.minimize()
        self._finalize_eigenvectors()

    def step(self, direction: Gradient, step_size: float) -> None:
        """Move `(C, optional H_aux)` along `direction` by `step_size`."""
        el = self.system.electrons
        dC = (direction.C @ self._rot_prev_C) if self._rot_exists else direction.C
        el.C += step_size * dC
        el.C.constrain()

        if not self._need_haux:
            U_ortho = ortho_matrix(el.C.dot_O(el.C).wait(), use_cholesky=False)
            el.C = el.C @ U_ortho
            el.C.constrain()
            return

        assert direction.H_aux is not None
        dH = (
            dagger(self._rot_prev) @ direction.H_aux @ self._rot_prev
            if self._rot_exists
            else direction.H_aux
        )
        if self._has_smearing:
            H_aux = el.eig.diag_embed() + step_size * dH
            H_aux = 0.5 * (H_aux + dagger(H_aux))
            el.eig, rot = torch.linalg.eigh(H_aux)
        else:
            rot = torch.linalg.matrix_exp((1j * step_size) * dH)
            if el.basis.real_wavefunctions:
                rot.imag.zero_()

        # Apply subspace rotation followed by symmetric orthonormalization:
        U_ortho = ortho_matrix(el.C.dot_O(el.C).wait(), use_cholesky=False)
        rot_C = U_ortho @ rot
        el.C = el.C @ rot_C
        el.C.constrain()
        self._rot_prev = self._rot_prev @ rot
        self._rot_prev_C = self._rot_prev_C @ rot_C
        self._rot_prev_C_inv = torch.linalg.inv(rot_C) @ self._rot_prev_C_inv
        self._rot_exists = True

    def compute(
        self, state: qimpy.algorithms.MinimizeState[Gradient], energy_only: bool
    ) -> None:
        """Update total/free energy and, if needed, gradients wrt `(C, H_aux)`."""
        el = self.system.electrons
        el.update(self.system, requires_grad=(not energy_only))
        state.energy = self.system.energy
        if energy_only:
            return

        HC = el.hamiltonian(el.C)
        H_sub = (el.C ^ HC).wait()
        H_sub = 0.5 * (H_sub + dagger(H_sub))
        HC_perp = HC - el.C.overlap() @ H_sub

        # Orbital gradient and inverse-kinetic preconditioner:
        f = el.fillings.f
        wf = (el.basis.w_sk * f).unsqueeze(-1).unsqueeze(-1)
        grad_C = HC_perp * wf
        grad_C.constrain()
        K_grad_C = self._precondition_kinetic(HC_perp, f)
        K_grad_C.constrain()
        if self._rot_exists:
            grad_C = grad_C @ dagger(self._rot_prev_C)
            K_grad_C = K_grad_C @ self._rot_prev_C_inv

        # Subspace / auxiliary-Hamiltonian gradient:
        grad_H: torch.Tensor | None = None
        K_grad_H: torch.Tensor | None = None
        if self._need_haux:
            if self._has_smearing:
                dH_sub = H_sub - el.eig.diag_embed()
                E_f, grad_H = el.fillings.aux_gradient(dH_sub)
                K_grad_H = (-self.subspace_rotation_factor) * E_f
            else:
                comm = 1j * (f[..., None] * H_sub - H_sub * f[:, :, None, :])
                comm = 0.5 * (comm + dagger(comm))
                grad_H = el.basis.w_sk[..., None] * comm
                K_grad_H = self.subspace_rotation_factor * comm
            if self._rot_exists:
                rot_prev_dag = dagger(self._rot_prev)
                grad_H = self._rot_prev @ grad_H @ rot_prev_dag
                K_grad_H = self._rot_prev @ K_grad_H @ rot_prev_dag

        state.gradient = Gradient(
            C=grad_C, H_aux=grad_H, kpoints_group=el.kpoints.group
        )
        state.K_gradient = Gradient(
            C=K_grad_C, H_aux=K_grad_H, kpoints_group=el.kpoints.group
        )
        g_Kg = self._sync(state.gradient.vdot(state.K_gradient)).item()
        self._Knorm_tot = g_Kg
        knorm = math.copysign(math.sqrt(abs(g_Kg) / self._n_dim), g_Kg)
        state.extra = torch.tensor([knorm], device=rc.device)
        if self._sra is not None:
            self._sra.cache(grad_H, K_grad_H, g_Kg)  # for subspace rotation adjustment

    def _precondition_kinetic(
        self, HC_perp: Wavefunction, f: torch.Tensor
    ) -> Wavefunction:
        """Apply inverse-kinetic preconditioner (8th-order Padé) on wavefunctions."""
        el = self.system.electrons
        basis = el.basis
        Nq = f.sum(dim=-1)
        KEq = (f * el.C.band_ke()).sum(dim=-1)
        KE_rollover = 2.0 * torch.where(Nq > 1e-3, KEq / Nq.clamp(min=1e-3), 1.0)
        x = (
            basis.get_ke(basis.mine)[None, :, None, None, :]
            / KE_rollover[..., None, None, None]
        )
        p = torch.ones_like(x)
        for _ in range(8):
            p = 1.0 + x * p
        return HC_perp * (p / (1.0 + x * p))

    def constrain(self, v: Gradient) -> Gradient:
        """Project `v.C` orthogonal to current `O(C)` and keep `v.H_aux` Hermitian."""
        el = self.system.electrons
        v.C = v.C - el.C @ (el.C.dot_O(v.C).wait())
        v.C.constrain()
        if v.H_aux is not None:
            v.H_aux = 0.5 * (v.H_aux + dagger(v.H_aux))
            if el.basis.real_wavefunctions:
                if self._has_smearing:
                    v.H_aux.imag.zero_()
                else:
                    v.H_aux.real.zero_()
        return v

    def report(self, i_iter: int) -> bool:
        """Re-unitarize accumulated rotations and handle preconditioner/kappa adjustments."""
        if self._rot_exists:
            self._rot_prev_C = self._rot_prev
            self._rot_prev_C_inv = dagger(self._rot_prev)

        if self._Knorm_tot < 0.0:
            log.info(
                "  ElecMinimize: Indefinite preconditioned gradient detected; "
                "resetting search direction."
            )
            if self.system.electrons.converge_empty_states:
                self._finalize_eigenvectors()
                self.system.electrons.converge_empty()
                n_bands = self.system.electrons.fillings.n_bands
                self.system.electrons.C = self.system.electrons.C[:, :, :n_bands]
                self.system.electrons.eig = self.system.electrons.eig[:, :, :n_bands]
                self._init_rotations()
            if self._sra is not None:
                self._sra.Kg_prev_Haux = None
            return True

        if self._sra is not None:
            return self._sra.report()
        return False

    def _finalize_eigenvectors(self) -> None:
        """Align wavefunctions and eigenvalues to converged `H_sub` eigenstates."""
        el = self.system.electrons
        HC = el.hamiltonian(el.C)
        H_sub = (el.C ^ HC).wait()
        H_sub = 0.5 * (H_sub + dagger(H_sub))
        if self._has_smearing or self._scalar_fillings:
            el.eig, V = torch.linalg.eigh(H_sub)
            el.C = el.C @ V
            el.C.constrain()
            el.deig_max = np.inf
            if self._has_smearing and (
                (not el.fillings.mu_constrain) or el.fillings.M_constrain
            ):
                el.fillings.update(self.system.energy)
        else:
            # Keep constant non-scalar fillings paired with their converged bands:
            el.eig = H_sub.diagonal(dim1=-2, dim2=-1).real
            el.deig_max = np.inf

    def _run_fd_test(self) -> None:
        """Run finite-difference check of electronic energy gradient."""
        el = self.system.electrons
        torch.manual_seed(0)
        coeff = torch.randn_like(el.C.coeff)
        if el.basis.group.size() > 1 or el.kpoints.group.size() > 1:
            dist.broadcast(torch.view_as_real(coeff), group=self.group, group_src=0)
        dC = Wavefunction(el.basis, coeff=coeff)
        dH: torch.Tensor | None = None
        if self._need_haux:
            n_bands = el.fillings.n_bands
            nk_mine = el.C.coeff.shape[1]
            dH = torch.randn(
                (el.n_spins, nk_mine, n_bands, n_bands),
                dtype=el.C.coeff.dtype,
                device=rc.device,
            )
            if el.group.size() > 1:
                dist.broadcast(torch.view_as_real(dH), group=self.group, group_src=0)
        direction = self.constrain(
            Gradient(C=dC, H_aux=dH, kpoints_group=el.kpoints.group)
        )
        norm = math.sqrt(max(1e-30, self._sync(direction.vdot(direction)).item()))
        direction *= 1e-3 / norm
        self.finite_difference_test(direction)


def _haux_vdot_local(H1: torch.Tensor, H2: torch.Tensor) -> torch.Tensor:
    """Local real inner product between auxiliary Hamiltonian arrays."""
    return torch.vdot(H1.flatten(), H2.flatten()).real


def _haux_vdot(
    H1: torch.Tensor, H2: torch.Tensor, group: dist.ProcessGroup | None
) -> float:
    """Global real inner product between auxiliary Hamiltonian arrays."""
    result = _haux_vdot_local(H1, H2)
    if (group is not None) and (group.size() > 1):
        dist.all_reduce(result, group=group)
    return result.item()


class _SubspaceRotationAdjust:
    """Adapt `subspace_rotation_factor` and flag CG resets when needed."""

    def __init__(self, minimize: Minimize, group: dist.ProcessGroup | None) -> None:
        self.minimize = minimize
        self.group = group
        self.Kg_prev_Haux: torch.Tensor | None = None
        self.g_dot_Kg_prev_Haux: float = 0.0
        self.cumulated_scale: float = 1.0
        self.Knorm_tot: float = 0.0
        self.Knorm_aux: float = 0.0

    def cache(
        self,
        grad_Haux: torch.Tensor | None,
        Kgrad_Haux: torch.Tensor | None,
        Knorm_tot: float,
    ) -> None:
        """Cache gradient overlaps from the latest `compute()` call."""
        self.Knorm_tot = Knorm_tot
        if (grad_Haux is None) or (Kgrad_Haux is None):
            self.Knorm_aux = 0.0
            self.g_dot_Kg_prev_Haux = 0.0
            self.Kg_prev_Haux = None
            return
        self.Knorm_aux = _haux_vdot(grad_Haux, Kgrad_Haux, self.group)
        self.g_dot_Kg_prev_Haux = (
            0.0
            if (self.Kg_prev_Haux is None)
            else _haux_vdot(grad_Haux, self.Kg_prev_Haux, self.group)
        )
        self.Kg_prev_Haux = Kgrad_Haux.detach().clone()

    def report(self) -> bool:
        """Adjust `subspace_rotation_factor` if active; return True to reset search."""
        if self.minimize.subspace_rotation_adjust and self.g_dot_Kg_prev_Haux:
            if self.Knorm_tot <= 0.0 or (self.Knorm_aux == 0.0):
                return False
            kappa = self.minimize.subspace_rotation_factor
            Emin_kappa = self.g_dot_Kg_prev_Haux / self.Knorm_tot
            kappa_max = 0.5 * kappa * abs(self.Knorm_tot) / abs(self.Knorm_aux)
            scale_factor = math.exp(Emin_kappa / math.hypot(1.0, Emin_kappa))
            scale_factor = min(scale_factor, kappa_max / kappa)
            kappa *= scale_factor
            self.minimize.subspace_rotation_factor = kappa
            self.cumulated_scale *= scale_factor
            log.info(f"  SubspaceRotationAdjust: set factor to {kappa:.3g}")
            if abs(math.log(self.cumulated_scale)) > 2.0:
                log.info(
                    "  SubspaceRotationAdjust: resetting search direction after "
                    f"cumulative scale {self.cumulated_scale:g}"
                )
                self.cumulated_scale = 1.0
                self.Kg_prev_Haux = None
                return True
        return False
