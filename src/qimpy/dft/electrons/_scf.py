from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
import os

import numpy as np
import torch
import torch.distributed as dist

from qimpy import dft, log, rc, Energy
from qimpy.io import CheckpointPath
from qimpy.mpi import globalreduce
from qimpy.algorithms import Pulay
from qimpy.grid import FieldH
from qimpy.profiler import StopWatch


class SCF(Pulay["Variable"]):
    """Electronic self-consistent field iteration."""

    mix_fraction_mag: float  #: Mix-fraction for magnetization
    q_kerker: float  #: Kerker-mixing wavevector
    q_metric: float  #: Wavevector controlling reciprocal-space metric
    q_kappa: float | None  #: Debye wavevector (automatic if None)
    n_eig_steps: int  #: Number of eigenvalue steps per cycle
    eig_threshold: float  #: Eigenvalue convergence threshold
    n_outer: int  #: Maximum outer loop iterations for exact exchange (ACE)
    mix_density: bool  #: Mix density if True, else mix potential
    scale_kinetic: (
        float  #: Preconditioning scale for kinetic density/potential (meta-GGA)
    )
    scale_atomic: float  #: Preconditioning scale for atomic density/potential (DFT+U)
    system: dft.System  #: Current system being optimized
    K_kerker: torch.Tensor  #: Kernel for Kerker mixing (preconditioner)
    K_metric: torch.Tensor  #: Kernel for metric used in Pulay overlaps

    def __init__(
        self,
        *,
        group: dist.ProcessGroup,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        n_iterations: int = 50,
        energy_threshold: float = 1e-8,
        residual_threshold: float = 1e-7,
        n_consecutive: int = 2,
        n_history: int = 10,
        mix_fraction: float = 0.5,
        mix_fraction_mag: float = 1.5,
        q_kerker: float = 0.8,
        q_metric: float = 0.8,
        q_kappa: float | None = None,
        n_eig_steps: int = 2,
        eig_threshold: float = 1e-8,
        n_outer: int = 20,
        mix_density: bool = True,
        scale_kinetic: float = 0.0,
        scale_atomic: float = 0.0,
    ):
        """Initialize parameters of self-consistent field iteration (SCF).

        Parameters
        ----------
        n_iterations
            :yaml:`Number of self-consistent field iterations / cycles.`
        energy_threshold
            :yaml:`Energy convergence threshold in Hartrees.`
            Stop when energy difference between consecutive iterations falls
            below this threshold.
        residual_threshold
            :yaml:`Residual-norm convergence threshold.`
            Stop when the norm of the residual i.e. difference in mixed
            variable (density / potential) between consecutive iterations
            falls below this threshold.
        n_consecutive
            :yaml:`Number of consecutive iterations each threshold must be satisfied.`
        n_history
            :yaml:`History size for Pulay mixing.`
            This sets the number of previous residuals and variables to use
            in the Pulay mixing algorithm. Larger history could improve
            convergence, while requiring more memory.
        mix_fraction
            :yaml:`Fraction of new variable mixed into current variable.`
            Lower values (< 0.5) can improve stability, while higher values
            (0.5 - 1) attempt more aggressive convergence.
        mix_fraction_mag
            :yaml:`Different mix_fraction for magnetization components.`
            More aggressive fractions (> 1) are typically required to
            converge the magnetization degrees of freedom, because they
            tend to contribute less to the overall energy of the system
            (compared to the overall electron density / potential).
        q_kerker
            :yaml:`Characteristic wavevector for Kerker mixing.`
        q_metric
            :yaml:`Characteristic wavevector controlling Pulay metric.`
        q_kappa
            :yaml:`Long-range cutoff wavevector for grand-canonical SCF.`
            If unspecified, regularize with minimum non-zero G-vector instead.
        n_eig_steps
            :yaml:`Number of inner eigenvalue iterations for each SCF cycle.`
        eig_threshold
            :yaml:`Convergence threshold on eigenvalues in Hartrees.`
            Stop when the maximum change in any eigenvalue between SCF cycles
            falls below this threshold.
        n_outer
            :yaml:`Maximum number of outer loop iterations for exact exchange (ACE).`
        mix_density
            :yaml:`Whether to mix density or potential.`
            Mix density if True, and potential if False.
        scale_kinetic
            :yaml:`Preconditioning scale for kinetic density/potential vs n (meta-GGA).`
            Non-zero values enable kinetic mixing when meta-GGA is active.
        scale_atomic
            :yaml:`Preconditioning scale for atomic density/potential vs n (DFT+U).`
            Non-zero values enable atomic density-matrix mixing when DFT+U is active.
        """
        self.mix_fraction_mag = mix_fraction_mag
        self.q_kerker = q_kerker
        self.q_metric = q_metric
        self.q_kappa = q_kappa
        self.n_eig_steps = n_eig_steps
        self.eig_threshold = float(eig_threshold)
        self.n_outer = int(n_outer)
        self.mix_density = mix_density
        self.scale_kinetic = float(scale_kinetic)
        self.scale_atomic = float(scale_atomic)
        super().__init__(
            group=group,
            name="SCF",
            checkpoint_in=checkpoint_in,
            n_iterations=n_iterations,
            energy_threshold=float(energy_threshold),
            residual_threshold=float(residual_threshold),
            n_consecutive=int(n_consecutive),
            extra_thresholds={"|deig|": self.eig_threshold},
            n_history=int(n_history),
            mix_fraction=mix_fraction,
        )

        # Profiling controls (useful when optimizing electron operator implementations):
        self._profile_scf_only = os.environ.get("QIMPY_PROFILE_SCF_ONLY", "0") != "0"
        self._profile_scf_cycle = int(os.environ.get("QIMPY_PROFILE_SCF_CYCLE", "0"))

        mix_var = "density" if self.mix_density else "potential"
        q_kappa_str = "auto" if (self.q_kappa is None) else f"{self.q_kappa:g}"
        scales = []
        if self.scale_kinetic:
            scales.append(f"scale_kinetic: {self.scale_kinetic:g}")
        if self.scale_atomic:
            scales.append(f"scale_atomic: {self.scale_atomic:g}")
        extra_str = ("  " + "  ".join(scales)) if scales else ""
        log.info(
            f"\nSCF: mix: {mix_var}  n_iterations: {self.n_iterations}"
            f"  n_history: {self.n_history}  mix_fraction: {self.mix_fraction:g}"
            f"  mix_fraction_mag: {self.mix_fraction_mag:g}\n"
            f"  thresholds: energy: {self.energy_threshold:g}"
            f"  residual: {self.residual_threshold:g}  eig: {self.eig_threshold:g}"
            f"  n_consecutive: {self.n_consecutive}\n"
            f"  kernels: q_kerker: {self.q_kerker:g}  q_metric: {self.q_metric:g}"
            f"  q_kappa: {q_kappa_str}  n_eig_steps: {self.n_eig_steps}{extra_str}"
        )

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["n_iterations"] = self.n_iterations
        attrs["energy_threshold"] = self.energy_threshold
        attrs["residual_threshold"] = self.residual_threshold
        attrs["n_consecutive"] = self.n_consecutive
        attrs["n_history"] = self.n_history
        attrs["mix_fraction"] = self.mix_fraction
        attrs["mix_fraction_mag"] = self.mix_fraction_mag
        attrs["q_kerker"] = self.q_kerker
        attrs["q_metric"] = self.q_metric
        if self.q_kappa is not None:
            attrs["q_kappa"] = self.q_kappa
        attrs["n_eig_steps"] = self.n_eig_steps
        attrs["eig_threshold"] = self.eig_threshold
        attrs["n_outer"] = self.n_outer
        attrs["mix_density"] = self.mix_density
        attrs["scale_kinetic"] = self.scale_kinetic
        attrs["scale_atomic"] = self.scale_atomic

    def update(self, system: dft.System) -> None:
        self.system = system
        # Initialize preconditioner and metric:
        grid = system.grid
        iG = grid.get_mesh("H").to(torch.double)  # half-space
        Gsq = ((iG @ grid.lattice.Gbasis.T) ** 2).sum(dim=-1)
        # --- regularize Gsq by q_kappa or min(G!=0) as appropriate
        Gsq_min = globalreduce.min(Gsq[Gsq > 0.0], self.group)
        q_kappa = self.q_kappa
        if q_kappa is None and (
            (lambda_d := self.system.fluid.model.screening_length) is not None
        ):
            q_kappa = 1 / lambda_d
        q_kappa_sq = 0.0 if (q_kappa is None) else (q_kappa**2)
        Gsq_reg = (Gsq + q_kappa_sq) if q_kappa_sq else torch.clamp(Gsq, min=Gsq_min)
        # --- compute kernels
        q_kerker_sq = self.q_kerker**2
        q_metric_sq = self.q_metric**2
        self.K_kerker = Gsq_reg / (Gsq_reg + q_kerker_sq)
        self.K_metric = (
            (1.0 + q_metric_sq / Gsq_reg)
            if self.mix_density
            else Gsq_reg / (Gsq_reg + q_metric_sq)
        )
        # Initialize electronic energy (and initial ACE operator if active):
        if (exx := self._exx_ace) is not None:
            system.electrons.fillings.update(system.energy)
            exx.update_ace(system)
        system.electrons.update(system)

    @property
    def _exx_ace(self) -> dft.electrons.xc.ExactExchange | None:
        """Return active exact-exchange functional when ACE is enabled, else None."""
        exx = self.system.electrons.xc.exact_exchange
        return exx if (exx is not None and exx.scale_factor and exx.use_ace) else None

    def optimize(self) -> None:
        """Run Pulay SCF, wrapped in an outer ACE loop when exact exchange is active."""
        if (exx := self._exx_ace) is None:
            super().optimize()
            return
        Ename = self.energy.name
        try:
            if exx.ace is None:
                self.system.electrons.fillings.update(self.system.energy)
                exx.update_ace(self.system)
                self.system.electrons.update(self.system)
            Eprev = self._sync(self.energy.total).item()
            for i_outer in range(self.n_outer):
                super().optimize()
                exx.update_ace(self.system)
                self.system.electrons.update(self.system)
                E = self._sync(self.energy.total).item()
                dE = E - Eprev
                log.info(
                    f"SCF_EXX: {i_outer}  {Ename}: {E:+.11f}"
                    f"  d{Ename}: {dE:+.3e}  t[s]: {rc.clock():.2f}"
                )
                if abs(dE) < self.energy_threshold:
                    log.info(f"SCF_EXX: Converged on d{Ename} criterion.")
                    break
                if not np.isfinite(E):
                    log.info("SCF_EXX: Stopping due to non-finite energy.")
                    break
                if i_outer == self.n_outer - 1:
                    log.info(
                        f"SCF_EXX: Not converged in {self.n_outer} outer iterations."
                    )
                Eprev = E
        finally:
            exx.clear_ace()

    def cycle(self, dEprev: float) -> torch.Tensor:
        electrons = self.system.electrons
        eig_prev = electrons.eig[..., : electrons.fillings.n_bands]
        eig_threshold_inner = 0.01 * max(abs(dEprev), self.energy_threshold)
        electrons.diagonalize(
            n_iterations=self.n_eig_steps, eig_threshold=eig_threshold_inner
        )
        electrons.update(self.system)  # update total energy
        # Compute eigenvalue difference for extra convergence threshold:
        eig_cur = electrons.eig[..., : electrons.fillings.n_bands]
        deig = (eig_cur - eig_prev).abs()
        deig_max = globalreduce.max(deig, electrons.group)
        return deig_max[None]

    def report(self, i_iter: int) -> None:
        if self._profile_scf_only:  # Stopwatch only after SCF 0 (of final ionic step)
            StopWatch._process_events()
            StopWatch._stats.clear()
        if i_iter_profile := self._profile_scf_cycle:
            # Markers for detailed cuda profiling of a single SCF cycle:
            if i_iter == i_iter_profile:
                torch.cuda.nvtx.range_push("SCFn")
            if i_iter == i_iter_profile:
                torch.cuda.nvtx.range_pop()

    @property
    def energy(self) -> Energy:
        return self.system.energy

    @property
    def _mix_tau(self) -> bool:
        return bool(self.scale_kinetic) and self.system.electrons.density.need_tau

    @property
    def _mix_rho_atom(self) -> bool:
        return bool(self.scale_atomic) and bool(self.system.electrons.xc.plus_U)

    @property
    def variable(self) -> Variable:
        """Get density or potential variables, depending on `mix_density`."""
        electrons = self.system.electrons
        n = electrons.n_tilde if self.mix_density else electrons.n_tilde.grad
        tau = (
            (electrons.tau_tilde if self.mix_density else electrons.tau_tilde.grad)
            if self._mix_tau
            else None
        )
        rho_atom: list[torch.Tensor] | None = None
        if self._mix_rho_atom:
            assert electrons.xc.plus_U is not None
            rho_atom = (
                electrons.xc.plus_U.rho_atom
                if self.mix_density
                else electrons.xc.plus_U.U_rho
            )
        return Variable(n=n, tau=tau, rho_atom=rho_atom)

    @variable.setter
    def variable(self, v: Variable) -> None:
        """Set density or potential variables, depending on `mix_density`."""
        electrons = self.system.electrons
        if self.mix_density:
            electrons.n_tilde = v.n
            if v.tau is not None:
                electrons.tau_tilde = v.tau
            if v.rho_atom is not None:
                assert electrons.xc.plus_U is not None
                electrons.xc.plus_U.rho_atom = v.rho_atom
            electrons.update_potential(self.system)
        else:
            electrons.density.set_potential(self.system, v.n, v.tau)
            if v.rho_atom is not None:
                assert electrons.xc.plus_U is not None
                electrons.xc.plus_U.U_rho = v.rho_atom

    def _precondition_field(self, f: FieldH) -> FieldH:
        result = f.convolve(self.K_kerker)
        if result.data.shape[0] > 1:  # Different fraction for magnetization
            result.data[1:] *= self.mix_fraction_mag / self.mix_fraction
        return result

    def precondition(self, v: Variable) -> Variable:
        return Variable(
            n=self._precondition_field(v.n),
            tau=(
                None
                if v.tau is None
                else self._precondition_field(v.tau) * self.scale_kinetic
            ),
            rho_atom=(
                None
                if v.rho_atom is None
                else [m * self.scale_atomic for m in v.rho_atom]
            ),
        )

    def metric(self, v: Variable) -> Variable:
        return Variable(
            n=v.n.convolve(self.K_metric),
            tau=(None if v.tau is None else v.tau.convolve(self.K_metric)),
            rho_atom=(None if v.rho_atom is None else [m.clone() for m in v.rho_atom]),
        )


@dataclass
class Variable:
    """Electronic variable(s) mixed during SCF (density or potential)."""

    n: FieldH  #: Electron density (or Kohn-Sham potential)
    tau: FieldH | None = None  #: Kinetic energy density (or kinetic potential)
    rho_atom: list[torch.Tensor] | None = None  #: Atomic density matrices (or U_rho)

    def _check_compatible(self, other: Variable) -> None:
        assert (self.tau is None) == (other.tau is None)
        assert (self.rho_atom is None) == (other.rho_atom is None)
        if self.rho_atom is not None:
            assert other.rho_atom is not None
            assert len(self.rho_atom) == len(other.rho_atom)

    def __add__(self, other: Variable) -> Variable:
        self._check_compatible(other)
        return Variable(
            n=self.n + other.n,
            tau=(None if self.tau is None else self.tau + other.tau),  # type: ignore
            rho_atom=(
                None
                if self.rho_atom is None
                else [a + b for a, b in zip(self.rho_atom, other.rho_atom)]  # type: ignore
            ),
        )

    def __iadd__(self, other: Variable) -> Variable:
        self._check_compatible(other)
        self.n += other.n
        if self.tau is not None:
            self.tau += other.tau  # type: ignore
        if self.rho_atom is not None:
            for a, b in zip(self.rho_atom, other.rho_atom):  # type: ignore
                a += b
        return self

    def __sub__(self, other: Variable) -> Variable:
        self._check_compatible(other)
        return Variable(
            n=self.n - other.n,
            tau=(None if self.tau is None else self.tau - other.tau),  # type: ignore
            rho_atom=(
                None
                if self.rho_atom is None
                else [a - b for a, b in zip(self.rho_atom, other.rho_atom)]  # type: ignore
            ),
        )

    def __isub__(self, other: Variable) -> Variable:
        self._check_compatible(other)
        self.n -= other.n
        if self.tau is not None:
            self.tau -= other.tau  # type: ignore
        if self.rho_atom is not None:
            for a, b in zip(self.rho_atom, other.rho_atom):  # type: ignore
                a -= b
        return self

    def __mul__(self, other: float) -> Variable:
        return Variable(
            n=self.n * other,
            tau=(None if self.tau is None else self.tau * other),
            rho_atom=(
                None if self.rho_atom is None else [m * other for m in self.rho_atom]
            ),
        )

    __rmul__ = __mul__

    def __imul__(self, other: float) -> Variable:
        self.n *= other
        if self.tau is not None:
            self.tau *= other
        if self.rho_atom is not None:
            for m in self.rho_atom:
                m *= other
        return self

    def vdot(self, other: Variable) -> torch.Tensor:
        self._check_compatible(other)
        result = self.n.vdot(other.n)
        if self.tau is not None:
            result = result + self.tau.vdot(other.tau)  # type: ignore
        if self.rho_atom is not None:
            for a, b in zip(self.rho_atom, other.rho_atom):  # type: ignore
                result = result + torch.vdot(a.flatten(), b.flatten()).real
        return result
