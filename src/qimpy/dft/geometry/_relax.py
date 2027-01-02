from __future__ import annotations
from collections.abc import Sequence
import gc
import os

import numpy as np
import torch
import torch.distributed as dist

from qimpy import rc, log, dft
from qimpy.lattice import Lattice
from qimpy.io import CheckpointPath
from qimpy.algorithms import Minimize, MinimizeState
from ._gradient import Gradient
from ._stepper import Stepper
from ._history import History


class Relax(Minimize[Gradient]):
    """Relax geometry of ions and/or lattice.
    Whether lattice changes is controlled by `lattice.movable`.
    """

    latticeK: float  #: Preconditioning factor of lattice relative to ions
    drag_wavefunctions: bool  #: Whether to drag atomic components of wavefunctions
    strain_reset_threshold: (
        float  #: Strain norm triggering a basis reset (.inf disables)
    )
    history: History | None  #: Utility to save trajectory data
    stepper: Stepper  #: Interface to move ions/lattice and compute forces/stress

    def __init__(
        self,
        *,
        group: dist.ProcessGroup,
        lattice: Lattice,
        i_iter: int = 0,
        n_iterations: int = 20,
        energy_threshold: float = 5e-5,
        fmax_threshold: float = 5e-4,
        stress_threshold: float = 1e-5,
        n_consecutive: int = 1,
        method: str = "l-bfgs",
        cg_type: str = "polak-ribiere",
        line_minimize: str = "auto",
        n_history: int = 15,
        converge_on: str | int = "all",
        drag_wavefunctions: bool = True,
        strain_reset_threshold: float = np.inf,
        history: History | dict | bool | None = None,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        verbose: bool = True,
    ) -> None:
        """
        Specify geometry relaxation algorithm and convergence parameters.

        Parameters
        ----------
        i_iter
            Iteration number to start with (used for continuing from checkpoint)
        n_iterations
            :yaml:`Maximum number of iterations.`
        energy_threshold
            :yaml:`Convergence threshold on energy change in Eh.`
        fmax_threshold
            :yaml:`Convergence threshold on maximum force in Eh/a0.`
        stress_threshold
            :yaml:`Convergence threshold on stress tensor norm in Eh/a0^3.`
        n_consecutive
            :yaml:`Number of consecutive iterations each threshold must be satisfied.`
        method
            :yaml:`Relaxation algorithm: L-BFGS, CG or Gradient.`
            The default L-BFGS (limited-memory Broyden–Fletcher–Goldfarb–Shanno)
            method is strongly recommended as it requires the least number of force
            evaluations per line minimize step (with the `Wolfe` line minimize).
            Only use CG (conjugate gradients) if L-BFGS fails for some system.
            The steepest-descent `Gradient` method is only for special test cases.
        cg_type
            :yaml:`CG variant: Polak-Ribiere, Fletcher-Reeves or Hestenes-Stiefel.`
            Variant of conjugate gradients method (only matters if `method` is CG).
        line_minimize
            :yaml:`Line minimization scheme: Auto, Constant, Quadratic, Wolfe.`
            Auto matches the line minimization scheme to `method` (recommended).
            Constant is a constant step-size usable with the Gradient-descent method.
            Quadratic is best-suited for conjugate-gradients methods.
            Wolfe is a cubic line step best suited for L-BFGS.
        n_history
            :yaml:`Maximum history size (only used for L-BFGS).`
        converge_on
            :yaml:`Converge on 'any', 'all' or a specific number of thresholds.`
            If set to `any`, reaching threshold on any one of energy, force and stress
            (wherever applicable) will lead to convergence. When set to `all`, all
            applicable thresholds must be satisfied. If set to an integer between 1
            and the number of applicable thresholds, require that many thresholds to
            be satisfied simultaneously to achieve convergence.
        drag_wavefunctions
            :yaml:`Whether to drag atomic components of wavefunctions.`
        strain_reset_threshold
            :yaml:`Maximum lattice strain before resetting plane-wave basis.`
            If this is finite in variable-cell relaxation (`lattice.movable = True`),
            the basis is rebuilt at current lattice vectors each time the strain norm
            reaches this limit or when cell relaxation (at fixed basis) converges.
            The final checkpoint is then saved with a zero-strain basis.
            Default: ``.inf`` (disabled).
        history
            :yaml:`Trajectory history options along geometry relaxation.`
            Set to False to disable collecting trajectory history.
        """
        extra_thresholds = {"fmax": fmax_threshold}
        if lattice.movable:
            extra_thresholds["|stress|"] = stress_threshold
        super().__init__(
            checkpoint_in=checkpoint_in,
            group=group,
            name="Relax",
            i_iter_start=i_iter,
            n_iterations=n_iterations,
            energy_threshold=energy_threshold,
            extra_thresholds=extra_thresholds,
            n_consecutive=int(n_consecutive),
            method=method,
            cg_type=cg_type,
            line_minimize=line_minimize,
            n_history=int(n_history),
            converge_on=converge_on,
        )
        self.drag_wavefunctions = drag_wavefunctions
        self.strain_reset_threshold = float(strain_reset_threshold)
        if not (self.strain_reset_threshold > 0.0):
            raise ValueError("strain_reset_threshold must be positive")
        self._i_iter = int(i_iter)
        self._single_point = False
        self._reset_needed = False
        self._strain_norm = 0.0
        if history is False:
            self.history = None
        else:
            if history is True:
                history = None
            self.add_child(
                "history",
                History,
                history,
                checkpoint_in,
                group=group,
                n_max=(n_iterations + 1),
            )
        if verbose:
            stress_str = f"  stress: {stress_threshold:g}" if lattice.movable else ""
            reset_str = (
                f"  strain_reset_threshold: {self.strain_reset_threshold:g}"
                if (lattice.movable and np.isfinite(self.strain_reset_threshold))
                else ""
            )
            log.info(
                f"Action: Relax  method: {method}  line_minimize: {line_minimize}"
                f"  n_iterations: {self.n_iterations}  n_history: {n_history}\n"
                f"  thresholds: energy: {energy_threshold:g}  fmax: {fmax_threshold:g}"
                f"{stress_str}  converge_on: {converge_on}"
                f"  n_consecutive: {n_consecutive}"
                f"  drag_wavefunctions: {self.drag_wavefunctions}{reset_str}"
            )

    def _run_single(
        self, system: dft.System, *, single_point: bool = False, save_end: bool = True
    ) -> tuple[bool, int, float]:
        """Run one `Minimize` pass on `system` and return `(reset_needed, i_iter, strain)`."""
        assert not system.electrons.fixed_H
        log.info(
            "\n--- Geometry relaxation ---\n"
            if (self.n_iterations and not single_point)
            else "\n--- Fixed geometry ---\n"
        )
        self._single_point = single_point
        self._reset_needed = False
        self._strain_norm = 0.0
        self.stepper = Stepper(system, drag_wavefunctions=self.drag_wavefunctions)
        self.latticeK = (
            system.lattice.move_scale.mean() / system.lattice.volume ** (1.0 / 3)
        ) ** 2  # effectively bring lattice derivatives to same dimensions as forces
        if os.environ.get("QIMPY_FDTEST_RELAX", "0") in {"1", "yes"}:
            self._run_fd_test()  # finite difference test if needed
        self.minimize()
        i_iter_cur = self._i_iter
        strain_norm = self._strain_norm
        reset_needed = self._reset_needed
        del self.stepper
        if save_end:
            self._i_iter = i_iter_cur if single_point else self.n_iterations
            system.save_stage("end")
        return reset_needed, i_iter_cur, strain_norm

    def run(self, system: dft.System) -> dft.System:
        """Run geometry relaxation (with optional basis resets) and return final `System`."""
        assert not system.electrons.fixed_H
        if not (
            system.lattice.movable
            and (self.n_iterations > 0)
            and np.isfinite(self.strain_reset_threshold)
        ):
            self._run_single(system, save_end=True)
            return system

        if system.checkpoint is None:
            raise ValueError(
                "Finite strain_reset_threshold in variable-cell Relax requires "
                "a non-null checkpoint path on a shared filesystem."
            )

        min_reopt_strain = min(1e-4, 0.1 * self.strain_reset_threshold)
        cur_system = system
        while True:
            cur_relax = cur_system.geometry.action
            assert isinstance(cur_relax, Relax)
            reset_needed, i_iter_cur, strain_norm = cur_relax._run_single(
                cur_system, save_end=False
            )
            converged = cur_relax.converged

            # Decide whether to continue optimizing, run final zero-strain eval, or finish:
            if reset_needed:
                mode = "optimize"
                log.info(
                    f"\n--- Resetting plane-wave basis at Relax step {i_iter_cur} "
                    f"(strain {strain_norm:.3e} >= "
                    f"{cur_relax.strain_reset_threshold:g}) ---"
                )
            elif (
                converged
                and (i_iter_cur < cur_relax.n_iterations)
                and (strain_norm > min_reopt_strain)
            ):
                mode = "optimize"
                log.info(
                    f"\n--- Resetting plane-wave basis after Relax convergence "
                    f"at step {i_iter_cur} (strain {strain_norm:.3e}) ---"
                )
            elif strain_norm > 1e-12:
                mode = "single_point"
                log.info(
                    f"\n--- Evaluating final zero-strain basis at Relax step "
                    f"{i_iter_cur} (strain {strain_norm:.3e}) ---"
                )
            else:
                cur_relax._i_iter = cur_relax.n_iterations
                cur_system.save_stage("end")
                return cur_system

            # Rebuild System at zero-strain basis via checkpoint and dispose old one:
            cur_system = _rebuild_system_at_zero_strain(cur_system, i_iter_cur)
            if mode == "single_point":
                next_relax = cur_system.geometry.action
                assert isinstance(next_relax, Relax)
                next_relax._run_single(cur_system, single_point=True, save_end=False)
                next_relax.converged = converged
                next_relax._i_iter = (
                    next_relax.n_iterations if converged else i_iter_cur
                )
                cur_system.save_stage("end")
                return cur_system

    def should_stop(self, i_iter: int) -> bool:
        return self._single_point or self._reset_needed

    def step(self, direction: Gradient, step_size: float) -> None:
        """Update the geometry along `direction` by amount `step_size`"""
        self.stepper.step(direction, step_size)

    def compute(self, state: MinimizeState[Gradient], energy_only: bool) -> None:
        """Update energy and/or gradients in `state`."""
        state.energy, gradient = self.stepper.compute(not energy_only)
        if gradient is not None:
            state.gradient = gradient
            state.K_gradient = gradient.clone()
            if state.K_gradient.lattice is not None:
                state.K_gradient.lattice *= self.latticeK
            # Extra convergence checks:
            system = self.stepper.system
            state.extra = torch.zeros(len(self.extra_thresholds), device=rc.device)
            if system.ions.n_ions:
                state.extra[0] = system.ions.forces.norm(dim=1).max()
            if system.lattice.movable:
                state.extra[1] = system.lattice.stress.norm()  # |stress|

    def report(self, i_iter: int) -> bool:
        self._i_iter = i_iter
        system = self.stepper.system
        if (history := self.history) is not None and history.enabled:
            lattice = system.lattice
            ions = system.ions
            history.i_iter = i_iter
            history.add("energy", float(system.energy))
            history.add("positions", ions.positions.detach())
            history.add("forces", ions.forces)
            if lattice.movable:
                history.add("Rbasis", lattice.Rbasis)
            if lattice.compute_stress:
                history.add("stress", lattice.stress.detach())
        system.save_stage("geometry", i_iter)
        self.stepper.report()
        if system.lattice.movable:
            self._strain_norm = float(
                torch.linalg.matrix_norm(self.stepper.strain, ord=2).item()
            )
            if (
                (not self._single_point)
                and (i_iter < self.n_iterations)
                and (self._strain_norm >= self.strain_reset_threshold)
            ):
                self._reset_needed = True
        return False  # State not changed by report

    def _run_fd_test(self):
        """Run finite difference test."""

        def _randn_like(t: torch.Tensor) -> torch.Tensor:
            """Return an MPI-consistent random tensor with same shape as `t`."""
            result = torch.randn_like(t)
            dist.broadcast(result, group=self.group)
            return result

        # Prepare a random direction to test along:
        STD_FORCES = 1e-3  # Std. deviation of force components
        STD_STRESS = STD_FORCES * self.latticeK  # Std. deviation of stress components
        system = self.stepper.system
        lattice = system.lattice
        torch.manual_seed(0)
        direction = self.constrain(
            Gradient(
                ions=_randn_like(system.ions.positions) * STD_FORCES,
                lattice=(
                    _randn_like(lattice.Rbasis) * STD_STRESS
                    if lattice.movable
                    else None
                ),
            )
        )
        self.finite_difference_test(direction)

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["i_iter"] = self._i_iter
        attrs["n_iterations"] = self.n_iterations
        attrs["energy_threshold"] = self.energy_threshold
        attrs["fmax_threshold"] = self.extra_thresholds["fmax"]
        if "|stress|" in self.extra_thresholds:
            attrs["stress_threshold"] = self.extra_thresholds["|stress|"]
        attrs["n_consecutive"] = self.n_consecutive
        attrs["method"] = self.method
        attrs["cg_type"] = self.cg_type
        attrs["line_minimize"] = self.line_minimize
        attrs["n_history"] = self.n_history
        attrs["converge_on"] = self.converge_on
        attrs["drag_wavefunctions"] = self.drag_wavefunctions
        attrs["strain_reset_threshold"] = self.strain_reset_threshold
        if self.history is None:
            attrs["history"] = False


def _dispose_system(system: dft.System) -> None:
    """Release state of a checkpointed `System` (call before reloading a new one)."""
    system.__dict__.clear()
    gc.collect()
    if rc.use_accelerator and hasattr(torch.accelerator, "empty_cache"):
        torch.accelerator.empty_cache()


def _rebuild_system_at_zero_strain(system: dft.System, i_iter: int) -> dft.System:
    """Persist `system` through a temporary reset checkpoint, dispose it, and reload."""
    ckpt_path = system.get_checkpoint_filename(
        "end", i_iter
    ) or system.get_checkpoint_filename("geometry", i_iter)
    if ckpt_path is None:
        raise ValueError(
            "Finite strain_reset_threshold in variable-cell Relax requires "
            "an active 'geometry' or 'end' checkpoint filename."
        )
    ckpt_dir = os.path.dirname(os.path.abspath(ckpt_path))
    reset_file = os.path.join(ckpt_dir, f".qimpy_basis_reset_{os.getpid()}.h5")
    if rc.n_procs > 1:
        reset_file = rc.comm.bcast(reset_file, root=0)

    try:
        system.save_reset_checkpoint(reset_file, i_iter)
        _dispose_system(system)
        next_system = dft.System(checkpoint_in=reset_file)
        if rc.n_procs > 1:
            rc.comm.Barrier()
        return next_system
    finally:
        if rc.is_head:
            for suffix in ("", ".bak", ".part"):
                candidate = reset_file + suffix
                if os.path.exists(candidate):
                    os.remove(candidate)
        if rc.n_procs > 1:
            rc.comm.Barrier()
