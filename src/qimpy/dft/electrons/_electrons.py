from __future__ import annotations
from collections.abc import Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist

from qimpy import log, rc, TreeNode, dft
from qimpy.io import CheckpointPath, Checkpoint
from qimpy.mpi import ProcessGrid
from qimpy.lattice import Lattice, Kpoints, Kmesh, Kpath
from qimpy.symmetries import Symmetries
from qimpy.grid import FieldH
from qimpy.fluid import FluidTerm
from qimpy.dft.ions import Ions, LocalPS
from . import (
    Fillings,
    Basis,
    Density,
    DensityTerm,
    Functional,
    Kinetic,
    Nonlocal,
    Davidson,
    CheFSI,
    SCF,
    Minimize,
    LCAO,
    Wavefunction,
)
from ._density_terms import Hartree
from ._kpoints_change import (
    prepare_kpoint_transfer,
    transfer_band_scalars,
    transfer_wavefunctions,
)
from .xc import ExactExchange, XC


class Electrons(TreeNode):
    """Electronic subsystem"""

    group: dist.ProcessGroup  #: Net electrons process group (k-points + bands/basis)
    kpoints: Kpoints  #: Set of kpoints (mesh or path)
    spin_polarized: bool  #: Whether calculation is spin-polarized
    spinorial: bool  #: Whether calculation is relativistic / spinorial
    n_spins: int  #: Number of spin channels
    n_spinor: int  #: Number of spinor components
    w_spin: float  #: Spin weight (degeneracy factor)
    fillings: Fillings  #: Occupation factor / smearing scheme
    basis: Basis  #: Plane-wave basis for wavefunctions
    xc: XC  #: Exchange-correlation functional
    density: Density  #: Electron density and registered grid-density terms
    functionals: list[Functional]  #: Registered electronic functionals
    diagonalize: Davidson  #: Hamiltonian diagonalization method
    optimize: SCF | Minimize  #: Electronic optimization: SCF or variational minimize
    converge_empty_states: bool  #: Whether to converge empty bands after optimization
    C: Wavefunction  #: Electronic wavefunctions
    _n_bands_done: int  #: Number of bands in C that have been initialized
    fixed_H: (
        str | dft.System
    )  #: Fix Hamiltonian to checkpoint filename or converged System
    lcao: LCAO | None  #: If present, use LCAO initialization
    eig: torch.Tensor  #: Electronic orbital eigenvalues
    deig_max: float  #: Estimate of accuracy of current `eig`

    def __init__(
        self,
        *,
        process_grid: ProcessGrid,
        lattice: Lattice,
        ions: Ions,
        symmetries: Symmetries,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        k_mesh: dict | Kmesh | None = None,
        k_path: dict | Kpath | None = None,
        k_points: dict | Kpoints | None = None,
        spin_polarized: bool = False,
        spinorial: bool = False,
        fillings: dict | Fillings | None = None,
        basis: dict | Basis | None = None,
        xc: dict | XC | None = None,
        fixed_H: str | dft.System = "",
        read_wavefunction: bool = True,
        lcao: dict | bool | LCAO | None = None,
        davidson: dict | Davidson | None = None,
        chefsi: dict | CheFSI | None = None,
        scf: dict | SCF | None = None,
        minimize: dict | Minimize | None = None,
        converge_empty_states: bool = False,
        save: Mapping[str, str | Sequence[str]] | str | None = None,
    ) -> None:
        """Initialize from components and/or dictionary of options.

        Parameters
        ----------
        lattice
            Lattice (unit cell) to associate with electronic wave functions
        ions
            Ionic system interacting with the electrons
        symmetries
            Symmetries for k-point reduction and density symmetrization
        k_mesh
            :yaml:`Uniform k-point mesh for Brillouin-zone integration.`
            Specify only one of k_mesh, k_path, or k_points.
        k_path
            :yaml:`Path of k-points through Brillouin zone.`
            (Usually for band structure calculations.)
            Specify only one of k_mesh, k_path, or k_points.
        k_points
            :yaml:`Explicit list of k-points and integration weights.`
            Specify only one of k_mesh, k_path, or k_points.
        spin_polarized
            :yaml:`Whether system has spin polarization / magnetization.`
            (True if system breaks time reversal symmetry, else False.)
            Spin polarization is treated explicitly with two sets of orbitals
            for up and down spins if spinorial = False, and implicitly by each
            orbital being spinorial if spinorial = True.
        spinorial
            :yaml:`Whether to perform relativistic / spin-orbit calculations.`
            If True, calculations will use 2-component spinorial wavefunctions.
        fillings
            :yaml:`Electron occupations and charge / magnetization control.`
        basis
            :yaml:`Wavefunction basis set (plane waves).`
        xc
            :yaml:`Exchange-correlation functional.`
        fixed_H
            :yaml:`Fix Hamiltonian from checkpoint file of this name, or a converged System.`
            This is useful for band structure calculations along high-symmetry
            k-point paths, or for converging large numners of empty states.
            Default: don't fix Hamiltonian i.e. self-consistent calculation.
        lcao
            :yaml:`Linear combination of atomic orbitals parameters.`
            Set to False to disable and to start with bandwidth-limited
            random numbers instead. (If starting from a checkpoint with
            wavefunctions, this option has no effect.)
        davidson
            :yaml:`Davidson diagonalization of Kohm-Sham Hamiltonian.`
            Specify only one of davidson or chefsi.
        chefsi
            :yaml:`CheFSI diagonalization of Kohm-Sham Hamiltonian.`
            Uses the Chebyshev Filter Subspace Iteration (CheFSI) method,
            which can be advantageous for large number of bands being computed
            in parallel over a large number of processes.
            Specify only one of davidson or chefsi.
        scf
            :yaml:`Self-consistent field (SCF) iteration parameters.`
            Specify only one of scf or minimize (defaults to scf).
        minimize
            :yaml:`Variational electronic total/free-energy minimization parameters.`
            Specify only one of scf or minimize (defaults to scf).
        converge_empty_states
            :yaml:`Converge empty orbitals after electronic optimization.`
        save
            :yaml:`Variables to save in checkpoints for each stage.`
            Supported variables: ``C``, ``eig`` (group ``state``), ``n``, ``tau``,
            ``n_aug`` (group ``density``), and ``V_ks``, ``V_tau``, ``V_aug_offset``
            (group ``potential``), depending on active functionals and pseudopotentials.
        """
        super().__init__(save=save)
        log.info("\n--- Initializing Electrons ---")

        # Initialize k-points:
        self.add_child_one_of(
            "kpoints",
            checkpoint_in,
            TreeNode.ChildOptions(
                "k-mesh",
                Kmesh,
                k_mesh,
                process_grid=process_grid,
                symmetries=symmetries,
                lattice=lattice,
                allow_inversion=not (spinorial and spin_polarized),
            ),
            TreeNode.ChildOptions(
                "k-path",
                Kpath,
                k_path,
                process_grid=process_grid,
                lattice=lattice,
            ),
            TreeNode.ChildOptions(
                "k-points",
                Kpoints,
                k_points,
                process_grid=process_grid,
            ),
            have_default=True,
        )
        self.group = process_grid.get_group("kb")
        self._k_transfer, self._k_matched = prepare_kpoint_transfer(
            checkpoint_in, self.kpoints, lattice
        )

        # Initialize spin:
        self.spin_polarized = spin_polarized
        self.spinorial = spinorial
        if spinorial and spin_polarized:
            if isinstance(self.kpoints, Kmesh) and self.kpoints.use_inversion:
                raise ValueError(
                    "k-inversion symmetry is invalid for spinorial spin-polarized mode"
                )
        # --- set # spinor components, # spin channels and weight
        self.n_spinor = 2 if spinorial else 1
        self.n_spins = 2 if (spin_polarized and not spinorial) else 1
        self.w_spin = 2 // (self.n_spins * self.n_spinor)  # spin weight
        log.info(
            f"n_spins: {self.n_spins}  n_spinor: {self.n_spinor}"
            f"  w_spin: {self.w_spin}"
        )

        # Initialize fillings:
        self.add_child(
            "fillings",
            Fillings,
            fillings,
            checkpoint_in,
            ions=ions,
            electrons=self,
        )

        # Initialize wave-function basis:
        self.add_child(
            "basis",
            Basis,
            basis,
            checkpoint_in,
            process_grid=process_grid,
            lattice=lattice,
            ions=ions,
            symmetries=symmetries,
            kpoints=self.kpoints,
            n_spins=self.n_spins,
            n_spinor=self.n_spinor,
        )

        # Initialize exchange-correlation functional:
        self.add_child(
            "xc",
            XC,
            xc,
            checkpoint_in,
            spin_polarized=spin_polarized,
            ions=ions,
            symmetries=symmetries,
            n_spinor=self.n_spinor,
        )

        # Initialize DFT+U / EXX / semi-local parameters in xc above; functionals are
        # registered in `initialize_functionals` after `system.grid` and `fluid` exist.

        # Initial wavefunctions and eigenvalues:
        self._n_bands_done = 0
        self.C = Wavefunction(self.basis, n_bands=self.fillings.n_bands)
        if read_wavefunction and (cp_C := checkpoint_in.member("C")):
            if not self._k_matched:
                log.info(
                    "Note: k-points incompatible with checkpoint; "
                    "reinitializing wavefunctions."
                )
            elif (self._k_transfer is not None) or self.basis.changed_from_checkpoint:
                self.C, self._n_bands_done = transfer_wavefunctions(
                    self.basis, checkpoint_in, self._k_transfer, self.fillings.n_bands
                )
            else:
                self._n_bands_done = self.C.read(cp_C)
        self.eig = torch.zeros(
            self.C.coeff.shape[:3], dtype=torch.double, device=rc.device
        )
        self.deig_max = np.nan  # eigenvalues completely wrong
        if self._k_matched and (cp_eig := checkpoint_in.member("eig")):
            if (
                transfer_band_scalars(
                    cp_eig, self.eig, self.kpoints.division, self._k_transfer
                )
                == self.fillings.n_bands
            ):
                self.deig_max = np.inf  # not fully wrong, but accuracy unknown
        self.fixed_H = fixed_H if isinstance(fixed_H, dft.System) else str(fixed_H)
        assert self.fixed_H or (not isinstance(self.kpoints, Kpath))

        # Initialize LCAO subspace initializer:
        if isinstance(lcao, (bool, np.bool_)):
            if lcao:
                raise ValueError("lcao must be False or LCAO parameters")
            self.lcao = None
        else:
            self.add_child("lcao", LCAO, lcao, checkpoint_in, group=self.group)

        # Initialize diagonalizer:
        self.add_child_one_of(
            "diagonalize",
            checkpoint_in,
            TreeNode.ChildOptions(
                "davidson",
                Davidson,
                davidson,
                electrons=self,
            ),
            TreeNode.ChildOptions(
                "chefsi",
                CheFSI,
                chefsi,
                electrons=self,
            ),
            have_default=True,
        )
        log.info("\nDiagonalization: " + repr(self.diagonalize))

        # Initialize electronic optimizer (SCF or variational minimize):
        self.add_child_one_of(
            "optimize",
            checkpoint_in,
            TreeNode.ChildOptions("scf", SCF, scf, group=self.group),
            TreeNode.ChildOptions("minimize", Minimize, minimize, group=self.group),
            have_default=True,
        )
        self.converge_empty_states = bool(converge_empty_states)

    def initialize_functionals(
        self, system: dft.System, cp_el: CheckpointPath = CheckpointPath()
    ) -> None:
        """Register electronic functionals and load checkpoint density if present.
        Called from `System.__init__` once `system.grid` and `system.fluid` exist."""
        # Note: Nonlocal and Density are coupled for ultrasoft pseudopotentials via
        # augmentation charge/potential (`ions.D_eff` and `density.n_tilde.grad`).
        self.functionals = []
        self.register(Kinetic())
        self.register(Nonlocal())
        density_terms: list[DensityTerm] = [Hartree(), LocalPS()]
        if self.xc._functionals:
            density_terms.insert(0, self.xc)
        if system.fluid.enabled:
            density_terms.append(FluidTerm(system.fluid))
        self.density = Density(system, density_terms, cp_el)
        self.register(self.density)
        if self.xc.plus_U:
            self.xc.plus_U.configure_save_variables(has_rho=not bool(self.fixed_H))
            self.register(self.xc.plus_U)
        if self.xc.exact_exchange:
            self.register(self.xc.exact_exchange)

    def initialize_wavefunctions(self, system: dft.System) -> None:
        """Initialize wavefunctions to LCAO / random (if not from checkpoint).
        (This needs to happen after ions have been updated in order to get
        atomic orbitals, which in turn depends on electrons.__init__ being
        completed; hence this is outside the __init__.)"""
        n_atomic = 0
        if (self.lcao is not None) and not self._n_bands_done:
            n_atomic = system.ions.n_atomic_orbitals(self.n_spinor)
            log.info(f"Setting {n_atomic} bands of wavefunctions C to atomic orbitals")
            if n_atomic < self.C.n_bands():
                self.C[:, :, :n_atomic] = system.ions.get_atomic_orbitals(self.basis)
            else:
                self.C = system.ions.get_atomic_orbitals(self.basis)
            self._n_bands_done = n_atomic
        if self._n_bands_done < self.fillings.n_bands:
            log.info(
                "Randomizing {} bands of wavefunctions C ".format(
                    f"{self.fillings.n_bands - self._n_bands_done}"
                    if self._n_bands_done
                    else "all"
                )
            )
            self.C.randomize(b_start=self._n_bands_done)
            self._n_bands_done = self.C.n_bands()
        # Diagonalize LCAO subspace hamiltonian:
        if n_atomic:
            log.info("Setting wavefunctions to LCAO eigenvectors")
            assert self.lcao is not None
            self.lcao.update(system)
        else:
            self.C = self.C.orthonormalize()  # For random / checkpoint case

    @property
    def n_densities(self) -> int:
        """Number of electron density / magnetization components in `n`."""
        return (4 if self.spinorial else 2) if self.spin_polarized else 1

    @property
    def need_Mvec(self) -> bool:
        """Whether electron densities should contain a magnetization vector."""
        return self.spinorial and self.spin_polarized

    @property
    def need_full_projectors(self) -> bool:
        """Whether full-basis projectors are necessary."""
        need_exx_proj = (
            (hasattr(self, "xc") and bool(self.xc.exact_exchange))
            or any(
                isinstance(f, ExactExchange) and bool(f)
                for f in getattr(self, "functionals", ())
            )
        ) and self.basis.ions.has_ultrasoft
        return (isinstance(self.diagonalize, CheFSI) or need_exx_proj) and (
            self.basis.division.n_procs > 1
        )

    @property
    def n_tilde(self) -> FieldH:
        """Electron density (and magnetization, if `spin_polarized`)."""
        return self.density.n_tilde

    @n_tilde.setter
    def n_tilde(self, value: FieldH) -> None:
        self.density.n_tilde = value

    @property
    def tau_tilde(self) -> FieldH:
        """KE density (only for meta-GGAs)."""
        return self.density.tau_tilde

    @tau_tilde.setter
    def tau_tilde(self, value: FieldH) -> None:
        self.density.tau_tilde = value

    def initialize_fixed_hamiltonian(self, system: dft.System) -> None:
        """Load converged state across functionals from `fixed_H` System/checkpoint."""
        assert self.fixed_H
        if isinstance(self.fixed_H, dft.System):
            system_H = self.fixed_H
        else:
            need_C = bool(
                self.xc.exact_exchange and self.xc.exact_exchange.scale_factor
            )
            with Checkpoint(self.fixed_H) as cp:
                system_H = dft.System(
                    checkpoint_in=CheckpointPath(cp),
                    process_grid_shape=(int(system.process_grid.shape[0]), -1, -1),
                    read_wavefunction=need_C,
                )
        for functional in self.functionals:
            functional.load_fixed_hamiltonian(system, system_H)
        # Use mu from converged reference system for fillings:
        self.fillings.mu = system_H.electrons.fillings.mu
        self.fillings.mu_constrain = True  # make sure it's not updated
        log.info(f"  Set mu: {self.fillings.mu}  constrained: True")

    def register(self, functional: Functional) -> None:
        """Register an electronic energy functional."""
        if functional not in self.functionals:
            self.functionals.append(functional)
            if self.need_full_projectors and (self.basis.ions.beta_full is None):
                self.basis.ions.beta_full = self.basis.ions._get_projectors(
                    self.basis, full_basis=True
                )

    def update_density(self, system: dft.System) -> None:
        """Update electron density and orbital moments from wavefunctions and fillings."""
        for functional in self.functionals:
            functional.update_density(system)

    def update_potential(self, system: dft.System, requires_grad: bool = True) -> None:
        """Update density-mediated energy terms and electron potentials.
        If `requires_grad` is False, only compute the energy (skip the potentials)."""
        for functional in self.functionals:
            functional.update_potential(system, requires_grad=requires_grad)

    def update(self, system: dft.System, requires_grad: bool = True) -> None:
        """Update electronic system to current wavefunctions and eigenvalues.
        This updates occupations, density, potential and electronic energy.
        If `requires_grad` is False, only compute the energy (skip the potentials)."""
        self.fillings.update(system.energy)
        self.update_density(system)
        self.update_potential(system, requires_grad)
        for functional in self.functionals:
            functional.update_energy(system)

    def hamiltonian(self, C: Wavefunction) -> Wavefunction:
        """Apply electronic Hamiltonian on wavefunction `C`"""
        HC = C.zeros_like()
        for functional in self.functionals:
            functional.add_hamiltonian(C, HC)
        return HC

    def accumulate_geometry_grad(self, system: dft.System) -> None:
        """Accumulate geometry gradient contributions of electronic energy.
        Each contribution is accumulated to a `grad` attribute,
        only if the corresponding `requires_grad` is enabled.
        Force contributions are accumulated to `system.ions.positions.grad`.
        Stress contributions are accumulated to `system.lattice.grad`.
        Gradients with respect to ionic scalar fields are accumulated to
        `system.ions.Vloc_tilde.grad`, `system.ions.n_core_tilde.grad`
        and `system.ions.rho_tilde.grad`.
        """
        C_occ = self.C[:, :, : self.fillings.n_bands]
        wf = self.fillings.f * self.basis.w_sk
        # Note: Nonlocal reads density.n_tilde.grad (`V_ks`), while
        # Density does not overwrite it in accumulate_geometry_grad.
        for functional in self.functionals:
            functional.accumulate_geometry_grad(system, C_occ, wf)

    def run(self, system: dft.System, suffix: str = "") -> None:
        """Run any actions specified in the input."""
        if self.fixed_H:
            log.info(f"\n--- Fixed-Hamiltonian optimization{suffix} ---\n")
            self.initialize_fixed_hamiltonian(system)
            self.initialize_wavefunctions(system)  # LCAO / randomize
            self.diagonalize()
            self.fillings.update(system.energy)
            # Replace energy with Eband:
            system.energy.clear()
            system.energy["Eband"] = self.diagonalize.get_Eband()
        else:
            if system.fluid.enabled and (not self._n_bands_done):
                # Disable fluid and fixed-mu:
                system.fluid.enabled = False
                mu, mu_constrain = self.fillings.mu, self.fillings.mu_constrain
                self.fillings.mu, self.fillings.mu_constrain = np.nan, False
                self.run(system, suffix=" (initial vacuum run)")
                log.info(
                    "\nVacuum energy after initial minimize, "
                    f"{system.energy.name} = {float(system.energy):.16f}"
                )
                # Restore fluid and fixed-mu:
                system.fluid.enabled = True
                delta_mu = mu - self.fillings.mu
                self.fillings.mu, self.fillings.mu_constrain = mu, mu_constrain
                if self.fillings.mu_constrain:
                    n_electrons = self.fillings.n_electrons
                    log.info(f"Shifting eigs by {delta_mu:f} to keep {n_electrons=:f}")
                    self.eig += delta_mu
            log.info(f"\n--- Electronic optimization{suffix} ---\n")
            self.initialize_wavefunctions(system)  # LCAO / randomize
            self.optimize.update(system)
            self.optimize.optimize()
            if self.converge_empty_states and (not suffix):
                self.converge_empty(system)

    def converge_empty(self, system: dft.System | None = None) -> None:
        """Converge occupied and empty states via `self.diagonalize` at fixed potential."""
        log.info("\n--- Converging empty states ---\n")
        exx = self.xc.exact_exchange if hasattr(self, "xc") else None
        use_ace = (
            (exx is not None) and bool(exx) and exx.use_ace and (system is not None)
        )
        if use_ace:
            assert (exx is not None) and (system is not None)
            self.fillings.update(system.energy)
            exx.update_ace(system)
        try:
            self.diagonalize()
        finally:
            if use_ace:
                assert exx is not None
                exx.clear_ace()
        n_bands = self.fillings.n_bands
        if self.C.n_bands() > n_bands:
            self.C = self.C[:, :, :n_bands]
            self.eig = self.eig[:, :, :n_bands]

    def save_variable_groups(self) -> dict[str, str | None]:
        variables: dict[str, str | None] = {"eig": "state", "C": "state"}
        if hasattr(self, "density"):
            variables.update(
                self.density.save_variable_groups(fixed_H=bool(self.fixed_H))
            )
        return variables

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["spin_polarized"] = self.spin_polarized
        attrs["spinorial"] = self.spinorial
        attrs["fixed_H"] = (
            self.fixed_H
            if isinstance(self.fixed_H, str)
            else (self.fixed_H.get_checkpoint_filename("end") or "")
        )
        self.density.save_checkpoint(cp_path, variables)
        if "eig" in variables:
            self.fillings.write_band_scalars(cp_path.relative("eig"), self.eig)
        if "C" in variables:
            n_bands = self.fillings.n_bands
            self.C[:, :, :n_bands].write(cp_path.relative("C"))
        if self.lcao is None:
            attrs["lcao"] = False
        attrs["converge_empty_states"] = self.converge_empty_states
