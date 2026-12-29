from __future__ import annotations
from typing import Sequence, Callable, Protocol
import re

import torch

from qimpy import log, rc
from qimpy.profiler import StopWatch
from qimpy.io import (
    Checkpoint,
    CheckpointPath,
    Unit,
    InvalidInputException,
    TensorCompatible,
    cast_tensor,
    CheckpointContext,
)
from qimpy.mpi import ProcessGrid
from .. import BaseContactor, Material, TimeDependent, eval_at, fermi
from . import PackedHermitian, RelaxationTime, Lindblad, Light, PulseB, EMField


class DynamicsTerm(Protocol):
    """Definition of a coherent/incoherent term within AbInitio's rho_dot."""

    constant_params: dict[str, torch.Tensor]  #: Constant values of parameters

    def initialize_fields(self, params: dict[str, torch.Tensor]) -> None:
        """Initialize spatially-dependent fields / parameter sweeps per patch.
        Implement the part of `Material.initialize_fields` for current term.
        The `params` account for `constant_params` first and then override
        by any specified spatial dependent / parameter sweep values."""

    def rho_dot(self, rho: torch.Tensor, t: float) -> torch.Tensor:
        """Compute drho/dt given rho, with input and output in Schrodinger picture.
        Only compute one half of the result; hermitian conjugate is added later."""


class AbInitio(Material):
    """Ab initio material specification."""

    T: float
    mu: float
    rotation: torch.Tensor | None
    P: torch.Tensor  #: Momentum matrix elements
    S: torch.Tensor | None  #: Spin matrix elements
    L: torch.Tensor | None  #: Angular momentum matrix elements
    R: torch.Tensor | None  #: Position matrix elements (TODO: yet to be added)
    B: torch.Tensor | None  #: Constant applied external field
    evecs: torch.Tensor | None  #: Unitary rotations w.r.t data due to B, if any
    lindblad: Lindblad  #: ab-initio Lindblad scattering
    relaxation_time: RelaxationTime  #: semi-empirical relaxation time scattering
    light: Light  #: light-matter interactions
    pulseB: PulseB  #: magnetic field pulses
    observables: torch.Tensor  #: Observable matrix elements in Schrodinger picture
    observable_names: list[str]  #: list of observable names to be output
    dynamics_terms: dict[str, DynamicsTerm]  #: all active drho/dt contributions

    def __init__(
        self,
        *,
        file: str,
        T: float,
        mu: float = 0.0,
        rotation: TensorCompatible | None = None,
        orbital_zeeman: bool | None = None,
        B: TensorCompatible | None = None,
        observable_names: str | list[str] = "n",
        relaxation_time: RelaxationTime | dict | None = None,
        lindblad: Lindblad | dict | None = None,
        light: Light | dict | None = None,
        emField: EMField | dict | None = None,
        pulseB: PulseB | dict | None = None,
        process_grid: ProcessGrid,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ):
        """
        Initialize ab initio material.

        Parameters
        ----------
        file
            :yaml:`Name of HDF5 file to load materials data from.`
        T
            :yaml:`Temperature.`
        mu
            :yaml:`Chemical potential in equilbrium.`
        rotation
            :yaml:`3 x 3 rotation matrix from material to simulation frame.`
            If unspecified (default), no rotation is performed.
        orbital_zeeman
            :yaml:`Whether to include L matrix elements in Zeeman coupling.`
            The default None amounts to using L if available in the data.
        relaxation_time
            :yaml:`Relaxation-time approximation to scattering.`
            Multiple scattering types specified will all contirbute independently.
        lindblad
            :yaml:`Ab-initio lindblad scattering.`
            Multiple scattering types specified will all contirbute independently.
        light
            :yaml:`Light-matter interaction (coherent / Lindblad).`
        pulseB
            :yaml:`Magnetic field pulses.`
        emField
            :yaml:`Electromagnetic fields.`
        observable_names
            :yaml:`Control which observables will be output.`
            Specify either as a list of names, or a comma-separated string.
            Supported variables:

                * n: number density
                * jx, jy: number flux components
                * Sx, Sy, Sz: spin density components
                * jx_Sx, jx_Sy, ...: spin flux, where jx_Sy = Sy flux along x direction

            By default, only n (number density) is output.
        """
        super().__init__()
        self.file = file
        self.orbital_zeeman = orbital_zeeman
        self.mu = mu
        self.rotation = None if rotation is None else cast_tensor(rotation)
        watch = StopWatch("Dynamics.read_checkpoint")
        with Checkpoint(file) as data_file:
            attrs = data_file.attrs
            spinorial = bool(attrs["spinorial"])
            haveL = bool(attrs["haveL"])
            haveAdj = "k_adj" in data_file
            if orbital_zeeman is None:
                useL = haveL
            else:
                useL = orbital_zeeman
                if useL and not haveL:
                    raise InvalidInputException(
                        f"L not available in {file} for orbital-zeeman"
                    )
            if T > (Tmax := float(attrs["Tmax"])) * (1 + 1e-6):
                raise InvalidInputException(f"{T=} exceeds {Tmax=}")
            self.T = T
            wk = 1 / float(attrs["nkTot"])
            nk, n_bands = data_file["E"].shape
            log.info(f"Initializing AbInitio material with {nk=} and {n_bands=}")
            self.initialize(
                wk=torch.tensor([wk], device=rc.device),
                nk=nk,
                n_bands=n_bands,
                n_dim=3,
                process_grid=process_grid,
            )

            self.k[:] = self.read_scalars(data_file, "k")
            self.E[:] = self.read_scalars(data_file, "E")
            self.k_adj = self.read_vectors(data_file, "k_adj") if haveAdj else None
            # Bit of a hack
            self.R = self.read_vectors_attr(data_file, "R") if "R" in attrs else None
            self.P = self.read_vectors(data_file, "P")
            self.S = self.read_vectors(data_file, "S") if spinorial else None
            self.L = self.read_vectors(data_file, "L") if useL else None
            watch.stop()

            # Apply constant magnetic field, if any:
            if B is None:
                self.B = None
                self.evecs = None
            else:
                self.B = cast_tensor(B)
                assert self.B.shape == (3,)
                H0 = torch.diag_embed(self.E) + self.zeemanH(self.B)
                self.E[:], self.evecs = torch.linalg.eigh(H0)
                self.apply_evecs(self.P)
                self.apply_evecs(self.S)  # skips if None automatically
                self.apply_evecs(self.L)  # skips if None automatically

            self.v = torch.einsum("kibb->kbi", self.P).real
            self.eye_bands = torch.eye(n_bands, device=rc.device)
            self.packed_hermitian = PackedHermitian(n_bands)

            # Zeroth order Hamiltonian and density matrix:
            H0 = torch.diag_embed(self.E.to(torch.complex128))[None]
            self.rho0, _, _ = self.rho_fermi(H0, self.mu)

            # Initialize optional terms in the dynamics
            self.dynamics_terms = {}

            if (relaxation_time is not None) or checkpoint_in.member("relaxation_time"):
                self.add_child(
                    "relaxation_time",
                    RelaxationTime,
                    relaxation_time,
                    checkpoint_in,
                    ab_initio=self,
                )
                self.dynamics_terms["relaxation_time"] = self.relaxation_time

            if (lindblad is not None) or checkpoint_in.member("lindblad"):
                self.add_child(
                    "lindblad",
                    Lindblad,
                    lindblad,
                    checkpoint_in,
                    ab_initio=self,
                    data_file=data_file,
                )
                self.dynamics_terms["lindblad"] = self.lindblad

            if (light is not None) or checkpoint_in.member("light"):
                self.add_child("light", Light, light, checkpoint_in, ab_initio=self)
                self.dynamics_terms["light"] = self.light

            if (emField is not None) or checkpoint_in.member("emField"):
                self.add_child(
                    "emField", EMField, emField, checkpoint_in, ab_initio=self
                )
                self.dynamics_terms["emField"] = self.emField

            if (pulseB is not None) or checkpoint_in.member("pulseB"):
                self.add_child("pulseB", PulseB, pulseB, checkpoint_in, ab_initio=self)
                self.dynamics_terms["pulseB"] = self.pulseB

        # Control output observables:
        if isinstance(observable_names, str):
            observable_names = observable_names.split(",")
        if not observable_names:
            observable_names = ["n"]  # Don't allow empty observables list for now
        dir_name_to_index = {"x": 0, "y": 1, "z": 2}
        match_j = re.compile("j[x-z]$")
        match_jd = re.compile("jd[x-z]$")
        match_S = re.compile("S[x-z]$")
        match_j_S = re.compile("j[x-z]_S[x-z]$")
        match_L = re.compile("L[x-z]$")
        match_j_L = re.compile("j[x-z]_L[x-z]$")
        observables = []
        for observable_name in observable_names:
            if observable_name == "n":
                eye_bands = torch.eye(n_bands, device=rc.device, dtype=torch.complex128)
                observables.append(eye_bands.repeat(self.nk_mine, 1, 1))
            elif match_j.match(observable_name):
                observables.append(self.P[:, dir_name_to_index[observable_name[1]]])
            elif match_jd.match(observable_name):
                P_diag = torch.diag_embed(
                    self.v[:, :, dir_name_to_index[observable_name[2]]]
                )
                observables.append(P_diag)
            elif match_S.match(observable_name):
                if self.S is None:
                    raise InvalidInputException(f"{observable_name=} unavailable")
                observables.append(self.S[:, dir_name_to_index[observable_name[1]]])
            elif match_j_S.match(observable_name):
                if self.S is None:
                    raise InvalidInputException(f"{observable_name=} unavailable")
                Pi = self.P[:, dir_name_to_index[observable_name[1]]]
                Sj = self.S[:, dir_name_to_index[observable_name[4]]]
                observables.append(0.5 * (Pi @ Sj + Sj @ Pi))
            elif match_L.match(observable_name):
                if self.L is None:
                    raise InvalidInputException(f"{observable_name=} unavailable")
                observables.append(self.L[:, dir_name_to_index[observable_name[1]]])
            elif match_j_L.match(observable_name):
                if self.L is None:
                    raise InvalidInputException(f"{observable_name=} unavailable")
                Pi = self.P[:, dir_name_to_index[observable_name[1]]]
                Lj = self.L[:, dir_name_to_index[observable_name[4]]]
                observables.append(0.5 * (Pi @ Lj + Lj @ Pi))
            else:
                raise InvalidInputException(f"{observable_name=} is not supported")
        self.observables = torch.stack(observables, dim=0)
        self.observable_names = list(observable_names)
        self.include_coherent = False

    def _save_checkpoint(
        self, cp_path: CheckpointPath, context: CheckpointContext
    ) -> list[str]:
        attrs = cp_path.attrs
        attrs["file"] = self.file
        attrs["T"] = self.T
        attrs["mu"] = self.mu
        if self.rotation is not None:
            attrs["rotation"] = self.rotation.to(rc.cpu)
        if self.orbital_zeeman is not None:
            attrs["orbital_zeeman"] = self.orbital_zeeman
        if self.B is not None:
            attrs["B"] = self.B.to(rc.cpu)
        attrs["observable_names"] = ",".join(self.observable_names)
        return list(attrs.keys())

    def initialize_fields(
        self, rho: torch.Tensor, params: dict[str, torch.Tensor]
    ) -> None:
        self.initialize_fields_local(rho, **params)

    def initialize_fields_local(
        self,
        rho: torch.Tensor,
        *,
        pumpB: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        if pumpB is not None:
            H0 = torch.diag_embed(self.E) + self.zeemanH(pumpB)
            rho[:] = self.rho_fermi(H0, self.mu)[0].flatten(-3, -1)

        for term_name, dynamics_term in self.dynamics_terms.items():
            params = dict(**dynamics_term.constant_params)  # default constant values
            prefix = f"{term_name}_"
            # Override with any varying versions:
            for key, value in kwargs.items():
                if key.startswith(prefix):
                    params[key.replace(prefix, "")] = value
            dynamics_term.initialize_fields(params)

    def read_scalars(self, data_file: Checkpoint, name: str) -> torch.Tensor:
        """Read quantities that don't transform with rotations from data_file."""
        return CheckpointPath(data_file).read(name, division=self.k_division, dim=0)

    def read_vectors_attr(self, data_file: Checkpoint, name: str) -> torch.Tensor:
        """Read quantities that transform as a vector with rotations from data_file
        (stored as attribute).
        The second index is assumed to be the Cartesian index."""
        result = rc.from_np(data_file.attrs[name][self.k_division.mine])
        if self.rotation is not None:
            result = torch.einsum(
                "ij, kj... -> ki...", self.rotation.to(result.dtype), result
            )
        return result

    def read_vectors(self, data_file: Checkpoint, name: str) -> torch.Tensor:
        """Read quantities that transform as a vector with rotations from data_file.
        The second index is assumed to be the Cartesian index."""
        result = CheckpointPath(data_file).read(name, division=self.k_division, dim=0)
        if self.rotation is not None:
            result = torch.einsum(
                "ij, kj... -> ki...", self.rotation.to(result.dtype), result
            )
        return result

    def apply_evecs(self, M: torch.Tensor | None) -> None:
        """Apply transformation by `evecs` to final two band dimensions.
        For convenience, handles optional tensors = None correctly."""
        if M is not None:
            assert self.evecs is not None
            M[:] = torch.einsum(
                "kba, k...bc, kcd -> k...ad", self.evecs.conj(), M, self.evecs
            )

    def schrodingerV(self, t: float) -> torch.Tensor:
        """Compute unitary rotations from interaction to Schrodinger picture."""
        phase = torch.exp((-1j * t) * self.E)
        return torch.einsum("ka, kb -> kab", phase, phase.conj())

    def zeemanH(self, B: torch.Tensor) -> torch.Tensor:
        """Get Zeeman Hamiltonian due to specified external magnetic fields."""
        g_e = Unit.MAP["g_e"]  # spin gyromagnetic ratio magnitude
        muB_B = (B * Unit.MAP["mu_B"]).to(torch.complex128)
        H = torch.einsum("...i, kiab -> ...kab", muB_B * g_e * 0.5, self.S)
        if self.L is not None:
            H += torch.einsum("...i, kiab -> ...kab", muB_B, self.L)
        return H

    def rho_fermi(
        self, H: torch.Tensor, mu: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the equilibrium density matrix corresponding to `H`.
        Also return the energies and eigenvectors of `H`."""
        E, V = torch.linalg.eigh(H)
        f = fermi(E, mu, self.T)
        rho = torch.einsum("...ab, ...b, ...cb -> ...ac", V, f, V.conj())
        return self.packed_hermitian.pack(rho), E, V

    def get_contactor(
        self, n: torch.Tensor, **kwargs
    ) -> Callable[[float], torch.Tensor]:
        return Contactor(self, n, **kwargs)

    def get_reflector(
        self, n: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:  # absorbing boundary
        return torch.zeros_like

    def rho_dot(self, rho: torch.Tensor, t: float) -> torch.Tensor:
        """Overall drho/dt in interaction picture.
        Input and output rho are in packed (real) form."""
        if not self.dynamics_terms and not self.include_coherent:
            return torch.zeros_like(rho)
        watch = StopWatch("AbInitio.rho_dot_pre")
        rho = rho.unflatten(-1, (self.nk_mine, self.n_bands, self.n_bands))

        # Switch to Schrodinger picture for scattering / coherent evolution:
        ph = self.packed_hermitian
        phase = self.schrodingerV(t)
        rho_I = ph.unpack(rho)  # interaction picture, unpacked to complex
        rho_S = rho_I * phase
        watch.stop()

        # Compute rho_dot (upto an overall +h.c.) in Schrodinger picture:
        rho_dot_S = torch.zeros_like(rho_S)
        if self.include_coherent:
            rho_dot_S += 1j * torch.einsum("...kab, kb -> ...kab", rho_S, self.E)
        for dynamics_term in self.dynamics_terms.values():
            rho_dot_S += dynamics_term.rho_dot(rho_S, t)

        # Convert result back to interaction picture:
        watch = StopWatch("AbInitio.rho_dot_post")
        rho_dot_I = rho_dot_S * phase.conj()
        rho_dot_I += rho_dot_I.conj().swapaxes(-1, -2)  # + h.c.
        result = ph.pack(rho_dot_I).flatten(-3, -1)
        watch.stop()
        return result

    def get_observable_names(self) -> list[str]:
        return self.observable_names

    def get_observables(self, t: float) -> torch.Tensor:
        ph = self.packed_hermitian
        phase_conj = self.schrodingerV(t)[None, :].conj()
        observablesI = self.observables * phase_conj  # switch to interaction picture
        return (ph.pack(observablesI) * ph.w_overlap).flatten(1, 3)

    def get_flux_indices(self) -> list[int]:
        # Only generate flux for particle number (charge) if present:
        return [i for i, name in enumerate(self.observable_names) if name == "n"]


class Contactor(BaseContactor):
    """Contact with fixed or time-dependent chemical potential and magnetic field."""

    ab_initio: AbInitio  #: Corresponding AbInitio instance
    dmu: TimeDependent[float]
    Bfield: TimeDependent[Sequence[float]]

    def __init__(
        self,
        ab_initio: AbInitio,
        n: torch.Tensor,
        *,
        dmu: TimeDependent[float] = 0.0,
        Bfield: TimeDependent[Sequence[float]] = (0.0, 0.0, 0.0),
    ) -> None:
        self.ab_initio = ab_initio
        self.dmu = dmu
        self.Bfield = Bfield
        self._has_dynamic_B = callable(Bfield)
        if not self._has_dynamic_B:
            assert not callable(Bfield)
            H0 = torch.diag_embed(ab_initio.E) + ab_initio.zeemanH(
                torch.as_tensor(Bfield, device=rc.device).reshape(1, -1)
            )
            self._E0, self._V0 = torch.linalg.eigh(H0)
        self.init_cache(dmu, Bfield)

    def _update(self, t: float) -> None:
        ab_initio = self.ab_initio
        dmu_t = eval_at(self.dmu, t)
        if self._has_dynamic_B:
            B_t = eval_at(self.Bfield, t)
            H0 = torch.diag_embed(ab_initio.E) + ab_initio.zeemanH(
                torch.as_tensor(B_t, device=rc.device).reshape(1, -1)
            )
            E, V = torch.linalg.eigh(H0)
        else:
            E, V = self._E0, self._V0
        f = fermi(E, ab_initio.mu + dmu_t, ab_initio.T)
        self.rho_contact = torch.einsum("...ab, ...b, ...cb -> ...ac", V, f, V.conj())

    def __call__(self, t: float) -> torch.Tensor:
        """Return interaction-picture contact distribution at time `t`."""
        rho0_S = self._get_cached(t)
        ab_initio = self.ab_initio
        ph = ab_initio.packed_hermitian
        phase = ab_initio.schrodingerV(t)
        return torch.flatten(ph.pack(rho0_S * phase.conj()))
