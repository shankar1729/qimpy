from __future__ import annotations
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from numbers import Integral
from typing import NamedTuple

import numpy as np
import torch
import torch.distributed as dist

from qimpy import rc, log, TreeNode, Energy, dft
from qimpy.profiler import stopwatch
from qimpy.dft.ions import Ions
from qimpy.io import CheckpointPath, fmt, Default, cast_default
from qimpy.mpi import globalreduce


class SmearingResults(NamedTuple):
    f: torch.Tensor  #: Occupation factors
    f_eig: torch.Tensor  #: Energy derivative of occupation factor
    S: torch.Tensor  #: Entropy contribution


SmearingFunc = Callable[[torch.Tensor, float | torch.Tensor, float], SmearingResults]


class Fillings(TreeNode):
    """Electron occupation factors (smearing)"""

    electrons: dft.electrons.Electrons
    n_electrons_neutral: float  #: Number of electrons for neutral case
    n_electrons: float  #: Number of electrons
    n_bands_min: int  #: Minimum number of bands to accomodate `n_electrons`
    n_bands: int  #: Number of bands to calculate
    n_bands_extra: int  #: Number of extra bands during diagonalization
    smearing: str | None  #: Smearing method name
    sigma: float | None  #: Gaussian width (:math:`2k_BT` for Fermi)
    mu: float  #: Electron chemical potential
    mu_constrain: bool  #: Whether to constrain chemical potential
    charge_step_max: float  #: Max fractional change of `n_electrons` per step
    _n_step_max: float  #: Effective per-step electron-count limit [e]
    B: torch.Tensor  #: Magnetic field (vector in spinorial mode)
    M: torch.Tensor  #: Total magnetization (vector in spinorial mode)
    M_constrain: bool  #: Whether to constrain magnetization
    f: torch.Tensor  #: Electronic occupations
    f_eig: torch.Tensor  #: Derivative of `f` with electronic eigenvalues
    _smearing_func: SmearingFunc | None  #: Smearing function calculator

    def __init__(
        self,
        *,
        ions: Ions,
        electrons: dft.electrons.Electrons,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        charge: float = 0.0,
        smearing: str = "gauss",
        sigma: float = 0.002,
        kT: float | None = None,
        mu: float = np.nan,
        mu_constrain: bool = False,
        charge_step_max: float = 0.01,
        B: float | Sequence[float] = 0.0,
        M: float | Sequence[float] = 0.0,
        M_constrain: bool = False,
        n_bands: int | str | Default[str] = Default("atomic"),
        n_bands_extra: int | str | Default[str] = Default("x0.1"),
        save: Mapping[str, str | Sequence[str]] | str | None = None,
    ) -> None:
        r"""Initialize occupation factor (smearing) scheme.

        Parameters
        ----------
        charge
            :yaml:`Net charge of electrons + ions in e units.`
            This determines n_electrons = ions.Z_tot - charge.
        smearing : {'gauss', 'fermi', 'cold', 'mp1', False}, default: 'gauss'
            :yaml:`Smearing method for setting electron occupations.`
            Here 'gauss', 'fermi', 'cold', 'mp1' select Gaussian, Fermi-Dirac,
            Cold and first order Methfessel-Paxton (MP1) smearing respectively.
            Use False (or None) to disable smearing and keep the electron
            occupations fixed at their initial values.
        sigma
            :yaml:`Width of the smearing function in Hartrees.`
            This sets Gaussian width :math:`\sigma` in the Gaussian, Cold
            and M-P schemes, and :math:`2k_BT` in the Fermi-Dirac scheme.
            Overridden if `kT` is specified.
        kT
            :yaml:`Specify temperature instead of sigma for Fermi smearing.`
            This directly sets :math:`k_BT` in Hartrees and corresponds to
            :math:`\sigma/2` for the other Gaussian-based smearing schemes.
            Overrides `sigma` if specified.
        mu
            :yaml:`Electron chemical potential in Hartrees.`
            This serves as an initial guess (rarely needed) if `mu_constrain`
            is False, and otherwise, it is the required value to hold
            :math:`\mu` fixed at.
        mu_constrain
            :yaml:`Whether to hold chemical potential fixed to mu.`
            If True, perform grand-canonical electronic DFT.
            Note that this only takes effect when `smearing` is not None.
        charge_step_max
            :yaml:`Maximum fractional change of electron count per fixed-mu step.`
            Specified as a fraction of ``n_electrons_neutral`` (with an internal
            floor of 1 electron for small systems; set to ``.inf`` to disable).
            Larger swings are clamped relative to the previous step while still
            evaluating the grand potential at fixed `mu`.
        B
            :yaml:`External magnetic field (only for spin-polarized modes).`
            Must be scalar for non-spinorial and 3-vector for spinorial modes.
            If `M_constrain` is True, then this is only an initial guess as the
            magnetic field then becomes a Legendre multiplier to constrain `M`.
        M
            :yaml:`Total magnetization (only for spin-polarized modes).`
            Must be scalar for non-spinorial and 3-vector for spinorial modes.
            This magnetization is assigned to the initial occupations and it
            may change when smearing is present depending on `M_constrain`.
        M_constrain
            :yaml:`Whether to hold magnetization fixed to M.`
            This only matters when `smearing` is not None.
        n_bands : {'atomic', 'x<scale>', int}
            :yaml:`Specify number of bands or scheme to determine it.`

            * atomic: set to the number of atomic orbitals.
            * x<scale>: scale relative to the minimum number of bands
              to accommodate electrons ('x1.5' implies 1.5 x n_bands_min).
            * An integer explicitly sets the number of bands.

        n_bands_extra : {'x<scale>', int}
            :yaml:`Number of extra bands retained by diagonalizers.`
            This is necessary to converge any degenerate subspaces straddling
            n_bands. May be specified as:

            * x<scale>: scale relative to n_bands
            * An integer explicitly sets the number of extra bands
        save
            :yaml:`Variables to save in checkpoints for each stage.`
            Supported variable: ``f`` (in group ``state``).
        """
        super().__init__(save=save)
        self.electrons = electrons

        # Magnetic field and magnetization mode:
        def check_magnetic(x: float | Sequence[float], x_name: str) -> torch.Tensor:
            """Ensure that x = M or B is appropriate for spin mode."""
            x_len = (3 if electrons.spinorial else 1) if electrons.spin_polarized else 0
            x_arr = torch.as_tensor(x, device=rc.device, dtype=torch.double).flatten()
            if bool(x_arr.any()):
                if not electrons.spin_polarized:
                    raise ValueError(
                        f"{x_name} only allowed for" f" spin-polarized calculations"
                    )
                if x_len != len(x_arr):
                    prefix = "" if electrons.spinorial else "non-"
                    raise ValueError(
                        f"{x_name} must have exactly {x_len} "
                        f"components in {prefix}spinorial mode"
                    )
                return x_arr
            else:
                return torch.zeros(x_len, device=rc.device)

        self.B = check_magnetic(B, "B")
        self.M = check_magnetic(M, "M")
        self.M_constrain = bool(M_constrain)

        # Number of electrons and bands:
        self.n_electrons_neutral = ions.Z_tot
        self.n_electrons = self.n_electrons_neutral - charge
        M_mag = (
            abs(self.M.item())
            if (electrons.spin_polarized and not electrons.spinorial)
            else 0.0
        )
        self.n_bands_min = int(
            np.ceil((self.n_electrons + M_mag) * electrons.n_spinor / 2)
        )

        # Smearing:
        self.smearing = smearing.lower() if smearing else None
        self.sigma = None
        if self.smearing:
            self._smearing_func = _smearing_funcs.get(self.smearing, None)
            if self._smearing_func is None:
                raise KeyError(
                    "smearing must be None/False or one of " f"{_smearing_funcs.keys()}"
                )
            self.sigma = float((2 * kT) if (kT is not None) else sigma)
            self.n_bands_min += 1  # need at least one extra empty band
        sigma_str = (
            f"{self.sigma:g} (equivalent kT: {0.5 * self.sigma:g})"
            if self.sigma
            else str(None)
        )
        log.info(
            f"n_electrons: {self.n_electrons:g}" f"  n_bands_min: {self.n_bands_min}"
        )
        log.info(f"smearing: {self.smearing}  sigma: {sigma_str}")
        self.mu = float(mu)
        self.mu_constrain = bool(mu_constrain)
        self.charge_step_max = float(charge_step_max)
        if not (self.charge_step_max > 0.0):
            raise ValueError("charge_step_max must be positive")
        self._n_step_max = (
            math.inf
            if math.isinf(self.charge_step_max)
            else max(1.0, self.charge_step_max * self.n_electrons_neutral)
        )
        if self.mu_constrain and np.isnan(self.mu):
            raise ValueError("mu must be specified for mu_constrain = True")
        limit_str = (
            f"  charge_step_max: {self.charge_step_max:g} ({self._n_step_max:g} e)"
            if self.mu_constrain
            else ""
        )
        log.info(f"mu: initial: {self.mu}  constrained: {self.mu_constrain}{limit_str}")
        if electrons.spin_polarized:
            log.info(
                f"M: initial: {fmt(self.M)}"
                f"  constrained: {self.M_constrain}"
                f"  B: {fmt(self.B)}"
            )

        self._initialize_n_bands(ions, n_bands, n_bands_extra)
        self._initialize_f(checkpoint_in)

    def _initialize_n_bands(
        self,
        ions: Ions,
        n_bands: int | str | Default[str],
        n_bands_extra: int | str | Default[str],
    ) -> None:
        # Determine number of bands:
        if isinstance(n_bands, Integral):
            self.n_bands = int(n_bands)
            assert self.n_bands >= 1
            n_bands_method = "explicit"
        else:
            assert not isinstance(n_bands, int)
            n_bands = cast_default(n_bands)
            assert isinstance(n_bands, str)
            if n_bands == "atomic":
                n_bands_method = "atomic"
                self.n_bands = ions.n_atomic_orbitals(self.electrons.n_spinor)
                if self.n_bands < self.n_bands_min:
                    log.warning(
                        f"Note: {self.n_bands} atomic orbitals"
                        f" < n_bands_min = {self.n_bands_min}"
                    )
                    self.n_bands = self.n_bands_min
                    n_bands_method = "1*n_bands_min"
            else:
                assert n_bands.startswith("x")
                n_bands_scale = float(n_bands[1:])
                if n_bands_scale < 1.0:
                    raise ValueError("<scale> must be >=1 in n_bands")
                self.n_bands = max(1, int(np.ceil(self.n_bands_min * n_bands_scale)))
                n_bands_method = n_bands[1:] + "*n_bands_min"
        # --- similarly for extra bands:
        if isinstance(n_bands_extra, Integral):
            self.n_bands_extra = int(n_bands_extra)
            assert self.n_bands_extra >= 1
            n_bands_extra_method = "explicit"
        else:
            assert not isinstance(n_bands_extra, int)
            n_bands_extra = cast_default(n_bands_extra)
            assert isinstance(n_bands_extra, str) and n_bands_extra.startswith("x")
            n_bands_extra_scale = float(n_bands_extra[1:])
            if n_bands_extra_scale <= 0.0:
                raise ValueError("<scale> must be >0 in n_bands_extra")
            self.n_bands_extra = max(
                1, int(np.ceil(self.n_bands * n_bands_extra_scale))
            )
            n_bands_extra_method = n_bands_extra[1:] + "*n_bands"
        log.info(
            f"n_bands: {self.n_bands} ({n_bands_method})"
            f"  n_bands_extra: {self.n_bands_extra} ({n_bands_extra_method})"
        )

    def _initialize_f(self, checkpoint_in: CheckpointPath) -> None:
        """Create or load initial fillings."""
        el = self.electrons
        k_division = el.kpoints.division
        self.f = torch.zeros(
            (el.n_spins, k_division.n_mine, self.n_bands), device=rc.device
        )

        # Read f from checkpoint, including k-point transfers, if possible:
        k_transfer = getattr(el, "_k_transfer", None)
        k_matched = getattr(el, "_k_matched", True)
        f_loaded = False
        if k_matched and (cp_f := checkpoint_in.member("f")):
            from ._kpoints_change import transfer_band_scalars

            if transfer_band_scalars(cp_f, self.f, k_division, k_transfer) > 0:
                f_loaded = True

        if not f_loaded:
            # Compute fillings
            log.info("Constructing fillings f to occupy lowest bands")
            # --- Fillings sum for each spin channel:
            f_sums = np.ones(el.n_spins) * self.n_electrons / (el.w_spin * el.n_spins)
            if el.spin_polarized and (not el.spinorial):
                half_M = 0.5 * self.M.item()
                f_sums[0] += half_M
                f_sums[1] -= half_M
                if f_sums.min() < 0:
                    raise ValueError(
                        f"M = {(2 * half_M):g} too large for"
                        f" n_electrons = {self.n_electrons:g}"
                    )
                if f_sums.max() > self.n_bands:
                    raise ValueError(
                        f"M = {(2 * half_M):g} too large for"
                        f" n_bands = {self.n_bands:g}"
                    )
            # --- Initialize fillings based on sum in each channel:
            for i_spin, f_sum in enumerate(f_sums):
                n_full = int(np.floor(f_sum))  # number of fully filled bands
                self.f[i_spin, :, :n_full] = 1.0  # full fillings
                if f_sum > n_full:
                    self.f[i_spin, :, n_full] = f_sum - n_full  # left overs
        self.f_eig = torch.zeros_like(self.f)

    @property
    def free_energy_name(self) -> str:
        if self.sigma:
            if self.mu_constrain:
                return "Phi"  # Grand potential
            else:
                return "A"  # Helmholtz energy
        else:
            return "E"  # Energy

    def _get_nm_weights(self, eig: torch.Tensor) -> torch.Tensor:
        """Build occupation weights mapping band occupations to `(N, M)`."""
        el = self.electrons
        if not el.spin_polarized:
            return torch.ones((1, 1, 1, 1), device=rc.device)
        if el.spinorial:
            return torch.cat(
                (
                    torch.ones_like(eig)[None, ...],
                    el.C.band_spin()[..., : self.n_bands],
                ),
                dim=0,
            )
        return torch.tensor([[1, 1], [1, -1]], device=rc.device).view(2, 2, 1, 1)

    def _apply_nm_results(
        self,
        energy: Energy,
        solver: _NMSolver,
        n_unclamped: float,
        charge_clamped: bool,
    ) -> None:
        """Commit solved occupations, update chemical/magnetic state, and log."""
        assert self.sigma is not None
        el = self.electrons
        self.f = solver.f
        self.f_eig = solver.f_eig
        energy["-TS"] = (-0.5 * self.sigma) * globalreduce.sum(
            el.basis.w_sk * solver.S, el.kpoints.group
        ).detach()
        # --- update n_electrons or mu, depending on which is free
        n_electrons_tensor = solver.NM[0]
        n_electrons = n_electrons_tensor.item()
        if self.mu_constrain:
            self.n_electrons = n_electrons
            energy["-muN"] = -self.mu * n_electrons_tensor.detach()
        else:
            self.mu = float(solver.mu_B[0])
        # --- update magnetization or B, depending on which is free
        if el.spin_polarized:
            M = solver.NM[1:]
            if self.M_constrain:
                self.B = rc.from_np(solver.mu_B[1:])
            else:
                self.M = M
            M_str = f'  M: {fmt(M, floatmode="fixed", precision=5)}'
        else:
            M_str = ""
        clamp_str = f" (clamped from {n_unclamped:.6f})" if charge_clamped else ""
        log.info(
            f"  FillingsUpdate:  mu: {self.mu:.9f}"
            f"  n_electrons: {n_electrons:.6f}{clamp_str}{M_str}"
        )

    @stopwatch
    def update(self, energy: Energy) -> None:
        """Update fillings `f` and chemical potential `mu`, if needed.
        Set corresponding energy components in `energy`.
        """
        if (self.sigma is None) or np.isnan(self.electrons.deig_max):
            return

        assert self._smearing_func is not None
        el = self.electrons
        eig = el.eig[..., : self.n_bands]  # don't include extra bands in f

        # Guess chemical potential from eigenvalues if needed:
        if np.isnan(self.mu):
            n_full = int(np.floor(self.n_electrons / (el.w_spin * el.n_spins)))
            self.mu = globalreduce.min(eig[:, :, n_full], el.group).item()

        NM_target = np.concatenate(([self.n_electrons], rc.to_np(self.M)))
        mu_B = np.concatenate(([self.mu], rc.to_np(self.B)))
        i_free = np.where(
            [not self.mu_constrain] + [self.M_constrain] * (len(mu_B) - 1)
        )[0]

        solver = _NMSolver(
            smearing_func=self._smearing_func,
            eig=eig,
            w_sk=el.basis.w_sk,
            w_NM=self._get_nm_weights(eig),
            kpoints_group=el.kpoints.group,
            sigma=self.sigma,
            mu_B=mu_B,
            NM_target=NM_target,
        )
        n_prev = self.n_electrons
        solver.solve(i_free)

        # Transiently clamp |Delta N| between updates in fixed-mu SCF mode:
        n_unclamped = solver.NM[0].item()
        charge_clamped = False
        if (
            self.mu_constrain
            and (not el.fixed_H)
            and isinstance(getattr(el, "optimize", None), dft.electrons.SCF)
            and math.isfinite(self._n_step_max)
            and (abs(n_unclamped - n_prev) > self._n_step_max)
        ):
            charge_clamped = True
            solver.NM_target[0] = n_prev + math.copysign(
                self._n_step_max, n_unclamped - n_prev
            )
            solver.solve(np.concatenate(([0], i_free)))

        self._apply_nm_results(energy, solver, n_unclamped, charge_clamped)

    def aux_gradient(self, dH_sub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute constrained free-energy derivatives `(E_f, E_H_aux)` wrt auxiliary
        Hamiltonian from `dH_sub = H_sub - diag(eig)` (assuming `smearing` is active).
        """
        assert self.sigma is not None
        el = self.electrons
        eig = el.eig[..., : self.n_bands]
        w_sk = el.basis.w_sk

        # Account for N / M constraints via Lagrange-multiplier shifts (dmu, dB):
        w_NM = self._get_nm_weights(eig)
        n_nm = w_NM.shape[0]
        i_free = np.where([not self.mu_constrain] + [self.M_constrain] * (n_nm - 1))[0]
        if len(i_free):
            dH_sub_diag = dH_sub.diagonal(dim1=-2, dim2=-1).real
            wf_eig = w_sk * self.f_eig
            w_free = w_NM[i_free]  # (n_free, s_or_1, k_or_1, b_or_1)
            rhs = (w_free * (wf_eig * dH_sub_diag)[None]).sum(dim=(1, 2, 3))
            jac = ((w_free[:, None] * w_free[None, :]) * wf_eig[None, None]).sum(
                dim=(2, 3, 4)
            )
            if el.kpoints.group.size() > 1:
                dist.all_reduce(rhs, group=el.kpoints.group)
                dist.all_reduce(jac, group=el.kpoints.group)
            # Small negative regularization avoids 0/0 in large-gap insulators:
            jac -= 1e-20 * torch.eye(len(i_free), dtype=jac.dtype, device=jac.device)
            d_lambda = torch.linalg.solve(jac, rhs)
            shift = (d_lambda.view(-1, 1, 1, 1) * w_free).sum(dim=0)
            eye = torch.eye(self.n_bands, dtype=dH_sub.dtype, device=rc.device)[
                None, None
            ]
            E_f = dH_sub - shift.unsqueeze(-1) * eye
        else:
            E_f = dH_sub

        # Propagate through smearing function: (f_i - f_j) / (eig_i - eig_j):
        delta_f = self.f[..., None] - self.f[:, :, None, :]
        delta_eig = eig[..., None] - eig[:, :, None, :]
        f_eig_avg = 0.5 * (self.f_eig[..., None] + self.f_eig[:, :, None, :])
        deg_mask = delta_eig.abs() < 1e-6
        delta_eig_safe = torch.where(deg_mask, 1.0, delta_eig)
        f_eig_mat = torch.where(deg_mask, f_eig_avg, delta_f / delta_eig_safe)
        E_H_aux = w_sk[..., None] * (E_f * f_eig_mat)
        E_H_aux = 0.5 * (E_H_aux + E_H_aux.conj().transpose(-2, -1))
        return E_f, E_H_aux

    def save_variable_groups(self) -> dict[str, str | None]:
        return {"f": "state"}

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["charge"] = self.n_electrons_neutral - self.n_electrons
        if self.smearing is not None:
            attrs["smearing"] = self.smearing
            attrs["sigma"] = self.sigma
        attrs["mu"] = self.mu
        attrs["mu_constrain"] = self.mu_constrain
        attrs["charge_step_max"] = self.charge_step_max
        attrs["M_constrain"] = self.M_constrain
        attrs["M"] = self.M.to(rc.cpu)
        attrs["B"] = self.B.to(rc.cpu)
        attrs["n_bands"] = self.n_bands
        attrs["n_bands_extra"] = self.n_bands_extra
        if "f" in variables:
            self.write_band_scalars(cp_path.relative("f"), self.f)

    def write_band_scalars(self, cp_path: CheckpointPath, v: torch.Tensor) -> None:
        """Write `v` containing one scalar per band to `cp_path`.
        This is useful for writing fillings, eigenvalues etc."""
        el = self.electrons
        k_division = el.kpoints.division
        shape = (el.n_spins, k_division.n_tot, self.n_bands)
        v_out = v if (el.basis.division.i_proc == 0) else v[:, :, :0]
        cp_path.write("", v_out, division=k_division, dim=1, shape=shape)

    def read_band_scalars(self, cp_path: CheckpointPath, v: torch.Tensor) -> int:
        """Read one scalar per band from `cp_path` into `v`.
        Returns number of bands read, which may be <= `self.n_bands`.
        This is useful for reading fillings, eigenvalues etc."""
        el = self.electrons
        k_division = el.kpoints.division
        shape = (el.n_spins, k_division.n_tot, self.n_bands)
        v_in = cp_path.read("", division=k_division, dim=1, shape=shape)
        n_bands_in = v_in.shape[-1]
        v[..., :n_bands_in] = v_in
        return n_bands_in


def _smearing_fermi(
    eig: torch.Tensor, mu: float | torch.Tensor, sigma: float
) -> SmearingResults:
    """Compute Fermi-Dirac occupations, its energy derivative and entropy.
    Note that sigma is taken as 2 kT to keep width consistent."""
    f = torch.special.expit((mu - eig) / (0.5 * sigma))
    f_eig = f * (1 - f) / (-0.5 * sigma)
    S = -f.xlogy(f) - (1 - f).xlogy(1 - f)
    return SmearingResults(f, f_eig, S)


def _smearing_gauss(
    eig: torch.Tensor, mu: float | torch.Tensor, sigma: float
) -> SmearingResults:
    """Compute Gaussian (erfc) occupations, energy derivative and entropy."""
    x = (eig - mu) / sigma
    f = 0.5 * torch.erfc(x)
    S = torch.exp(-x * x) / np.sqrt(np.pi)
    f_eig = (-1.0 / sigma) * S
    return SmearingResults(f, f_eig, S)


def _smearing_mp1(
    eig: torch.Tensor, mu: float | torch.Tensor, sigma: float
) -> SmearingResults:
    """Compute first-order Methfessel-Paxton occupations, energy derivative
    and entropy."""
    x = (eig - mu) / sigma
    gaussian = torch.exp(-x * x) / np.sqrt(np.pi)
    f = 0.5 * (torch.erfc(x) - x * gaussian)
    f_eig = (x * x - 1.5) * gaussian / sigma
    S = (0.5 - x * x) * gaussian
    return SmearingResults(f, f_eig, S)


def _smearing_cold(
    eig: torch.Tensor, mu: float | torch.Tensor, sigma: float
) -> SmearingResults:
    """Compute Cold smearing occupations, energy derivative and entropy."""
    x = (eig - mu) / sigma + np.sqrt(0.5)  # note: not centered at mu
    sqrt2 = np.sqrt(2.0)
    gaussian = torch.exp(-x * x) / np.sqrt(np.pi)
    f = 0.5 * (torch.erfc(x) + sqrt2 * gaussian)
    f_eig = -gaussian * (1 + x * sqrt2) / sigma
    S = gaussian * x * sqrt2
    return SmearingResults(f, f_eig, S)


_smearing_funcs: dict[str, SmearingFunc] = {
    "fermi": _smearing_fermi,
    "gauss": _smearing_gauss,
    "mp1": _smearing_mp1,
    "cold": _smearing_cold,
}


@dataclass
class _NMSolver:
    """Solve smearing occupations for constrained `(N, M)` and/or `(mu, B)`."""

    smearing_func: SmearingFunc
    eig: torch.Tensor
    w_sk: torch.Tensor
    w_NM: torch.Tensor
    kpoints_group: dist.ProcessGroup
    sigma: float
    mu_B: np.ndarray
    NM_target: np.ndarray
    f: torch.Tensor = field(init=False)
    f_eig: torch.Tensor = field(init=False)
    NM: torch.Tensor = field(init=False)
    S: torch.Tensor = field(init=False)

    def evaluate(
        self,
        params: np.ndarray,
        free_idx: np.ndarray,
        sigma: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate `(NM_err, dNM_err/dparams)` for active `free_idx` parameters."""
        self.mu_B[free_idx] = params
        mu_B_t = torch.tensor(self.mu_B).to(rc.device)
        mu_eff = (mu_B_t.view(-1, 1, 1, 1) * self.w_NM).sum(dim=0)
        f, f_eig, S = self.smearing_func(
            self.eig, mu_eff, self.sigma if (sigma is None) else sigma
        )
        NM = (self.w_NM * (self.w_sk * f)).sum(dim=(1, 2, 3))
        NM_mu_B = -(
            (self.w_NM[None, ...] * self.w_NM[:, None, ...]) * (self.w_sk * f_eig)
        ).sum(dim=(2, 3, 4))
        # Collect across MPI and make consistent to machine precision:
        for tensor in (NM, NM_mu_B):
            dist.reduce(tensor, group=self.kpoints_group, group_dst=0)
            dist.broadcast(tensor, group=self.kpoints_group, group_src=0)
        self.f, self.f_eig, self.NM, self.S = f, f_eig, NM, S
        NM_err = rc.to_np(NM) - self.NM_target
        NM_err_mu_B = rc.to_np(NM_mu_B)
        return NM_err[free_idx], NM_err_mu_B[free_idx][:, free_idx]

    def _eval_mu(self, mu: float) -> float:
        """Evaluate scalar `N(mu) - N_target` residual for bracketing and `brentq`."""
        return self.evaluate(np.full(1, mu), np.array([0]))[0][0]

    def _expand_bracket(self, step: float) -> float:
        """Expand chemical-potential bracket from `mu_B[0]` until sign flip."""
        mu_limit = float(self.mu_B[0])
        sign = math.copysign(1.0, step)
        while sign * self._eval_mu(mu_limit) <= 0.0:
            mu_limit += step
            step *= 2.0
        return mu_limit

    def _solve_1d(self) -> None:
        from scipy import optimize

        mu_min = self._expand_bracket(-self.sigma)
        mu_max = self._expand_bracket(+self.sigma)
        self._eval_mu(float(optimize.brentq(self._eval_mu, mu_min, mu_max)))

    def _solve_multi(self, free_idx: np.ndarray) -> None:
        from scipy import optimize

        # Start with a larger sigma and reduce down for stability:
        eig_diff_max = globalreduce.max(
            self.eig.diff(dim=-1), self.kpoints_group
        ).item()
        sigma_cur = max(self.sigma, min(0.1, eig_diff_max))
        final_step = False
        while not final_step:
            final_step = sigma_cur == self.sigma
            xtol = 1e-12 if final_step else (0.1 * sigma_cur)
            res = optimize.root(
                self.evaluate,
                self.mu_B[free_idx],
                args=(free_idx, sigma_cur),
                jac=True,
                method="lm",
                options={"xtol": xtol, "ftol": 1e-12},
            )
            sigma_cur = max(self.sigma, 0.5 * sigma_cur)
        if np.max(np.abs(res.fun)) > 1e-10 * max(abs(self.NM_target[0]), 1.0):
            raise ValueError(
                "Density/magnetization constraint failed:"
                " check if n_bands is sufficient or if"
                " mu/B guesses are reasonable."
            )

    def solve(self, free_idx: np.ndarray) -> None:
        """Solve for free chemical potential and/or magnetic field components."""
        if len(free_idx) == 0:
            self.evaluate(np.array([]), free_idx)
        elif (len(free_idx) == 1) and (free_idx[0] == 0):
            self._solve_1d()
        else:
            self._solve_multi(free_idx)
