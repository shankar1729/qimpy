from __future__ import annotations
from functools import cache, cached_property
import pathlib
import os
import re

import numpy as np
import torch
import torch.distributed as dist

from qimpy import log, rc
from qimpy.math import RadialFunction, spherical_harmonics as sh
from qimpy.dft.ions import PseudoQuantumNumbers
from qimpy.dft.ions._read_upf import read_upf
from qimpy.dft.ions._read_uspp import read_uspp


class Pseudopotential:
    """Specification of electron-ion interactions. Contains
    for local potential, nonlocal projectors and atomic orbitals.
    Supports norm-conserving and ultrasoft pseudopotentials."""

    element: str  #: Chemical symbol of element
    atomic_number: int  #: Atomic number of element
    is_paw: bool  #: Whether this is a PAW pseudopotential
    is_ultrasoft: bool  #: Whether this is an ultrasoft pseudopotential
    Z: float  #: Pseudo-atomic number i.e. number of valence electrons / atom
    l_max: int  #: Maximum angular momentum quantum number
    r: torch.Tensor  #: Radial grid
    dr: torch.Tensor  #: Radial grid spacings / integration weights
    rho_atom: RadialFunction  #: Atomic reference electron density
    n_core: RadialFunction  #: Partial core density
    Vloc: RadialFunction  #: Local potential (short-ranged part)
    ion_width: float  #: Gaussian width to extract long-ranged part of Vloc
    beta: RadialFunction  #: Nonlocal projectors
    psi: RadialFunction  #: Atomic orbitals
    Opsi: RadialFunction  #: Atomic orbitals with overlap operator applied
    is_relativistic: bool  #: Whether this is a relativistic pseudopotential
    j_beta: torch.Tensor | None  #: l+s of projectors (if relativistic)
    j_psi: torch.Tensor | None  #: l+s of atomic orbitals (if relativistic)
    eig_psi: np.ndarray  #: Energy eigenvalue of each atomic orbital
    D: torch.Tensor  #: Descreened nonlocal pseudopotential matrix
    q: torch.Tensor | None  #: Ultrasoft overlap coefficients (like `D`; None if NC)
    Q: RadialFunction | None  #: Ultrasoft augmentation functions, with Q.l = L
    Q_pair: torch.Tensor | None  #: Radial projectors (i <= j) of each `Q` (n_Q x 2)

    Gmax: float  #: Current reciprocal space extent of radial functions
    pqn_beta: PseudoQuantumNumbers  #: quantum numbers for projectors
    pqn_psi: PseudoQuantumNumbers  #: quantum numbers for orbitals
    pulay_data: np.ndarray | None  #: Pulay correction data for finite ke cutoff

    def __init__(self, filename: str) -> None:
        """Read pseudopotential from file.

        Parameters
        ----------
        filename : str
            File to read pseudopotential from: UPF (v2.0+ XML format, supports
            norm-conserving and ultrasoft) or USPP (binary format, ultrasoft).
        """
        self.q = self.Q = self.Q_pair = None  # set by readers for ultrasoft cases
        suffix = pathlib.Path(filename).suffix.lower()
        if suffix == ".upf":
            read_upf(self, filename)
        elif suffix == ".uspp":
            read_uspp(self, filename)
        else:
            raise ValueError(f"Unknown pseudopotential format '{suffix}' in {filename}")
        self._setup_orbitals()
        self.Gmax = 0.0  # reciprocal space versions not yet initialized
        self.pqn_beta = PseudoQuantumNumbers(self.beta.l, self.j_beta)
        self.pqn_psi = PseudoQuantumNumbers(self.psi.l, self.j_psi)
        self._read_pulay(filename)

    def update(self, Gmax: float, ion_width: float, group: dist.ProcessGroup) -> None:
        """Update to support calculation of G upto `Gmax`.
        Along with radial function transformations, also update the range
        separation of Vloc to be consistent with specified `ion_width`.
        Parallelize transformations of radial functions over `group`.
        """
        # Update ion width if necessary:
        if ion_width != self.ion_width:
            eta_self = np.sqrt(0.5) / self.ion_width  # current erf parameter
            eta = np.sqrt(0.5) / ion_width  # target erf parameter
            self.Vloc.f[0] -= (
                self.Z
                * (torch.erf(eta_self * self.r) - torch.erf(eta * self.r))
                / self.r
            )
            if Gmax <= self.Gmax:
                # Not a global Gmax update, transform Vloc separately:
                RadialFunction.transform([self.Vloc], Gmax, group, self.element)
            self.ion_width = ion_width

        # Update radial transforms if necessary:
        if Gmax > self.Gmax:
            transform_list = [self.rho_atom, self.Vloc, self.beta, self.psi]
            if self.Opsi is not self.psi:
                transform_list.append(self.Opsi)
            if hasattr(self, "n_core"):
                transform_list.append(self.n_core)
            if self.Q is not None:
                transform_list.append(self.Q)
            RadialFunction.transform(transform_list, Gmax, group, self.element)
            self.Gmax = Gmax

    def set_augmentation(
        self,
        r_sq_Q: np.ndarray,
        q_file: np.ndarray,
        r_inner: np.ndarray | None = None,
        Q_taylor: np.ndarray | None = None,
    ) -> None:
        """Set ultrasoft augmentation from data parsed in any file format.
        Handles inner pseudization, computes overlap integrals and drops zero functions.

        Parameters
        ----------
        r_sq_Q
            :math:`r^2 Q_{ij}(r)` on the radial grid for each pair of radial
            projectors (symmetric in i, j): shape (n_beta, n_beta, n_r) if one
            function serves all L ('.uspp', and UPF with q_with_l false), or
            (n_beta, n_beta, n_L, n_r) with one function per L (UPF q_with_l true).
        q_file
            Overlap coefficients :math:`q_{ij}` stored in the file (n_beta^2).
            Only used for reporting comparison with `q` computed from :math:`Q^0_{ij}`,
            which guarantees exact agreement between density and overlap augmentation.
        r_inner, Q_taylor
            Optional inner pseudization radii and Taylor coefficients (USPP scheme).
        """
        r = rc.to_np(self.r)
        r_sq = r**2
        l_beta = self.beta.l.tolist()
        n_beta = len(l_beta)
        w = rc.to_np(self.beta.wr) / (4 * np.pi)

        # Collect nonzero Q^L_ij(r) for i <= j:
        Q_f: list[np.ndarray] = []  # Q^L_ij(r) / r^L
        Q_l: list[int] = []  # L of each function
        Q_pair: list[tuple[int, int]] = []  # (i, j) of each function
        q = np.zeros((n_beta, n_beta))
        for i in range(n_beta):
            for j in range(i, n_beta):
                l_i, l_j = l_beta[i], l_beta[j]
                for L in range(abs(l_i - l_j), l_i + l_j + 1, 2):  # Gaunt selection
                    Q = (r_sq_Q[i, j] if (r_sq_Q.ndim == 3) else r_sq_Q[i, j, L]) / r_sq
                    if Q_taylor is not None:
                        assert r_inner is not None
                        inner = r < r_inner[L]
                        powers = L + 2 * np.arange(Q_taylor.shape[-1])
                        Q[inner] = (r[inner, None] ** powers) @ Q_taylor[i, j, L]
                    if not np.any(Q):
                        continue  # nothing to augment (e.g. NC in ultrasoft format)
                    Q_f.append(Q / r**L)
                    Q_l.append(L)
                    Q_pair.append((i, j))
                    if L == 0:
                        q[i, j] = q[j, i] = Q @ w

        if not Q_f:
            log.info("  No augmentation functions: treated as norm-conserving.")
            self.is_ultrasoft = False
            self.q = self.Q = self.Q_pair = None
            return
        self.is_ultrasoft = True
        self.q = torch.tensor(q, device=rc.device)
        self.Q = RadialFunction(self.r, self.dr, np.array(Q_f), np.array(Q_l))
        self.Q_pair = torch.tensor(Q_pair, device=rc.device)
        log.info(
            f"  {len(Q_f)} augmentation functions, with L_max = {max(Q_l)},"
            f" overlap integrals within {np.abs(q - q_file).max():.1e} of file."
        )

    def _setup_orbitals(self) -> None:
        """Apply overlap operator (for ultrasoft) and normalize atomic orbitals."""
        if not len(self.psi.l):
            self.Opsi = self.psi
            return
        w = self.psi.wr / (4 * np.pi)
        psi_f = self.psi.f.clone()
        Opsi_f = psi_f if (self.q is None) else psi_f.clone()
        for i_psi, l in enumerate(self.psi.l.tolist()):
            r_to_l = self.r**l
            psi_l = psi_f[i_psi] * r_to_l
            if self.q is not None:
                match = self.beta.l == l
                if (self.j_beta is not None) and (self.j_psi is not None):
                    match &= (self.j_beta - self.j_psi[i_psi]).abs() < 0.1
                idx_b = torch.where(match)[0]
                if len(idx_b):
                    beta_psi = (self.beta.f[idx_b] * (r_to_l * psi_l * w)).sum(dim=-1)
                    Opsi_f[i_psi] += (self.q[idx_b][:, idx_b] @ beta_psi) @ self.beta.f[
                        idx_b
                    ]
            norm = (psi_l * (Opsi_f[i_psi] * r_to_l) * w).sum().sqrt()
            if norm > 0.0:
                psi_f[i_psi] /= norm
                if Opsi_f is not psi_f:
                    Opsi_f[i_psi] /= norm
        self.psi = RadialFunction(self.r, self.dr, psi_f, self.psi.l)
        self.Opsi = (
            self.psi
            if (Opsi_f is psi_f)
            else RadialFunction(self.r, self.dr, Opsi_f, self.psi.l)
        )

    @cached_property
    def gaunt(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get Gaunt coefficients (n_Q x n_LM x n_proj x n_proj).
        The result is split by even and odd L outputs, as used for augmentation."""
        assert (self.Q is not None) and (self.Q_pair is not None)
        pqn = self.pqn_beta
        # Match projector pairs to radial functions:
        i_rf, (i, j) = pqn.i_rf, self.Q_pair.T[..., None, None]
        match = (i == i_rf.view(1, -1, 1)) & (j == i_rf.view(1, 1, -1))  # Q, proj, proj
        match = match | match.transpose(1, 2)  # include i <-> j match
        # Match angular momentum of radial functions:
        L = torch.arange(self.Q.l.max().item() + 1, device=rc.device)
        L = L.repeat_interleave(2 * L + 1)  # including repetitions for M
        matchL = self.Q.l[:, None] == L[None, :]
        match = match[:, None] & matchL[..., None, None]  # Q, LM, proj, proj
        # Map product coefficients by projectors:
        coeff = sh.get_product_coefficients(pqn.l_max)  # lm1, lm2, LM
        coeff = coeff[pqn.i_lm][:, pqn.i_lm].permute(2, 0, 1)  # LM, proj, proj
        # Expand to include radial functions:
        result = coeff[None] * match
        is_even = L % 2 == 0
        return result[:, is_even], result[:, ~is_even]

    @property
    def n_projectors(self) -> int:
        """Number of projectors per atom (including m quantum numbers)."""
        return self.pqn_beta.n_tot

    @property
    def n_orbital_projectors(self) -> int:
        """Number of projectors used to generate atomic orbitals.
        This is same as the number of atomic orbitals in non-spinorial mode,
        exactly half that for non-relativistic pseudopotentials in spinorial
        mode and smaller than the number of atomic orbitals by the number
        of l = 0 orbitals for relativistic pseudopotentials."""
        return self.pqn_psi.n_tot

    def n_atomic_orbitals(self, n_spinor: int) -> int:
        """Number of orbitals per atom."""
        if self.is_relativistic:
            if n_spinor != 2:
                raise ValueError(
                    "Relativistic pseudopotentials require spinorial calculation"
                )
            return self.pqn_psi.n_tot_s
        else:
            return self.pqn_psi.n_tot * n_spinor

    def _read_pulay(self, filename: str) -> None:
        """Initialize Pulay correction data, if available"""
        filename_parts = filename.split(".")
        filename_parts[-1] = "pulay"  # replace psp extension
        pulay_filename = ".".join(filename_parts)
        if pathlib.Path(pulay_filename).exists():
            for line in open(pulay_filename):
                if not line.startswith("#"):  # ignore comments
                    tokens = line.split()
                    if len(tokens) == 1:
                        n_cutoffs = int(tokens[0])
                        i_cutoff = 0
                        data = np.zeros((n_cutoffs, 2))
                    elif len(tokens) == 2:
                        data[i_cutoff] = [float(token) for token in tokens]
                        i_cutoff += 1
                    else:
                        raise IOError("Incorrect pulay correction file format.")
            assert n_cutoffs == i_cutoff
            self.pulay_data = data[data[:, 0].argsort()]  # sort by cutoffs
            log.info(f"  Loaded Pulay corrections from {pulay_filename}")
        else:
            self.pulay_data = None

    def dE_drho_basis(self, ke_cutoff: float) -> float:
        """Get Pulay correction dE/drho_basis, if available. Here, rho_basis is
        defined as the number of plane-wave basis functions per unit cell volume.
        """
        if self.pulay_data is None:
            return 0.0
        else:
            # Check ranges:
            ke_cutoffs = self.pulay_data[:, 0]
            corrections = self.pulay_data[:, 1]
            ke_cutoff_min = ke_cutoffs[0]
            if ke_cutoff < ke_cutoff_min:
                raise ValueError(
                    f"ke_cutoff lower than {ke_cutoff_min=} Eh for {self.element}"
                    " Pulay correction"
                )
            ke_cutoff_max = ke_cutoffs[-1]
            if ke_cutoff > ke_cutoff_max:
                log.warning(
                    f"ke_cutoff higher than {ke_cutoff_max=} Eh in {self.element}"
                    " Pulay correction."
                )
                return 0.0
            result = float(np.interp(ke_cutoff, ke_cutoffs, corrections))
            log.info(f"Pulay dE/drho_basis = {result:.6f} Eh a0^3 for {self.element}")
            return result

    @staticmethod
    def get_filename(symbol: str, templates: list[str]) -> str:
        """Find exact pseudopotential filename for symbol from filename templates.
        Search relative to current directory, and any path in `QIMPY_PSEUDO_DIR`"""
        prefixes = Pseudopotential.get_prefixes()
        symbol_variants = [symbol.lower(), symbol.upper(), symbol.capitalize()]
        for ps_name in templates:
            if ps_name.count("$ID"):
                # wildcard syntax
                for prefix in prefixes:
                    template = os.path.join(prefix, ps_name) if prefix else ps_name
                    for symbol_variant in symbol_variants:
                        filename_test = template.replace("$ID", symbol_variant)
                        if pathlib.Path(filename_test).exists():
                            return filename_test  # found
            else:
                # specific filename
                basename = pathlib.PurePath(ps_name).stem
                ps_symbol = re.split(r"[_\-\.]+", basename)[0]
                if ps_symbol in symbol_variants:
                    for prefix in prefixes:
                        filename = os.path.join(prefix, ps_name) if prefix else ps_name
                        if pathlib.Path(filename).exists():
                            return filename
                    raise FileNotFoundError(ps_name)
        raise ValueError(f"no pseudopotential found for {symbol}")

    @cache
    @staticmethod
    def get_prefixes() -> list[str]:
        """Prefix directories within which to find pseudopotentials."""
        prefixes = [""]
        if "QIMPY_PSEUDO_DIR" in os.environ:
            prefixes.extend(os.environ["QIMPY_PSEUDO_DIR"].split(":"))
        return prefixes
