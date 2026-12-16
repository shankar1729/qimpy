from __future__ import annotations
from functools import cache

import torch
import torch.distributed as dist

from qimpy import TreeNode, log, rc
from qimpy.io import CheckpointPath, CheckpointContext
from qimpy.lattice import Kmesh
from qimpy.math import spherical_harmonics as sh
from qimpy.symmetries import Symmetries
from qimpy.dft.ions import Ions
from .. import Basis, Wavefunction, Fillings


class PlusU(TreeNode):
    """DFT+U term (rotationally-invariant version)."""

    terms: list[UTerm]  #: Active DFT+U orbital terms
    symmetries: Symmetries | None
    _orb_sel: torch.Tensor
    _basis: Basis | None
    _beta_version: int
    _psi_U: dict[bool, Wavefunction]
    _U_rho: torch.Tensor | None

    def __init__(
        self,
        *,
        ions: Ions | None = None,
        symmetries: Symmetries | None = None,
        n_spinor: int = 1,
        checkpoint_in: CheckpointPath = CheckpointPath(),
        **U_values: float,
    ) -> None:
        """Initialize DFT+U parameters.

        Parameters
        ----------
        U_values
            :yaml:`Dictionary of U - J values by species and orbital names.`
            Orbital names may optionally be prefixed by a 1-based shell index
            (e.g., ``1p`` or ``2p``); by default the first shell of that angular
            momentum is selected. For example:

            .. code-block:: yaml

                plus_U:
                  Cu d: 2.4 eV
                  O s: 0.1 eV
                  O p: 0.7 eV
        """
        super().__init__()
        self.symmetries = symmetries
        self.terms = []
        if U_values:
            assert ions is not None
            orb_index = ions.get_atomic_orbital_index(n_spinor)
            i_orb_start = 0
            for key, U in U_values.items():
                term = UTerm(
                    key,
                    U,
                    ions=ions,
                    orb_index=orb_index,
                    i_orb_start=i_orb_start,
                    n_spinor=n_spinor,
                    symmetries=symmetries,
                )
                self.terms.append(term)
                i_orb_start = term.orb_slice.stop
        self._orb_sel = (
            torch.cat([term.orb_sel for term in self.terms])
            if self.terms
            else torch.empty(0, dtype=torch.long, device=rc.device)
        )
        self._basis = None
        self._beta_version = -1
        self._psi_U = {}
        self._U_rho = None

    def _get_psi_U(self, basis: Basis, full_basis: bool = False) -> Wavefunction:
        """Return cached DFT+U atomic orbitals collected across all active terms."""
        ions = basis.ions
        if (basis is not self._basis) or (ions.beta_version != self._beta_version):
            self._basis = basis
            self._beta_version = ions.beta_version
            self._psi_U.clear()

        if full_basis not in self._psi_U:
            orbitals = ions.get_atomic_orbitals(basis, full_basis=full_basis)
            self._psi_U[full_basis] = orbitals[:, :, self._orb_sel]

        return self._psi_U[full_basis]

    def rhoAtom_computeU(self, C: Wavefunction, fillings: Fillings) -> torch.Tensor:
        """Compute symmetrized atomic density matrices, DFT+U energy, and potential."""
        basis = C.basis
        psi_U = self._get_psi_U(basis, full_basis=bool(C.band_division))
        n_orb_tot = psi_U.coeff.shape[2]
        n_spins = basis.n_spins
        w_spin = 2 // (n_spins * basis.n_spinor)

        if not n_orb_tot:
            self._U_rho = torch.zeros(
                (n_spins, 1, 0, 0), dtype=torch.cdouble, device=rc.device
            )
            return torch.tensor(0.0, device=rc.device)

        C_occ = C[:, :, : fillings.n_bands]
        P_all = C_occ.dot_O(psi_U).wait()  # (n_spins, nk_mine, n_bands, n_orb_tot)
        use_t_inv = (
            isinstance(basis.kpoints, Kmesh)
            and basis.kpoints.use_inversion
            and ((self.symmetries is None) or (not self.symmetries.i_inv))
        )

        Utot = torch.tensor(0.0, device=rc.device)
        U_rho = torch.zeros(
            (n_spins, n_orb_tot, n_orb_tot), dtype=torch.cdouble, device=rc.device
        )
        for term in self.terms:
            if not term.n_atoms:
                continue
            E_term, U_rho_term = term.compute_U(
                P_all, basis.wk, fillings, basis.kpoints.group, use_t_inv
            )
            Utot = Utot + w_spin * E_term
            (
                U_rho[:, term.orb_slice, term.orb_slice]
                .unflatten(1, (term.n_atoms, term.dim))
                .unflatten(3, (term.n_atoms, term.dim))
                .diagonal(dim1=1, dim2=3)
                .copy_(U_rho_term.movedim(1, -1))
            )

        self._U_rho = U_rho.unsqueeze(1)  # broadcast along k-points in rhoAtom_grad
        return Utot

    def rhoAtom_grad(self, C: Wavefunction) -> Wavefunction:
        """Apply DFT+U Hamiltonian contribution to wavefunction `C`."""
        assert self._U_rho is not None
        if not self._U_rho.shape[-1]:
            return C.zeros_like()
        psi_U = self._get_psi_U(C.basis, full_basis=bool(C.band_division))
        psi_C = psi_U.dot_O(C).wait()
        result = psi_U @ (self._U_rho @ psi_C)
        result.band_division = C.band_division
        return result

    def _save_checkpoint(
        self, cp_path: CheckpointPath, context: CheckpointContext
    ) -> list[str]:
        attrs = cp_path.attrs
        for term in self.terms:
            attrs[f"{term.specie} {term.orb_desc}"] = term.UminusJ
        return list(attrs.keys())

    def __bool__(self) -> bool:
        return bool(self.terms)


class UTerm:
    """Per-term DFT+U parameters, atomic metadata, and density matrix."""

    specie: str
    orb_desc: str
    n: int  # 1-based principal shell index for this l
    l: int
    UminusJ: float
    atom_slice: slice
    n_atoms: int
    is_relativistic: bool
    spinor: bool
    dim: int
    symmetries: Symmetries | None
    orb_sel: torch.Tensor
    orb_slice: slice
    rho_atom: torch.Tensor | None

    def __init__(
        self,
        key: str,
        U: float,
        *,
        ions: Ions,
        orb_index: torch.Tensor,
        i_orb_start: int,
        n_spinor: int,
        symmetries: Symmetries | None,
    ) -> None:
        tokens = key.split()
        if len(tokens) != 2:
            raise ValueError(
                f"Invalid plus_U key '{key}': expected '<species> <orbital>'"
            )
        self.specie, self.orb_desc = tokens
        l_char = self.orb_desc[-1].lower()
        if l_char not in _ORBITAL_L:
            raise ValueError(f"Invalid orbital descriptor '{self.orb_desc}' in '{key}'")
        self.l = _ORBITAL_L[l_char]
        if len(self.orb_desc) > 1:
            self.n = int(self.orb_desc[:-1])
            if self.n < 1:
                raise ValueError(
                    f"Principal shell index must be >= 1 in '{self.orb_desc}'"
                )
        else:
            self.n = 1
        self.UminusJ = float(U)
        log.info(f"  +U on {self.specie} {self.orb_desc}: {self.UminusJ:g}")

        if self.specie not in ions.symbols:
            raise ValueError(
                f"plus_U species '{self.specie}' not found in ions {ions.symbols}"
            )
        i_sp = ions.symbols.index(self.specie)
        self.atom_slice = ions.slices[i_sp]
        self.n_atoms = ions.n_ions_type[i_sp]
        ps = ions.pseudopotentials[i_sp]
        self.is_relativistic = ps.is_relativistic
        self.spinor = n_spinor == 2
        self.dim = n_spinor * (2 * self.l + 1)
        self.symmetries = symmetries
        self.rho_atom = None

        in_species = (orb_index[:, 0] >= self.atom_slice.start) & (
            orb_index[:, 0] < self.atom_slice.stop
        )
        in_shell = (orb_index[:, 1] == self.n) & (orb_index[:, 2] == self.l)
        sel = torch.where(in_species & in_shell)[0]
        if len(sel) != self.n_atoms * self.dim:
            orb_str = f"{self.n}{'spdf'[self.l]}"
            raise ValueError(
                f"Expected {self.n_atoms * self.dim} atomic orbitals for "
                f"{self.specie} {orb_str}, found {len(sel)}"
            )

        # Sort deterministically by (atom, 2j, 2mj) so relativistic spin-angle
        # blocks are in canonical (j = l - 1/2, j = l + 1/2) order:
        if self.spinor and self.is_relativistic:
            sel = sel[orb_index[sel, 4].argsort(stable=True)]
            sel = sel[orb_index[sel, 3].argsort(stable=True)]
        self.orb_sel = sel[orb_index[sel, 0].argsort(stable=True)]
        self.orb_slice = slice(i_orb_start, i_orb_start + len(self.orb_sel))

    def compute_U(
        self,
        P_all: torch.Tensor,
        wk: torch.Tensor,
        fillings: Fillings,
        k_group: dist.ProcessGroup,
        use_t_inv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update `rho_atom` and return `(E_term_unweighted, U_rho_term)`."""
        # P has <C | O | phi>: rho_{m, M} = sum_kb w_k f_{skb} <phi_m | O | C><C | O | phi_M>
        P = P_all[..., self.orb_slice].unflatten(-1, (self.n_atoms, self.dim))
        rho = torch.einsum(
            "k, skb, skbam, skbaM -> samM", wk, fillings.f, P.conj(), P
        ).contiguous()
        dist.all_reduce(rho, group=k_group)

        if use_t_inv:
            if self.spinor:
                U_T = _time_reversal_spinor(self.l, self.is_relativistic)
                rho = 0.5 * (rho + U_T.adjoint() @ rho.conj() @ U_T)
            else:
                rho = 0.5 * (rho + rho.conj())

        if self.symmetries is not None:
            rho = self.symmetries.symmetrize_spherical(
                rho,
                self.atom_slice,
                self.l,
                spinor=self.spinor,
                relativistic=self.is_relativistic,
            )
        self.rho_atom = rho

        Uprefac = 0.5 * self.UminusJ
        E_term = Uprefac * torch.einsum("samm->", rho - rho @ rho).real
        eye_dim = torch.eye(self.dim, dtype=torch.cdouble, device=rc.device)
        U_rho_term = Uprefac * (eye_dim - 2.0 * rho)
        return E_term, U_rho_term


_ORBITAL_L = {"s": 0, "p": 1, "d": 2, "f": 3}


@cache
def _time_reversal_spinor(l: int, relativistic: bool) -> torch.Tensor:
    """Spinorial time-reversal unitary matrix U_T for T(|psi>) = U_T |psi>*."""
    i_sigma_y = torch.tensor(
        [[0.0, 1.0], [-1.0, 0.0]], dtype=torch.cdouble, device=rc.device
    )
    U_T = torch.kron(
        torch.eye(2 * l + 1, dtype=torch.cdouble, device=rc.device), i_sigma_y
    )
    if relativistic:
        C = rc.from_np(sh.get_Ylm_to_spin_angle(l))
        U_T = C.adjoint() @ U_T @ C.conj()
    return U_T
