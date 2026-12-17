from __future__ import annotations

import torch
import torch.distributed as dist

from qimpy import TreeNode, log, rc
from qimpy.io import CheckpointPath, CheckpointContext
from qimpy.lattice import Kmesh
from qimpy.symmetries import Symmetries
from qimpy.dft.ions import Ions
from .. import Basis, Wavefunction, Fillings


class PlusU(TreeNode):
    """DFT+U term (rotationally-invariant version)."""

    terms: list[UTerm]  #: Active DFT+U orbital terms
    symmetries: Symmetries | None
    _n_spins: int
    _w_spin: int
    _orb_sel: torch.Tensor
    _basis: Basis | None
    _beta_version: int
    _O_psi_U: dict[bool, Wavefunction]
    _U_rho: torch.Tensor | None

    def __init__(
        self,
        *,
        ions: Ions | None = None,
        symmetries: Symmetries | None = None,
        n_spins: int = 1,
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
        self._n_spins = n_spins
        self._w_spin = 2 // (n_spins * n_spinor)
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
        self._O_psi_U = {}
        self._U_rho = None

    def _get_O_psi_U(self, basis: Basis, full_basis: bool = False) -> Wavefunction:
        """Return cached O|psi_U> atomic orbitals collected across all active terms."""
        ions = basis.ions
        if (basis is not self._basis) or (ions.beta_version != self._beta_version):
            self._basis = basis
            self._beta_version = ions.beta_version
            self._O_psi_U.clear()

        if full_basis not in self._O_psi_U:
            orbitals = ions.get_atomic_orbitals(
                basis, full_basis=full_basis, with_overlap=True
            )
            self._O_psi_U[full_basis] = orbitals[:, :, self._orb_sel]

        return self._O_psi_U[full_basis]

    @staticmethod
    def _U_rho_view(U_rho: torch.Tensor, term: UTerm) -> torch.Tensor:
        """View into `U_rho` (n_spins x n_orb_tot x n_orb_tot) for `term`."""
        return (
            U_rho[:, term.orb_slice, term.orb_slice]
            .unflatten(1, (term.n_atoms, term.dim))
            .unflatten(3, (term.n_atoms, term.dim))
            .diagonal(dim1=1, dim2=3)
        )

    @property
    def rho_atom(self) -> list[torch.Tensor]:
        """Current atomic density matrices for each active term."""
        result: list[torch.Tensor] = []
        for term in self.terms:
            assert term.rho_atom is not None
            result.append(term.rho_atom.clone())
        return result

    @rho_atom.setter
    def rho_atom(self, values: list[torch.Tensor]) -> None:
        assert len(values) == len(self.terms)
        for term, rho in zip(self.terms, values):
            term.rho_atom = rho.clone()

    @property
    def U_rho(self) -> list[torch.Tensor]:
        """Current +U potential matrices for each active term."""
        assert self._U_rho is not None
        return [
            self._U_rho_view(self._U_rho[:, 0], term).movedim(-1, 1).clone()
            for term in self.terms
        ]

    @U_rho.setter
    def U_rho(self, values: list[torch.Tensor]) -> None:
        assert (self._U_rho is not None) and (len(values) == len(self.terms))
        for term, U_rho_term in zip(self.terms, values):
            self._U_rho_view(self._U_rho[:, 0], term).copy_(U_rho_term.movedim(1, -1))

    def update_rho_atom(self, C: Wavefunction, fillings: Fillings) -> None:
        """Update atomic density matrices from wavefunctions `C` and `fillings`."""
        basis = C.basis
        assert isinstance(basis.kpoints, Kmesh)
        O_psi_U = self._get_O_psi_U(basis, full_basis=bool(C.band_division))
        n_orb_tot = O_psi_U.coeff.shape[2]
        if not n_orb_tot:
            return

        C_occ = C[:, :, : fillings.n_bands]
        P_all = (C_occ ^ O_psi_U).wait()  # (n_spins, nk_mine, n_bands, n_orb_tot)
        for term in self.terms:
            term.update_rho(P_all, basis, fillings)

    def update_potential(self) -> torch.Tensor:
        """Compute DFT+U energy and potential `_U_rho` from current `rho_atom`."""
        n_orb_tot = len(self._orb_sel)
        if not n_orb_tot:
            self._U_rho = torch.zeros(
                (self._n_spins, 1, 0, 0), dtype=torch.cdouble, device=rc.device
            )
            return torch.tensor(0.0, device=rc.device)

        Utot = torch.tensor(0.0, device=rc.device)
        U_rho = torch.zeros(
            (self._n_spins, n_orb_tot, n_orb_tot), dtype=torch.cdouble, device=rc.device
        )
        for term in self.terms:
            E_term, U_rho_term = term.compute_U()
            Utot = Utot + self._w_spin * E_term
            self._U_rho_view(U_rho, term).copy_(U_rho_term.movedim(1, -1))

        self._U_rho = U_rho.unsqueeze(1)  # broadcast along k-points in rhoAtom_grad
        return Utot

    def rhoAtom_computeU(self, C: Wavefunction, fillings: Fillings) -> torch.Tensor:
        """Compute symmetrized atomic density matrices, DFT+U energy, and potential."""
        self.update_rho_atom(C, fillings)
        return self.update_potential()

    def rhoAtom_grad(self, C: Wavefunction) -> Wavefunction:
        """Apply DFT+U Hamiltonian contribution to wavefunction `C`."""
        assert self._U_rho is not None
        if not self._U_rho.shape[-1]:
            return C.zeros_like()
        O_psi_U = self._get_O_psi_U(C.basis, full_basis=bool(C.band_division))
        psi_C = (O_psi_U ^ C).wait()
        result = O_psi_U @ (self._U_rho @ psi_C)
        result.band_division = C.band_division
        return result

    def accumulate_geometry_grad(self, C_occ: Wavefunction, wf: torch.Tensor) -> None:
        """Accumulate DFT+U forces and stresses to `ions.positions.grad` and
        `lattice.grad`."""
        assert self._U_rho is not None
        if not self._U_rho.shape[-1]:
            return
        basis = C_occ.basis
        ions = basis.ions
        if not (ions.positions.requires_grad or ions.lattice.requires_grad):
            return

        assert not C_occ.band_division
        O_psi_U = self._get_O_psi_U(basis, full_basis=False)
        P_C = (O_psi_U ^ C_occ).wait()
        P_C_grad = (self._U_rho @ P_C) * wf[:, :, None]
        O_psi_U_grad = C_occ @ P_C_grad.transpose(-2, -1).conj()

        n_spins, nk_mine, _, n_spinor, n_basis_mine = O_psi_U_grad.coeff.shape
        orb_grad = torch.zeros(
            (
                n_spins,
                nk_mine,
                ions.n_atomic_orbitals(n_spinor),
                n_spinor,
                n_basis_mine,
            ),
            dtype=torch.cdouble,
            device=rc.device,
        )
        orb_grad.index_add_(2, self._orb_sel, O_psi_U_grad.coeff)

        if n_spinor == 2:
            proj_grad = torch.empty(
                (1, nk_mine, ions.n_orbital_projectors, 1, n_basis_mine),
                dtype=torch.cdouble,
                device=rc.device,
            )
            i_proj_start = 0
            i_psi_start = 0
            for n_ions_i, ps in zip(ions.n_ions_type, ions.pseudopotentials):
                n_proj_each = ps.n_orbital_projectors
                n_psi_each = ps.n_atomic_orbitals(n_spinor)
                i_proj_stop = i_proj_start + n_ions_i * n_proj_each
                i_psi_stop = i_psi_start + n_ions_i * n_psi_each
                orb_cur = orb_grad[0, :, i_psi_start:i_psi_stop]
                if ps.is_relativistic:
                    orb_cur = orb_cur.unflatten(1, (n_ions_i, n_psi_each))
                    Ylm_to_spin_angle = ps.pqn_psi.get_spin_angle_transform()
                    proj_cur = torch.einsum(
                        "kibsg, psb -> kipg", orb_cur, Ylm_to_spin_angle.conj()
                    ).flatten(1, 2)
                else:
                    proj_cur = orb_cur[:, 0::2, 0] + orb_cur[:, 1::2, 1]
                proj_grad[0, :, i_proj_start:i_proj_stop, 0] = proj_cur
                i_proj_start = i_proj_stop
                i_psi_start = i_psi_stop
        else:
            proj_grad = orb_grad.sum(dim=0, keepdim=True)

        O_psi = ions._get_projectors(basis, get_psi=True, with_overlap=True)
        O_psi.grad = Wavefunction(basis, coeff=proj_grad)
        ions._projectors_grad(O_psi, is_psi=True, with_overlap=True)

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

    def update_rho(
        self,
        P_all: torch.Tensor,
        basis: Basis,
        fillings: Fillings,
    ) -> None:
        """Update atomic density matrix `rho_atom` from orbital projections."""
        kpoints = basis.kpoints
        assert isinstance(kpoints, Kmesh)
        # P has <C | O | phi>: rho_{m, M} = sum_kb w_k f_{skb} <phi_m | O | C><C | O | phi_M>
        P = P_all[..., self.orb_slice].unflatten(-1, (self.n_atoms, self.dim))
        rho = torch.einsum(
            "k, skb, skbam, skbaM -> samM", basis.wk, fillings.f, P.conj(), P
        ).contiguous()
        dist.all_reduce(rho, group=kpoints.group)

        if self.symmetries is not None:
            rho = self.symmetries.symmetrize_spherical(
                rho,
                self.atom_slice,
                self.l,
                spinor=self.spinor,
                relativistic=self.is_relativistic,
                use_k_inversion=kpoints.use_inversion,
            )
        self.rho_atom = rho

    def compute_U(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(E_term_unweighted, U_rho_term)` from current `rho_atom`."""
        rho = self.rho_atom
        assert rho is not None
        Uprefac = 0.5 * self.UminusJ
        E_term = Uprefac * torch.einsum("samm->", rho - rho @ rho).real
        eye_dim = torch.eye(self.dim, dtype=torch.cdouble, device=rc.device)
        U_rho_term = Uprefac * (eye_dim - 2.0 * rho)
        return E_term, U_rho_term


_ORBITAL_L = {"s": 0, "p": 1, "d": 2, "f": 3}
