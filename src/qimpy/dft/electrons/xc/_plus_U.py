from __future__ import annotations
from collections.abc import Mapping, Sequence

import torch
import torch.distributed as dist

from qimpy import TreeNode, dft, log, rc
from qimpy.io import CheckpointPath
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
        save: Mapping[str, str | Sequence[str]] | str | None = None,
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
        save
            :yaml:`Variables to save in checkpoints for each stage.`
            Supported variables: ``rho`` (in group ``density``) and ``U_rho`` (in
            group ``potential``).
        """
        super().__init__(save=save)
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
        self._has_rho = bool(len(self._orb_sel))
        if len(self._orb_sel) and (cp_rho := checkpoint_in.member("rho")):
            rho = checkpoint_in.read("rho")
            expected_shape = (self._n_spins, len(self._orb_sel), len(self._orb_sel))
            if tuple(rho.shape) != expected_shape:
                raise ValueError(
                    f"PlusU rho shape {tuple(rho.shape)} in {cp_rho.path} "
                    f"does not match expected {expected_shape}."
                )
            for term in self.terms:
                term.rho_atom = term.view_mine(rho).clone()
        if len(self._orb_sel) and (cp_U_rho := checkpoint_in.member("U_rho")):
            U_rho = checkpoint_in.read("U_rho")
            expected_shape = (self._n_spins, len(self._orb_sel), len(self._orb_sel))
            if tuple(U_rho.shape) != expected_shape:
                raise ValueError(
                    f"PlusU U_rho shape {tuple(U_rho.shape)} in {cp_U_rho.path} "
                    f"does not match expected {expected_shape}."
                )
            self._U_rho = U_rho.unsqueeze(1)

    def configure_save_variables(self, *, has_rho: bool) -> None:
        """Configure whether atomic density matrix `rho` is active to save."""
        self._has_rho = has_rho and bool(len(self._orb_sel))

    def save_variable_groups(self) -> dict[str, str | None]:
        variables: dict[str, str | None] = {}
        if len(self._orb_sel):
            if self._has_rho:
                variables["rho"] = "density"
            variables["U_rho"] = "potential"
        return variables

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
        return [term.view_mine(self._U_rho[:, 0]).clone() for term in self.terms]

    @U_rho.setter
    def U_rho(self, values: list[torch.Tensor]) -> None:
        assert (self._U_rho is not None) and (len(values) == len(self.terms))
        for term, U_rho_term in zip(self.terms, values):
            term.view_mine(self._U_rho[:, 0]).copy_(U_rho_term)

    def update_density(self, system: dft.System) -> None:
        """Update atomic density matrices from `system.electrons` `(C, fillings)`."""
        el = system.electrons
        C = el.C
        fillings = el.fillings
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

    def update_potential(self, system: dft.System, requires_grad: bool = True) -> None:
        """Compute DFT+U energy and (if `requires_grad`) potential `_U_rho`."""
        n_orb_tot = len(self._orb_sel)
        if not n_orb_tot:
            self._U_rho = torch.zeros(
                (self._n_spins, 1, 0, 0), dtype=torch.cdouble, device=rc.device
            )
            system.energy["U"] = torch.tensor(0.0, device=rc.device)
            return

        Utot = torch.tensor(0.0, device=rc.device)
        U_rho = (
            torch.zeros(
                (self._n_spins, n_orb_tot, n_orb_tot),
                dtype=torch.cdouble,
                device=rc.device,
            )
            if requires_grad
            else None
        )
        for term in self.terms:
            E_term, U_rho_term = term.compute_U()
            Utot = Utot + self._w_spin * E_term
            if U_rho is not None:
                term.view_mine(U_rho).copy_(U_rho_term)

        if U_rho is not None:
            self._U_rho = U_rho.unsqueeze(
                1
            )  # broadcast along k-points in add_hamiltonian
        system.energy["U"] = Utot

    def update_energy(self, system: dft.System) -> None:
        pass

    def add_hamiltonian(self, C: Wavefunction, HC: Wavefunction) -> None:
        """Apply DFT+U Hamiltonian contribution to `C`, accumulating into `HC`."""
        assert self._U_rho is not None
        if not self._U_rho.shape[-1]:
            return
        O_psi_U = self._get_O_psi_U(C.basis, full_basis=bool(C.band_division))
        psi_C = (O_psi_U ^ C).wait()
        result = O_psi_U @ (self._U_rho @ psi_C)
        result.band_division = C.band_division
        HC += result

    def accumulate_geometry_grad(
        self, system: dft.System, C_occ: Wavefunction, wf: torch.Tensor
    ) -> None:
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
        orb_grad = Wavefunction(
            basis,
            n_bands=ions.n_atomic_orbitals(basis.n_spinor),
            n_spins=C_occ.coeff.shape[0],
        )
        orb_grad.coeff.index_add_(2, self._orb_sel, O_psi_U_grad.coeff)
        ions.get_atomic_orbitals_grad(orb_grad, with_overlap=True)

    def load_fixed_hamiltonian(self, system: dft.System, system_H: dft.System) -> None:
        """Load +U potential matrix `_U_rho` from `system_H` for fixed-H runs."""
        n_orb_tot = len(self._orb_sel)
        if not n_orb_tot:
            self._U_rho = torch.zeros(
                (self._n_spins, 1, 0, 0), dtype=torch.cdouble, device=rc.device
            )
            return
        plus_U_H = system_H.electrons.xc.plus_U
        if (plus_U_H is None) or (plus_U_H._U_rho is None):
            raise ValueError(
                "PlusU fixed_H calculation requires converged 'U_rho' "
                "(from a checkpoint with saved 'U_rho' or a converged System)."
            )
        expected_shape = (self._n_spins, 1, n_orb_tot, n_orb_tot)
        if tuple(plus_U_H._U_rho.shape) != expected_shape:
            raise ValueError(
                f"PlusU U_rho shape {tuple(plus_U_H._U_rho.shape)} does not match "
                f"expected {expected_shape}."
            )
        self._U_rho = plus_U_H._U_rho.detach()

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        for term in self.terms:
            attrs[f"{term.specie} {term.orb_desc}"] = term.UminusJ
        n_orb_tot = len(self._orb_sel)
        if not n_orb_tot:
            return
        if ("rho" in variables) and all(
            term.rho_atom is not None for term in self.terms
        ):
            rho = torch.zeros(
                (self._n_spins, n_orb_tot, n_orb_tot),
                dtype=torch.cdouble,
                device=rc.device,
            )
            for term in self.terms:
                assert term.rho_atom is not None
                term.view_mine(rho).copy_(term.rho_atom)
            cp_path.write("rho", rho)
        if ("U_rho" in variables) and (self._U_rho is not None):
            cp_path.write("U_rho", self._U_rho[:, 0])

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

    def view_mine(self, mat: torch.Tensor) -> torch.Tensor:
        """View into combined `(n_spins, n_orb_tot, n_orb_tot)` matrix for this term.
        Returns a view of shape `(n_spins, n_atoms, dim, dim)`."""
        return (
            mat[:, self.orb_slice, self.orb_slice]
            .unflatten(1, (self.n_atoms, self.dim))
            .unflatten(3, (self.n_atoms, self.dim))
            .diagonal(dim1=1, dim2=3)
            .movedim(-1, 1)
        )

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
