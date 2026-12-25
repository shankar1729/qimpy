from __future__ import annotations
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch

from qimpy import dft, rc
from qimpy.dft.ions import Pseudopotential
from qimpy.dft.ions._augmentation import ATOM_CHUNK_BYTES
from qimpy.grid import FieldG, FieldH, Grid
from qimpy.grid.coulomb._cached import KernelCached
from qimpy.math import RadialFunction, spherical_harmonics as sh
from qimpy.math.quintic_spline import Interpolator


class _DeltaKKey(NamedTuple):
    """Cache key for `(is_complex, delta_k)` augmentation lookups."""

    is_complex: bool  #: Whether pair density uses full complex grid
    delta_k: tuple[float, float, float] | None  #: Normalized k-point difference


class _DeltaKStressData(NamedTuple):
    """Reciprocal-space derivative data for augmentation stress cached by _DeltaKKey."""

    q_sel: torch.Tensor  #: Selected Cartesian G + delta_k vectors (nG x 3)
    rad_Y_prime: list[torch.Tensor]  #: Per-species i^L grad_q(Q Y_LM) (3 x n_ch x nG)


class _DeltaKData(NamedTuple):
    """G-sphere indices and `Q(G + delta_k)` data cached by _DeltaKKey."""

    index_flat: torch.Tensor  #: Indices of |G + delta_k| <= G_cut into flattened mesh
    q_frac_sel: torch.Tensor  #: Selected fractional G + delta_k vectors (nG x 3)
    rad_Y: list[torch.Tensor]  #: Per-species i^L Q(q) Y_LM(q) of shape (n_ch, nG)


class _SpeciesAugmentation:
    """Pair-density augmentation data for one ultrasoft species."""

    atom_slice: slice  #: Slice of this species in `ions.positions`
    proj_slice: slice  #: Slice of this species in flat projector arrays
    ps: Pseudopotential  #: Species pseudopotential
    n_proj: int  #: Projectors per atom (orbital count)
    n_spinor: int  #: Spinor components (1 or 2)
    n_proj_s: int  #: Spin-projected projectors per atom (`n_proj * n_spinor`)
    n_atoms: int  #: Number of atoms of this species
    overlaps_lj: torch.Tensor | None  #: Spin-orbit projector overlap matrix
    q_idx: torch.Tensor  #: Radial Q index `q` for each `(q, L, M)` channel
    lm_idx: torch.Tensor  #: Combined `(L, M)` index into `Y_LM` per channel
    phase_L: torch.Tensor  #: Complex multipole phase `i^L` per channel
    gaunt_ch: torch.Tensor  #: Gaunt coefficients `(n_ch, n_proj, n_proj)`

    def __init__(
        self,
        atom_slice: slice,
        proj_slice: slice,
        ps: Pseudopotential,
        n_spinor: int,
    ) -> None:
        assert ps.Q is not None
        self.atom_slice = atom_slice
        self.proj_slice = proj_slice
        self.ps = ps
        self.n_proj = ps.n_projectors
        self.n_spinor = n_spinor
        self.n_proj_s = self.n_proj * n_spinor
        self.n_atoms = atom_slice.stop - atom_slice.start
        self.overlaps_lj = (
            ps.pqn_beta.overlaps_lj(diagonal_only=True)
            if ((n_spinor == 2) and ps.is_relativistic)
            else None
        )

        # Compress (q, L, M) channels where L matches ps.Q.l (preserving ps.gaunt layout):
        L_max_sp = int(ps.Q.l.max().item())
        L_all = torch.arange(L_max_sp + 1, device=rc.device)
        L_all = L_all.repeat_interleave(2 * L_all + 1)
        is_even = L_all % 2 == 0
        LM_cat = torch.cat((torch.where(is_even)[0], torch.where(~is_even)[0]))
        gaunt_cat = torch.cat(ps.gaunt, dim=1)  # (n_Q, n_LM_sp, n_proj, n_proj)
        q_idx, col_idx = torch.where(ps.Q.l[:, None] == L_all[LM_cat][None, :])
        self.q_idx = q_idx
        self.lm_idx = LM_cat[col_idx]
        L_ch = L_all[self.lm_idx]
        self.phase_L = ((1j) ** L_ch).to(torch.cdouble)
        self.gaunt_ch = gaunt_cat[q_idx, col_idx].to(torch.cdouble)  # (n_ch, p, p)

    @property
    def n_ch(self) -> int:
        """Number of `(q, L, M)` augmentation channels for this species."""
        return int(self.q_idx.shape[0])

    def prepare_proj(self, proj: torch.Tensor) -> torch.Tensor:
        """Extract species projections `(n_spin, n_proj_tot, n_bands)` with `overlaps_lj`."""
        P = proj[:, self.proj_slice, :].unflatten(1, (self.n_atoms, self.n_proj_s))
        if self.overlaps_lj is not None:
            P = torch.einsum("ij, saj b -> saib", self.overlaps_lj, P)
        if self.n_spinor == 2:
            P = P.unflatten(2, (self.n_proj, 2))
        return P

    def finish_proj_grad(self, P_eff_grad: torch.Tensor) -> torch.Tensor:
        """Map species projector gradient back through `overlaps_lj` and flatten."""
        if self.n_spinor == 2:
            P_eff_grad = P_eff_grad.flatten(2, 3)  # merge (n_proj, n_spinor)
        if self.overlaps_lj is not None:
            P_eff_grad = torch.einsum("ij, sajb -> saib", self.overlaps_lj, P_eff_grad)
        return P_eff_grad.flatten(1, 2)  # (n_spin, n_atoms * n_proj_s, n_bands)

    def atom_chunks(self, n_batch: int, nG: int) -> list[slice]:
        """Split atoms so `(n_batch, n_ch, nG)` complex intermediates fit `ATOM_CHUNK_BYTES`."""
        bytes_per_atom = 16 * max(1, n_batch) * max(1, nG * self.n_ch)
        n_chunk = max(1, ATOM_CHUNK_BYTES // bytes_per_atom)
        return [
            slice(i, min(i + n_chunk, self.n_atoms))
            for i in range(0, self.n_atoms, n_chunk)
        ]


class PairAugmentation:
    """Ultrasoft pair-density augmentation on the wavefunction density grid for EXX."""

    grid: Grid  #: Wavefunction pair-density grid
    ions: dft.ions.Ions  #: Ionic system with positions and pseudopotentials
    n_spins: int  #: Number of explicit spin channels
    n_spinor: int  #: Spinor components (1 or 2)
    L_max: int  #: Maximum augmentation multipole L across species
    G_cut_max: float  #: Minimum pseudopotential Gmax cutoff across species
    species: list[_SpeciesAugmentation]  #: Per-species augmentation data
    _dk_cache: dict[_DeltaKKey, _DeltaKData]  #: Cached Q(G + delta_k) tables
    _dk_stress_cache: dict[_DeltaKKey, _DeltaKStressData]  #: Cached Q stress tables
    _cached_Gbasis: torch.Tensor | None  #: Lattice Gbasis for cache invalidation

    def __init__(
        self,
        grid: Grid,
        ions: dft.ions.Ions,
        n_spins: int,
        n_spinor: int,
    ) -> None:
        self.grid = grid
        self.ions = ions
        self.n_spins = n_spins
        self.n_spinor = n_spinor
        self._dk_cache = {}
        self._dk_stress_cache = {}
        self._cached_Gbasis = None

        self.species = []
        i_proj_start = 0
        for ps, atom_slice in zip(ions.pseudopotentials, ions.slices):
            n_atoms = atom_slice.stop - atom_slice.start
            n_proj_s = ps.n_projectors * n_spinor
            proj_slice = slice(i_proj_start, i_proj_start + n_atoms * n_proj_s)
            i_proj_start = proj_slice.stop
            if ps.Q is not None:
                self.species.append(
                    _SpeciesAugmentation(atom_slice, proj_slice, ps, n_spinor)
                )

        self.L_max = (
            max(
                int(sp.ps.Q.l.max().item())
                for sp in self.species
                if (sp.ps.Q is not None)
            )
            if self.species
            else 0
        )
        gmax_list = [sp.ps.Gmax for sp in self.species if sp.ps.Gmax > 0.0]
        self.G_cut_max = min(gmax_list) if gmax_list else float("inf")

    def prepare_proj(self, proj: torch.Tensor) -> list[torch.Tensor]:
        """Prepare per-species projector tensors from `(n_spin, n_proj_tot, n_bands)`."""
        return [sp.prepare_proj(proj) for sp in self.species]

    def augment(
        self,
        n_pair_tilde: FieldH | FieldG,
        P_a: list[torch.Tensor],
        P_b: list[torch.Tensor],
        delta_k: Sequence[float] | torch.Tensor | None,
    ) -> None:
        """Add ultrasoft pair augmentation charges into `n_pair_tilde` in reciprocal space."""
        if not self.species:
            return
        is_complex = n_pair_tilde.is_complex
        dk_data = self._get_dk_data(is_complex, delta_k)
        nG = int(dk_data.index_flat.shape[0])
        if not nG:
            return

        n_a = P_a[0].shape[-1]
        n_b = P_b[0].shape[-1]
        n_s = self.n_spins
        n_pairs = n_a * n_b * n_s
        n_aug_flat = torch.zeros((n_pairs, nG), dtype=torch.cdouble, device=rc.device)

        for sp, P_a_sp, P_b_sp, rad_Y in zip(self.species, P_a, P_b, dk_data.rad_Y):
            coeff = self._compute_pair_coeff(sp, P_a_sp, P_b_sp)
            for atoms in sp.atom_chunks(max(n_pairs, sp.n_ch), nG):
                Q_chunk = self._get_Q_chunk(dk_data, sp, rad_Y, atoms)
                n_aug_flat += coeff[:, atoms].flatten(1, 2) @ Q_chunk

        # Add with 1/volume normalization matching soft pair density:
        inv_volume = 1.0 / self.grid.lattice.volume
        data_flat = n_pair_tilde.data.flatten(-3, -1)
        data_flat[..., dk_data.index_flat] += (inv_volume * n_aug_flat).view(
            n_a, n_b, n_s, nG
        )

    def accumulate_proj_grad(
        self,
        V_pair_tilde: FieldH | FieldG,
        P_b: list[torch.Tensor],
        fp: torch.Tensor,
        prefac_H: float,
        HC_proj: torch.Tensor,
        delta_k: Sequence[float] | torch.Tensor | None,
    ) -> None:
        """Project reciprocal-space `V_pair_tilde` onto Q and accumulate into `HC_proj`."""
        if not self.species:
            return
        is_complex = V_pair_tilde.is_complex
        dk_data = self._get_dk_data(is_complex, delta_k)
        nG = int(dk_data.index_flat.shape[0])
        if not nG:
            return

        # Extract weighted reciprocal-space pair potential:
        n_a, n_b, n_s = V_pair_tilde.data.shape[:3]
        n_pairs = n_a * n_b * n_s
        V_w = self._extract_V_w(V_pair_tilde, dk_data, is_complex, n_pairs, nG)
        fp_w = fp * prefac_H  # (n_spin, n_b)

        # Project potential onto Q channels and map back to projector gradients:
        proj_einsum = (
            "absnij, snjSb, sb -> sniSa"
            if self.n_spinor == 2
            else "absnij, snjb, sb -> snia"
        )
        for sp, P_b_sp, rad_Y in zip(self.species, P_b, dk_data.rad_Y):
            V_coeff = torch.empty(
                (n_pairs, sp.n_atoms, sp.n_ch), dtype=torch.cdouble, device=rc.device
            )
            for atoms in sp.atom_chunks(max(n_pairs, sp.n_ch), nG):
                Q_chunk = self._get_Q_chunk(dk_data, sp, rad_Y, atoms)
                V_q = V_w @ Q_chunk.conj().T
                if not is_complex:
                    V_q = V_q.real.to(torch.cdouble)
                V_coeff[:, atoms] = V_q.unflatten(
                    1, (atoms.stop - atoms.start, sp.n_ch)
                )

            # Transform Q-channel gradients through Gaunt and P_b into HC_proj:
            V_coeff_view = V_coeff.view(n_a, n_b, n_s, sp.n_atoms, sp.n_ch)
            V_rho = torch.einsum("qij, absnq -> absnij", sp.gaunt_ch, V_coeff_view)
            P_a_eff_grad = torch.einsum(proj_einsum, V_rho, P_b_sp, fp_w)
            HC_proj[:, sp.proj_slice, :] += sp.finish_proj_grad(P_a_eff_grad)

    def accumulate_geometry_grad(
        self,
        V_pair_tilde: FieldH | FieldG,
        P_a: list[torch.Tensor],
        P_b: list[torch.Tensor],
        f: torch.Tensor,
        fp: torch.Tensor,
        prefac_E: float,
        delta_k: Sequence[float] | torch.Tensor | None,
        *,
        pos_grad: torch.Tensor | None,
        lattice_grad: torch.Tensor | None,
    ) -> None:
        """Accumulate forces and `Q`-derivative/volume stresses for `delta_k`."""
        if (not self.species) or ((pos_grad is None) and (lattice_grad is None)):
            return
        is_complex = V_pair_tilde.is_complex
        dk_data = self._get_dk_data(is_complex, delta_k)
        nG = int(dk_data.index_flat.shape[0])
        if not nG:
            return
        dk_stress = (
            None
            if (lattice_grad is None)
            else self._get_dk_stress_data(is_complex, delta_k, dk_data)
        )

        # Prepare occupation-weighted reciprocal-space pair potential:
        n_a, n_b, n_s = V_pair_tilde.data.shape[:3]
        n_pairs = n_a * n_b * n_s
        V_w = self._extract_V_w(V_pair_tilde, dk_data, is_complex, n_pairs, nG)
        w_pair = (2.0 * prefac_E) * torch.einsum("sa, sb -> abs", f, fp).reshape(
            n_pairs
        )
        V_w_geom = w_pair[:, None] * V_w.conj()

        # Accumulate forces and stress intermediates per species:
        volume_term = 0.0
        for i_sp, (sp, P_a_sp, P_b_sp, rad_Y) in enumerate(
            zip(self.species, P_a, P_b, dk_data.rad_Y)
        ):
            coeff = self._compute_pair_coeff(sp, P_a_sp, P_b_sp)
            W_phase_sum = (
                torch.zeros((sp.n_ch, nG), dtype=torch.cdouble, device=rc.device)
                if (dk_stress is not None)
                else None
            )
            for atoms in sp.atom_chunks(max(n_pairs, sp.n_ch), nG):
                n_chunk = atoms.stop - atoms.start
                start = sp.atom_slice.start
                atom_slice_sub = slice(start + atoms.start, start + atoms.stop)
                phase = self.ions.translation_phase(
                    dk_data.q_frac_sel, atom_slice_sub
                ).T  # (n_chunk, nG)
                # Contract pair weights and potential before expanding onto Q channels:
                W_chunk = (coeff[:, atoms].flatten(1, 2).T @ V_w_geom).unflatten(
                    0, (n_chunk, sp.n_ch)
                )  # (n_chunk, n_ch, nG)
                W_phase = W_chunk * phase[:, None, :]
                if W_phase_sum is not None:
                    W_phase_sum += W_phase.sum(dim=0)

                # Accumulate position forces and volume stress contribution:
                WN_chunk = (W_phase * rad_Y[None, :, :]).sum(dim=1)  # (n_chunk, nG)
                if pos_grad is not None:
                    pos_grad[atom_slice_sub] += (2.0 * np.pi) * (
                        WN_chunk.imag @ dk_data.q_frac_sel
                    )
                if lattice_grad is not None:
                    volume_term += float(WN_chunk.real.sum())

            # Accumulate Q-derivative stress for this species:
            if (lattice_grad is not None) and (dk_stress is not None):
                assert W_phase_sum is not None
                dQ_G = torch.einsum(
                    "qG, jqG -> jG", W_phase_sum, dk_stress.rad_Y_prime[i_sp]
                ).real
                lattice_grad -= dk_stress.q_sel.T @ dQ_G.T

        # Apply overall cell-volume stress contribution from 1/volume normalization:
        if lattice_grad is not None:
            lattice_grad -= volume_term * torch.eye(3, device=rc.device)

    def _get_dk_stress_data(
        self,
        is_complex: bool,
        delta_k: Sequence[float] | torch.Tensor | None,
        dk_data: _DeltaKData,
    ) -> _DeltaKStressData:
        """Compute or retrieve cached `Q(G + delta_k)` derivatives for stress."""
        dk_key, _ = KernelCached._normalize_dk(delta_k)
        cache_key = _DeltaKKey(is_complex, dk_key)
        if cache_key in self._dk_stress_cache:
            return self._dk_stress_cache[cache_key]

        # Build Cartesian q vectors, spherical harmonics, and radial interpolators:
        q_sel = dk_data.q_frac_sel @ self.grid.lattice.Gbasis.T
        q_mag_sel = q_sel.norm(dim=-1)
        q_mag_safe = torch.where(q_mag_sel > 0.0, q_mag_sel, 1.0)
        q_hat = q_sel / q_mag_safe[:, None]
        Y_sel, Y_prime = sh.get_harmonics_and_prime(self.L_max, q_sel)
        Ginterp = Interpolator(q_mag_sel, RadialFunction.DG)
        Ginterp_prime = Interpolator(q_mag_sel, RadialFunction.DG, deriv=1)

        # Evaluate per-species i^L grad_q(Q(q) Y_LM(q)):
        rad_Y_prime: list[torch.Tensor] = []
        for sp in self.species:
            assert sp.ps.Q is not None
            Q_rad = Ginterp(sp.ps.Q.f_tilde_coeff)
            Q_rad_prime = Ginterp_prime(sp.ps.Q.f_tilde_coeff)
            phase = sp.phase_L[None, :, None]
            rad_Y_prime.append(
                phase
                * (
                    Q_rad_prime[sp.q_idx][None]
                    * (q_hat.T[:, None] * Y_sel[sp.lm_idx][None])
                    + Q_rad[sp.q_idx][None] * Y_prime[:, sp.lm_idx]
                )
            )
        entry = _DeltaKStressData(q_sel=q_sel, rad_Y_prime=rad_Y_prime)
        self._dk_stress_cache[cache_key] = entry
        return entry

    def _compute_pair_coeff(
        self,
        sp: _SpeciesAugmentation,
        P_a_sp: torch.Tensor,
        P_b_sp: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `(n_pairs, n_atoms, n_ch)` augmentation coefficients for one species."""
        pair_einsum = (
            "sniSa, snjSb -> absnij" if self.n_spinor == 2 else "snia, snjb -> absnij"
        )
        rho_sp = torch.einsum(pair_einsum, P_a_sp, P_b_sp.conj())
        return torch.einsum("qij, absnij -> absnq", sp.gaunt_ch, rho_sp).flatten(0, 2)

    def _extract_V_w(
        self,
        V_pair_tilde: FieldH | FieldG,
        dk_data: _DeltaKData,
        is_complex: bool,
        n_pairs: int,
        nG: int,
    ) -> torch.Tensor:
        """Flatten selected reciprocal-space potential `(n_pairs, nG)` with half-grid weights."""
        V_data = (
            V_pair_tilde.data
            if is_complex
            else (V_pair_tilde.data * self.grid.weight2H)
        )
        return V_data.flatten(-3, -1)[..., dk_data.index_flat].reshape(n_pairs, nG)

    def _get_Q_chunk(
        self,
        dk_data: _DeltaKData,
        sp: _SpeciesAugmentation,
        rad_Y: torch.Tensor,
        atoms: slice,
    ) -> torch.Tensor:
        """Build `(n_chunk * n_ch, nG)` augmentation basis for atom chunk."""
        start = sp.atom_slice.start
        atom_slice_sub = slice(start + atoms.start, start + atoms.stop)
        phase = self.ions.translation_phase(dk_data.q_frac_sel, atom_slice_sub).T
        return (phase[:, None, :] * rad_Y[None, :, :]).flatten(0, 1)

    def _get_dk_data(
        self,
        is_complex: bool,
        delta_k: Sequence[float] | torch.Tensor | None,
    ) -> _DeltaKData:
        """Compute or retrieve cached `Q(G + delta_k)` data for `(is_complex, delta_k)`."""
        # Invalidate cached q data on lattice updates and check cache:
        lattice = self.grid.lattice
        if lattice.Gbasis is not self._cached_Gbasis:
            self._dk_cache.clear()
            self._dk_stress_cache.clear()
            self._cached_Gbasis = lattice.Gbasis

        dk_key, dk_tensor = KernelCached._normalize_dk(delta_k)
        cache_key = _DeltaKKey(is_complex, dk_key)
        if cache_key in self._dk_cache:
            return self._dk_cache[cache_key]

        # Select reciprocal-space vectors within Nyquist / pseudopotential cutoff:
        R_lengths = lattice.Rbasis.norm(dim=0)
        G_cut = np.pi * min(n / float(a) for n, a in zip(self.grid.shape, R_lengths))
        if ke_cutoff := self.grid.ke_cutoff:
            G_cut = min(G_cut, np.sqrt(2.0 * ke_cutoff))
        G_cut = min(G_cut, self.G_cut_max)

        iG_mesh = (
            self.grid.get_mesh("G" if is_complex else "H")
            .to(torch.double)
            .flatten(0, 2)
        )
        q_frac = iG_mesh if (dk_tensor is None) else (iG_mesh + dk_tensor)
        q_vec = q_frac @ lattice.Gbasis.T
        q_mag = q_vec.norm(dim=-1)
        index_flat = torch.where(q_mag <= G_cut)[0]
        q_frac_sel = q_frac[index_flat]
        q_sel = q_vec[index_flat]
        q_mag_sel = q_mag[index_flat]

        # Evaluate per-species i^L Q(q) Y_LM(q) on selected q vectors:
        Y_sel = sh.get_harmonics(self.L_max, q_sel)
        Ginterp = Interpolator(q_mag_sel, RadialFunction.DG)
        rad_Y: list[torch.Tensor] = []
        for sp in self.species:
            assert sp.ps.Q is not None
            Q_rad = Ginterp(sp.ps.Q.f_tilde_coeff)  # (n_Q, nG)
            rad_Y.append(Q_rad[sp.q_idx] * (Y_sel[sp.lm_idx] * sp.phase_L[:, None]))

        entry = _DeltaKData(index_flat=index_flat, q_frac_sel=q_frac_sel, rad_Y=rad_Y)
        self._dk_cache[cache_key] = entry
        return entry
