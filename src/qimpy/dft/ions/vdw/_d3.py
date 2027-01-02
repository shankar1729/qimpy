"""DFT-D3 (Grimme) dispersion corrections with BJ and zero damping."""

from __future__ import annotations
from collections.abc import Sequence
from functools import cache
from importlib import resources
from typing import Literal, NamedTuple

import numpy as np
import torch
import torch.distributed as dist

from qimpy import TreeNode, dft, log, rc
from qimpy.io import CheckpointPath, InvalidInputException, Unit
from ._pair_mesh import PeriodicPairMesh, accumulate_pair_grad, finish_pair_grad


class D3(TreeNode):
    """Grimme DFT-D3 empirical dispersion correction (BJ or zero damping)."""

    class XCParams(NamedTuple):
        """DFT-D3 functional-dependent scaling and damping parameters."""

        s6: float  #: Scaling factor for r^-6 term
        s8: float  #: Scaling factor for r^-8 term
        p1: float  #: `a1` for BJ damping or `s_r6` for zero damping
        p2: float  #: `a2` [a0] for BJ damping or `s_r8` for zero damping

    damping: Literal["bj", "zero"]  #: Damping variant ("bj" or "zero")
    s6: float | None  #: Optional override for r^-6 scaling factor
    s8: float | None  #: Optional override for r^-8 scaling factor
    a1: float | None  #: Optional override for BJ damping parameter a1
    a2: float | None  #: Optional override for BJ damping parameter a2 [a0]
    sr6: float | None  #: Optional override for zero-damping parameter s_r6
    sr8: float | None  #: Optional override for zero-damping parameter s_r8
    r_cut: float  #: Dispersion pair summation cutoff in Bohr
    r_cut_cn: float  #: Coordination-number summation cutoff in Bohr

    sqrtQ_types: torch.Tensor  #: Per-species sqrt(Q) (`n_types`)
    k2Rcov_types: torch.Tensor  #: Per-species k2 * R_cov [a0] (`n_types`)
    R0_pair_types: torch.Tensor  #: Per-pair R0 [a0] (`n_types x n_types`)
    cn_ref_types: torch.Tensor  #: Reference coordination numbers (`n_types x n_cn_max`)
    cn_mask_types: torch.Tensor  #: Valid CN entry mask (`n_types x n_cn_max`)
    c6_ref_types: (
        torch.Tensor
    )  #: Reference C6 (`n_types x n_types x n_cn_max x n_cn_max`)
    _mesh: PeriodicPairMesh  #: Cached periodic image generator for dispersion pairs
    _mesh_cn: PeriodicPairMesh  #: Cached periodic image generator for CN pairs

    def __init__(
        self,
        *,
        ions: dft.ions.Ions | None = None,
        damping: Literal["bj", "zero"] = "bj",
        s6: float | None = None,
        s8: float | None = None,
        a1: float | None = None,
        a2: float | None = None,
        sr6: float | None = None,
        sr8: float | None = None,
        r_cut: float = 200.0,
        r_cut_cn: float = 50.0,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize DFT-D3 dispersion parameters.

        Parameters
        ----------
        damping
            :yaml:`Damping form: 'bj' (Becke-Johnson, default) or 'zero'.`
        s6
            :yaml:`Optional override for r^-6 scale factor.`
        s8
            :yaml:`Optional override for r^-8 scale factor.`
        a1
            :yaml:`Optional override for BJ damping parameter a1.`
        a2
            :yaml:`Optional override for BJ damping parameter a2 (in Bohr).`
        sr6
            :yaml:`Optional override for zero-damping parameter s_r6.`
        sr8
            :yaml:`Optional override for zero-damping parameter s_r8.`
        r_cut
            :yaml:`Real-space dispersion pair summation cutoff in Bohr.`
        r_cut_cn
            :yaml:`Real-space coordination-number summation cutoff in Bohr.`
        """
        super().__init__()
        if damping not in ("bj", "zero"):
            raise InvalidInputException(
                f"DFT-D3 damping must be 'bj' or 'zero', got {damping!r}."
            )
        if damping == "bj" and (sr6 is not None or sr8 is not None):
            raise InvalidInputException(
                "Parameters 'sr6'/'sr8' apply only to damping='zero' (use a1/a2 for 'bj')."
            )
        if damping == "zero" and (a1 is not None or a2 is not None):
            raise InvalidInputException(
                "Parameters 'a1'/'a2' apply only to damping='bj' (use sr6/sr8 for 'zero')."
            )

        self.damping = damping
        self.s6 = None if s6 is None else float(s6)
        self.s8 = None if s8 is None else float(s8)
        self.a1 = None if a1 is None else float(a1)
        self.a2 = None if a2 is None else float(a2)
        self.sr6 = None if sr6 is None else float(sr6)
        self.sr8 = None if sr8 is None else float(sr8)
        self.r_cut = float(r_cut)
        self.r_cut_cn = float(r_cut_cn)
        self._mesh = PeriodicPairMesh(self.r_cut)
        self._mesh_cn = PeriodicPairMesh(self.r_cut_cn)

        self._init_species_tables(ions)

    def _init_species_tables(self, ions: dft.ions.Ions | None) -> None:
        """Load per-species and per-pair D3 parameters for `ions`."""
        data = _load_d3_data()
        n_types = 0 if (ions is None) else ions.n_types
        sqrtQ_list: list[float] = []
        k2Rcov_list: list[float] = []
        Z_list: list[int] = []
        cn_refs_list: list[np.ndarray] = []
        cn_inds_list: list[np.ndarray] = []

        if ions is not None:
            log.info(
                f"\nInitializing DFT-D3{'(BJ)' if self.damping == 'bj' else ''} dispersion:"
            )
            for symbol, ps in zip(ions.symbols, ions.pseudopotentials):
                Z = ps.atomic_number
                if (Z < 1) or (Z > _Z_MAX):
                    raise InvalidInputException(
                        f"Atomic number {Z} ({symbol}) not supported in DFT-D3 (1..{_Z_MAX})."
                    )
                sqrtQ_list.append(float(data["sqrtQ"][Z - 1]))
                k2Rcov_list.append(float(data["k2Rcov"][Z - 1]))
                Z_list.append(Z)
                sel = np.where(data["cn_Z"] == Z)[0]
                cn_refs_list.append(data["cn_ref"][sel])
                cn_inds_list.append(sel)
                cn_str = " ".join(f"{c:.2f}" for c in data["cn_ref"][sel])
                log.info(
                    f"  {symbol:>2s}:  sqrtQ: {sqrtQ_list[-1]:6.3f} a0"
                    f"  Rcov: {k2Rcov_list[-1] / _K2:6.3f} a0  CN: [{cn_str}]"
                )

        n_cn_max = max((len(c) for c in cn_refs_list), default=0)
        cn_ref = np.zeros((n_types, n_cn_max), dtype=np.float64)
        cn_mask = np.zeros((n_types, n_cn_max), dtype=bool)
        R0_pairs = np.zeros((n_types, n_types), dtype=np.float64)
        c6_ref = np.zeros((n_types, n_types, n_cn_max, n_cn_max), dtype=np.float64)

        for i in range(n_types):
            n_ci = len(cn_refs_list[i])
            cn_ref[i, :n_ci] = cn_refs_list[i]
            cn_mask[i, :n_ci] = True
            for j in range(n_types):
                z_lo, z_hi = (
                    min(Z_list[i], Z_list[j]) - 1,
                    max(Z_list[i], Z_list[j]) - 1,
                )
                R0_pairs[i, j] = (
                    data["R0_Angstrom"][(z_hi * (z_hi + 1)) // 2 + z_lo] * _ANGSTROM
                )
                n_cj = len(cn_refs_list[j])
                idx_i = cn_inds_list[i][:, None]
                idx_j = cn_inds_list[j][None, :]
                c_lo, c_hi = np.minimum(idx_i, idx_j), np.maximum(idx_i, idx_j)
                c6_ref[i, j, :n_ci, :n_cj] = data["c6_coeff"][
                    (c_hi * (c_hi + 1)) // 2 + c_lo
                ]

        self.sqrtQ_types = torch.tensor(
            sqrtQ_list, dtype=torch.double, device=rc.device
        )
        self.k2Rcov_types = torch.tensor(
            k2Rcov_list, dtype=torch.double, device=rc.device
        )
        self.R0_pair_types = torch.tensor(
            R0_pairs, dtype=torch.double, device=rc.device
        )
        self.cn_ref_types = torch.tensor(cn_ref, dtype=torch.double, device=rc.device)
        self.cn_mask_types = torch.tensor(cn_mask, dtype=torch.bool, device=rc.device)
        self.c6_ref_types = torch.tensor(c6_ref, dtype=torch.double, device=rc.device)

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["damping"] = self.damping
        attrs["r_cut"] = self.r_cut
        attrs["r_cut_cn"] = self.r_cut_cn
        for name in ("s6", "s8", "a1", "a2", "sr6", "sr8"):
            if (val := getattr(self, name)) is not None:
                attrs[name] = val

    def __call__(self, system: dft.System) -> torch.Tensor:
        """Compute DFT-D3 dispersion energy, accumulating forces and stresses."""
        ions = system.ions
        lattice = system.lattice
        positions = ions.positions
        if not ions.n_ions:
            return torch.tensor(0.0, dtype=torch.double, device=rc.device)

        xc_params = self.get_xc_params(
            system.electrons.xc._functional_name,
            self.damping,
            s6=self.s6,
            s8=self.s8,
            p1=(self.a1 if self.damping == "bj" else self.sr6),
            p2=(self.a2 if self.damping == "bj" else self.sr8),
        )

        # 1. Coordination numbers and CN-interpolated C6 weights:
        cn = self._compute_cn(system)
        L, L_prime = self._compute_cn_weights(ions.types, cn)
        C6_ij, dC6_dCN1 = self._contract_c6(ions.types, L, L_prime)
        sqrtQ_i = self.sqrtQ_types[ions.types]
        ratio_8_6 = 3.0 * (sqrtQ_i[:, None] * sqrtQ_i[None, :])
        R0_ij = (
            ratio_8_6.sqrt()
            if self.damping == "bj"
            else self.R0_pair_types[ions.types[:, None], ions.types[None, :]]
        )

        # 2. Sum damped r^-6 and r^-8 pair interactions over periodic images:
        need_forces = positions.requires_grad
        need_stress = lattice.requires_grad
        g_ij_mine = torch.zeros(
            (ions.n_ions, ions.n_ions), dtype=torch.double, device=rc.device
        )
        pos_grad_mine = torch.zeros_like(positions) if need_forces else None
        lat_grad_mine = (
            torch.zeros((3, 3), dtype=torch.double, device=rc.device)
            if need_stress
            else None
        )

        for chunk in self._mesh.iter_chunks(system, track_lattice=need_stress):
            r = torch.where(chunk.valid, chunk.r_sq.sqrt(), 1.0)
            terms = self._pair_terms(r, R0_ij[..., None], xc_params.p1, xc_params.p2)
            g_blk = -0.5 * (
                xc_params.s6 * terms.v6 + xc_params.s8 * ratio_8_6[..., None] * terms.v8
            )
            g_ij_mine += torch.where(chunk.valid, g_blk, 0.0).sum(dim=-1)

            if need_forces or need_stress:
                E_r_by_r = torch.where(
                    chunk.valid,
                    -C6_ij[..., None]
                    * (
                        xc_params.s6 * terms.dv6_by_r
                        + xc_params.s8 * ratio_8_6[..., None] * terms.dv8_by_r
                    ),
                    0.0,
                )
                accumulate_pair_grad(
                    pos_grad_mine,
                    lat_grad_mine,
                    E_r_by_r,
                    chunk.r_vec,
                    chunk.Rbasis,
                )

        E_mine = (g_ij_mine * C6_ij).sum()
        group = system.electrons.group
        if group.size() > 1:
            dist.all_reduce(E_mine, group=group)

        # 3. Propagate dE/dCN chain rule into forces and stresses if requested:
        if need_forces or need_stress:
            E_CN = 2.0 * (g_ij_mine * dC6_dCN1).sum(dim=1)
            if group.size() > 1:
                dist.all_reduce(E_CN, group=group)
            self._accumulate_cn_grad(system, E_CN, pos_grad_mine, lat_grad_mine)
            finish_pair_grad(system, pos_grad_mine, lat_grad_mine)

        return E_mine

    def _compute_cn(self, system: dft.System) -> torch.Tensor:
        """Compute coordination numbers for all ions in `system`."""
        ions = system.ions
        k2Rcov_i = self.k2Rcov_types[ions.types]
        k2Rcov_ij = (k2Rcov_i[:, None] + k2Rcov_i[None, :])[..., None]

        cn_mine = torch.zeros(ions.n_ions, dtype=torch.double, device=rc.device)
        for chunk in self._mesh_cn.iter_chunks(system, track_lattice=False):
            r = torch.where(chunk.valid, chunk.r_sq.sqrt(), 1.0)
            term = 1.0 / (
                1.0 + torch.exp(torch.clamp(-_K1 * (k2Rcov_ij / r - 1.0), max=50.0))
            )
            cn_mine += torch.where(chunk.valid, term, 0.0).sum(dim=(1, 2))

        group = system.electrons.group
        if group.size() > 1:
            dist.all_reduce(cn_mine, group=group)
        return cn_mine

    def _accumulate_cn_grad(
        self,
        system: dft.System,
        E_CN: torch.Tensor,
        pos_grad_mine: torch.Tensor | None,
        lat_grad_mine: torch.Tensor | None,
    ) -> None:
        """Accumulate CN-mediated forces and stresses into `pos_grad_mine`/`lat_grad_mine`."""
        ions = system.ions
        k2Rcov_i = self.k2Rcov_types[ions.types]
        k2Rcov_ij = (k2Rcov_i[:, None] + k2Rcov_i[None, :])[..., None]
        E_CN_sum = (E_CN[:, None] + E_CN[None, :])[..., None]
        need_stress = lat_grad_mine is not None

        for chunk in self._mesh_cn.iter_chunks(system, track_lattice=need_stress):
            r = torch.where(chunk.valid, chunk.r_sq.sqrt(), 1.0)
            exp_arg = torch.clamp(-_K1 * (k2Rcov_ij / r - 1.0), max=50.0)
            exp_term = torch.exp(exp_arg)
            f = 1.0 / (1.0 + exp_term)
            # df/dr / r = -(k1 * k2Rcov_ij / r^3) * exp / (1 + exp)^2
            df_by_r = (
                -(_K1 * k2Rcov_ij)
                * (f * f * exp_term)
                / (r * chunk.r_sq.clamp(min=1e-24))
            )
            E_r_by_r = torch.where(chunk.valid, E_CN_sum * df_by_r, 0.0)
            accumulate_pair_grad(
                pos_grad_mine, lat_grad_mine, E_r_by_r, chunk.r_vec, chunk.Rbasis
            )

    def _compute_cn_weights(
        self, types: torch.Tensor, cn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute reference-CN Gaussian weights `L` and derivative `dL/dCN` per ion."""
        ref = self.cn_ref_types[types]  # (n_ions, n_cn_max)
        mask = self.cn_mask_types[types]
        diff = cn[:, None] - ref
        log_w = torch.where(mask, -_K3 * diff.square(), -torch.inf)
        # Shift by row maximum so softmax never underflows to 0/0 at large CN:
        log_w_shifted = log_w - log_w.max(dim=-1, keepdim=True)[0]
        w = torch.where(mask, torch.exp(log_w_shifted), 0.0)
        L = w / w.sum(dim=-1, keepdim=True)
        cn_avg = (L * ref).sum(dim=-1, keepdim=True)
        L_prime = (2.0 * _K3) * L * (ref - cn_avg)
        return L, L_prime

    def _contract_c6(
        self, types: torch.Tensor, L: torch.Tensor, L_prime: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Contract `L` with species C6 tables to yield `C6_ij` and `dC6_ij/dCN_i`."""
        n_ions = len(types)
        n_types, n_cn = self.cn_ref_types.shape
        # Expand L along species blocks (n_ions, n_types * n_cn) so contraction is BLAS matmul:
        L_hot = torch.zeros(
            (n_ions, n_types, n_cn), dtype=torch.double, device=rc.device
        )
        L_hot[torch.arange(n_ions, device=rc.device), types] = L
        L_hot_flat = L_hot.reshape(n_ions, n_types * n_cn)

        T_atoms = self.c6_ref_types[types]  # (n_ions, n_types, n_cn, n_cn)
        A = torch.einsum("ia, isab -> isb", L, T_atoms).reshape(n_ions, n_types * n_cn)
        A_prime = torch.einsum("ia, isab -> isb", L_prime, T_atoms).reshape(
            n_ions, n_types * n_cn
        )
        return A @ L_hot_flat.T, A_prime @ L_hot_flat.T

    def _pair_terms(
        self, r: torch.Tensor, R0: torch.Tensor, p1: float, p2: float
    ) -> _PairTerms:
        """Return damped `r^-6`/`r^-8` potentials and `(dV/dr)/r` for active damping."""
        r2 = r.square()
        r4 = r2.square()
        r6 = r4 * r2
        r8 = r4.square()
        if self.damping == "bj":
            c = p1 * R0 + p2
            c6 = c.square().pow(3)
            c8 = c6 * c.square()
            v6 = 1.0 / (r6 + c6)
            v8 = 1.0 / (r8 + c8)
            return _PairTerms(
                v6=v6,
                dv6_by_r=-6.0 * r4 * (v6 * v6),
                v8=v8,
                dv8_by_r=-8.0 * r6 * (v8 * v8),
            )

        # Zero damping: V_n(r) = r^(alpha_n - n) / (r^alpha_n + 6 * (s_rn * R0)^alpha_n)
        # alpha_6 = 14, alpha_8 = 16 -> numerator is r^8 in both, keeping r=0 finite.
        r14 = r8 * r6
        r16 = r8 * r8
        re6 = (p1 * R0).pow(14)
        re8 = (p2 * R0).pow(16)
        inv_d6 = 1.0 / (r14 + 6.0 * re6)
        inv_d8 = 1.0 / (r16 + 6.0 * re8)
        v6 = r8 * inv_d6
        v8 = r8 * inv_d8
        f6_dmp = r14 * inv_d6
        f8_dmp = r16 * inv_d8
        dv6_by_r = (v6 / r2) * (-6.0 + _ALPHA6 * (1.0 - f6_dmp))
        dv8_by_r = (v8 / r2) * (-8.0 + _ALPHA8 * (1.0 - f8_dmp))
        return _PairTerms(v6=v6, dv6_by_r=dv6_by_r, v8=v8, dv8_by_r=dv8_by_r)

    @staticmethod
    def get_xc_params(
        functional_name: str,
        damping: Literal["bj", "zero"],
        *,
        s6: float | None = None,
        s8: float | None = None,
        p1: float | None = None,
        p2: float | None = None,
    ) -> XCParams:
        """Resolve D3 parameters for `functional_name` and `damping`, applying overrides."""
        table = _get_xc_table(damping)
        canon = _canonicalize_xc_name(functional_name)
        defaults = table.get(canon) if canon is not None else None
        if defaults is None:
            if None in (s6, s8, p1, p2):
                p_names = "s6, s8, a1, a2" if damping == "bj" else "s6, s8, sr6, sr8"
                raise InvalidInputException(
                    f"DFT-D3({damping}) parameters unavailable for XC functional "
                    f"'{functional_name}'. Specify all of ({p_names}) explicitly."
                )
            assert (
                (s6 is not None)
                and (s8 is not None)
                and (p1 is not None)
                and (p2 is not None)
            )
            return D3.XCParams(s6, s8, p1, p2)
        return D3.XCParams(
            defaults.s6 if s6 is None else s6,
            defaults.s8 if s8 is None else s8,
            defaults.p1 if p1 is None else p1,
            defaults.p2 if p2 is None else p2,
        )


# --- Internal helpers and tabulated constants ---


class _PairTerms(NamedTuple):
    """Damped `r^-6` / `r^-8` potentials and `(dV/dr)/r` derivatives."""

    v6: torch.Tensor
    dv6_by_r: torch.Tensor
    v8: torch.Tensor
    dv8_by_r: torch.Tensor


_Z_MAX = 94
_ALPHA6 = 14
_ALPHA8 = 16
_K1 = 16.0
_K2 = 4.0 / 3.0
_K3 = 4.0
_ANGSTROM = Unit.MAP["Angstrom"]


@cache
def _load_d3_data() -> dict[str, np.ndarray]:
    """Load packaged Grimme DFT-D3 parameters lazily once per process."""
    with resources.files("qimpy.dft.ions.vdw").joinpath("d3_data.npz").open("rb") as f:
        with np.load(f, allow_pickle=False) as npz:
            return {k: npz[k] for k in npz.files}


def _split_xc_token(name: str) -> tuple[str, str]:
    """Strip family prefix from normalized token `name` and return `(tag, stem)`."""
    for prefix in ("hyb_gga_", "hyb_mgga_", "hyb_", "gga_", "mgga_"):
        if name.startswith(prefix):
            name = name.removeprefix(prefix)
            break
    for tag in ("xc_", "x_", "c_"):
        if name.startswith(tag):
            return tag.removesuffix("_"), name.removeprefix(tag)
    return "", name


def _canonicalize_xc_name(functional_name: str) -> str | None:
    """Map QimPy / LibXC functional names onto canonical D3 table keys."""
    raw_tokens = functional_name.split()
    if ("*" in functional_name) or (len(raw_tokens) not in (1, 2)):
        return None
    tokens = [t.lower().replace("-", "_").split(":")[0] for t in raw_tokens]
    aliases = {
        "lc_pbe": "lc_wpbe",
        "tau_hcth": "thcth",
        "b88b95": "b1b95",
        "bhandhlyp": "bhlyp",
        "pbeh": "pbe0",
        "n12_sx": "n12sx",
        "mn12_sx": "mn12sx",
    }
    if len(tokens) == 1:
        raw = tokens[0]
        if raw == "lda" or raw.startswith("lda_"):
            return "lda"
        if raw == "hartree_fock":
            return "hf"
        tag, stem = _split_xc_token(raw)
        return None if tag == "c" else aliases.get(stem, stem)

    pair = dict(_split_xc_token(t) for t in tokens)
    if set(pair) != {"x", "c"}:
        return None
    x_stem, c_stem = pair["x"], pair["c"]
    if x_stem == c_stem:
        return aliases.get(x_stem, x_stem)
    pair_aliases = {
        ("b88", "op_b88"): "bop",
    }
    return pair_aliases.get((x_stem, c_stem))


# Functional parameter tables `(s6, s8, a1, a2)` for BJ and `(s6, s8, sr6, sr8)` for zero:
# Extracted from JDFTx VanDerWaalsD3_data.h (Grimme et al. 2010/2011 & benchmark fits).
@cache
def _get_xc_table(damping: Literal["bj", "zero"]) -> dict[str, D3.XCParams]:
    """Return cached XC-dependent DFT-D3 parameter table for `damping` mode."""
    if damping == "bj":
        raw: dict[str, tuple[float, float, float, float]] = {
            "pbe": (1.0, 0.7875, 0.4289, 4.4407),
            "pbesol": (1.0, 2.9491, 0.4466, 6.1742),
            "rpbe": (1.0, 0.8318, 0.1820, 4.0094),
            "ssb": (1.0, -0.1744, -0.0952, 5.2170),
            "bop": (1.0, 3.2950, 0.4870, 3.5043),
            "b97_d": (1.0, 2.2609, 0.5545, 3.2297),
            "xlyp": (1.0, 1.5669, 0.0809, 5.3166),
            "hcth_407": (1.0, 0.6490, 0.0000, 4.8162),
            "pw91": (1.0, 1.9598, 0.6319, 4.5718),
            "tpss": (1.0, 1.9435, 0.4535, 4.4752),
            "r2scan": (1.0, 0.78981345, 0.49484001, 5.73083694),
            "rscan": (1.0, 1.08859014, 0.47023427, 5.73408312),
            "revtpss": (1.0, 1.4023, 0.4426, 4.4723),
            "thcth": (1.0, 1.2626, 0.0000, 5.6162),
            "scan": (1.0, 0.0000, 0.5380, 5.4200),
            "pbe0": (1.0, 1.2177, 0.4145, 4.8593),
            "pbe38": (1.0, 1.4623, 0.3995, 5.1405),
            "hse06": (1.0, 2.3100, 0.3830, 5.6850),
            "b3pw91": (1.0, 2.8524, 0.4312, 4.4693),
            "b3lyp": (1.0, 1.9889, 0.3981, 4.4211),
            "cam_b3lyp": (1.0, 2.0674, 0.3708, 5.4743),
            "pw6b95": (1.0, 0.7257, 0.2076, 6.3750),
            "tpss0": (1.0, 1.2576, 0.3768, 4.5865),
            "tpssh": (1.0, 2.2382, 0.4529, 4.6550),
            "pwb6k": (1.0, 0.9383, 0.1805, 7.7627),
            "mpw1b95": (1.0, 1.0508, 0.1955, 6.4177),
            "mpwb1k": (1.0, 0.9499, 0.1474, 6.6223),
            "bmk": (1.0, 2.0860, 0.1940, 5.9197),
            "lc_wpbe": (1.0, 1.8541, 0.3919, 5.0897),
            "hf": (1.0, 0.9171, 0.3385, 2.8830),
            "hse03": (1.0, 1.1243, 0.0000, 6.8889),
            "b3p86": (1.0, 3.3211, 0.4601, 4.9294),
            "b1lyp": (1.0, 2.1167, 0.1986, 5.3875),
            "mpw1pw91": (1.0, 1.8744, 0.3342, 4.9819),
            "mpw1kcis": (1.0, 1.0893, 0.0576, 5.5314),
            "mpwkcis1k": (1.0, 1.2875, 0.0855, 5.8961),
            "pbe1kcis": (1.0, 0.7688, 0.0000, 6.2794),
            "x3lyp": (1.0, 1.5744, 0.2022, 5.4184),
            "o3lyp": (1.0, 1.8171, 0.0963, 5.9940),
            "b97_1": (1.0, 0.4814, 0.0000, 6.2279),
            "b97_2": (1.0, 0.9448, 0.0000, 5.4603),
            "b98": (1.0, 0.7086, 0.0000, 6.0672),
            "bhlyp": (1.0, 1.0354, 0.2793, 4.9615),
            "tpss1kcis": (1.0, 1.0542, 0.0000, 6.0201),
            "revtpssh": (1.0, 1.4076, 0.2660, 5.3761),
            "m11": (1.0, 2.8112, 0.0000, 10.1389),
            "n12sx": (1.0, 2.4900, 0.3283, 5.7898),
            "mn12sx": (1.0, 1.1674, 0.0983, 8.0259),
            "mn12_l": (1.0, 2.2674, 0.0000, 9.1494),
            "mn15": (1.0, 0.7862, 2.0971, 7.5923),
            "b1b95": (1.0, 1.4507, 0.2092, 5.5545),
        }
    else:
        raw = {
            "lda": (1.0, -1.957, 0.999, 0.697),
            "pbe": (1.0, 0.722, 1.217, 1.0),
            "pbesol": (1.0, 0.612, 1.345, 1.0),
            "rpbe": (1.0, 0.514, 0.872, 1.0),
            "ssb": (1.0, 0.663, 1.215, 1.0),
            "hcth_120": (1.0, 1.206, 1.221, 1.0),
            "tpss": (1.0, 1.105, 1.166, 1.0),
            "hf": (1.0, 1.746, 1.158, 1.0),
            "pbe0": (1.0, 0.928, 1.287, 1.0),
            "pbe38": (1.0, 0.998, 1.333, 1.0),
            "hse06": (1.0, 0.109, 1.129, 1.0),
            "b3pw91": (1.0, 1.775, 1.176, 1.0),
            "b3lyp": (1.0, 1.703, 1.261, 1.0),
            "pw6b95": (1.0, 0.862, 1.532, 1.0),
            "tpss0": (1.0, 1.242, 1.252, 1.0),
            "tpssh": (1.0, 1.219, 1.223, 1.0),
            "pwb6k": (1.0, 0.550, 1.660, 1.0),
            "mpw1b95": (1.0, 1.118, 1.605, 1.0),
            "mpwb1k": (1.0, 1.061, 1.671, 1.0),
            "bmk": (1.0, 2.168, 1.931, 1.0),
            "cam_b3lyp": (1.0, 1.217, 1.378, 1.0),
            "lc_wpbe": (1.0, 1.279, 1.355, 1.0),
            "m05": (1.0, 0.595, 1.373, 1.0),
            "m05_2x": (1.0, 0.000, 1.417, 1.0),
            "m06_l": (1.0, 0.000, 1.581, 1.0),
            "m06": (1.0, 0.000, 1.325, 1.0),
            "m06_2x": (1.0, 0.000, 1.619, 1.0),
            "m06_hf": (1.0, 0.000, 1.446, 1.0),
        }
    return {name: D3.XCParams(*vals) for name, vals in raw.items()}
