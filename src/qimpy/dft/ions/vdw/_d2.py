"""DFT-D2 (Grimme) dispersion corrections and shared D2 utilities."""

from __future__ import annotations
from collections.abc import Mapping, Sequence
from functools import cache
import json
from typing import NamedTuple

import torch
import torch.distributed as dist

from qimpy import TreeNode, dft, log, rc
from qimpy.dft.ions import symbols
from qimpy.io import CheckpointContext, CheckpointPath, InvalidInputException, Unit
from ._pair_mesh import PeriodicPairMesh, accumulate_pair_grad, finish_pair_grad


class D2(TreeNode):
    """Grimme DFT-D2 empirical dispersion correction."""

    class Params(NamedTuple):
        """Atomic DFT-D2 parameters in atomic units."""

        C6: float  #: Dispersion coefficient in Eh * a0^6
        R0: float  #: Atomic vdW radius in a0

    s6: float | None  #: Optional explicit global scaling factor
    r_cut: float  #: Real-space summation cutoff in Bohr
    overrides: dict[str, Params]  #: Per-element `(C6, R0)` overrides in atomic units
    C6_types: torch.Tensor  #: Per-species C6 coefficients (`n_types`)
    R0_types: torch.Tensor  #: Per-species R0 radii (`n_types`)
    _mesh: PeriodicPairMesh  #: Cached periodic pair image generator

    def __init__(
        self,
        *,
        ions: dft.ions.Ions | None = None,
        s6: float | None = None,
        r_cut: float = 200.0,
        overrides: (
            Mapping[str, Mapping[str, float] | Sequence[float] | D2.Params] | str | None
        ) = None,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize DFT-D2 dispersion parameters.

        Parameters
        ----------
        s6
            :yaml:`Global dispersion scaling factor (auto-selected from XC if omitted).`
        r_cut
            :yaml:`Real-space pair summation cutoff radius in Bohr.`
        overrides
            :yaml:`Optional per-element {symbol: {C6: ..., R0: ...}} overrides in atomic units.`
        """
        super().__init__()
        self.s6 = None if s6 is None else float(s6)
        self.r_cut = float(r_cut)
        self.overrides = _parse_overrides(overrides)
        self._mesh = PeriodicPairMesh(self.r_cut)

        c6_list: list[float] = []
        r0_list: list[float] = []
        if ions is not None:
            log.info("\nInitializing DFT-D2 dispersion:")
            for symbol, ps in zip(ions.symbols, ions.pseudopotentials):
                Z = ps.atomic_number
                p = self.get_params(Z, self.overrides, symbol)
                c6_list.append(p.C6)
                r0_list.append(p.R0)
                note = ""
                if symbol in self.overrides:
                    note = " (overridden)"
                elif Z > _MAX_Z_GRIMME:
                    note = " (WARNING: beyond Grimme dataset)"
                log.info(
                    f"  {symbol:>2s}:  C6: {p.C6:8.3f} Eh*a0^6  R0: {p.R0:.3f} a0{note}"
                )

        self.C6_types = torch.tensor(c6_list, dtype=torch.double, device=rc.device)
        self.R0_types = torch.tensor(r0_list, dtype=torch.double, device=rc.device)

    def _save_checkpoint(
        self, cp_path: CheckpointPath, context: CheckpointContext
    ) -> list[str]:
        attrs = cp_path.attrs
        attrs["r_cut"] = self.r_cut
        if self.s6 is not None:
            attrs["s6"] = self.s6
        if self.overrides:
            attrs["overrides"] = json.dumps(
                {sym: [p.C6, p.R0] for sym, p in self.overrides.items()}
            )
        return list(attrs.keys())

    def __call__(self, system: dft.System) -> torch.Tensor:
        """Compute DFT-D2 dispersion energy, accumulating forces and stresses."""
        ions = system.ions
        lattice = system.lattice
        positions = ions.positions
        if not ions.n_ions:
            return torch.tensor(0.0, dtype=torch.double, device=rc.device)

        s6 = self.get_scale_factor(system.electrons.xc._functional_name, self.s6)
        C6_i = self.C6_types[ions.types]
        R0_i = self.R0_types[ions.types]
        C6_ij = (C6_i[:, None] * C6_i[None, :]).sqrt()  # (n_ions, n_ions)
        R0_ij = R0_i[:, None] + R0_i[None, :]  # (n_ions, n_ions)

        need_forces = positions.requires_grad
        need_stress = lattice.requires_grad
        E_mine = torch.zeros((), dtype=torch.double, device=rc.device)
        pos_grad_mine = torch.zeros_like(positions) if need_forces else None
        lat_grad_mine = (
            torch.zeros((3, 3), dtype=torch.double, device=rc.device)
            if need_stress
            else None
        )

        for r_vec, r_sq, valid, Rbasis in self._mesh.iter_chunks(
            system, track_lattice=need_stress
        ):
            r = torch.where(valid, r_sq.sqrt(), 1.0)
            v, dv_dr = self.pair_potential(r, C6_ij[..., None], R0_ij[..., None])
            v = torch.where(valid, v, 0.0)
            E_mine += (-0.5 * s6) * v.sum()

            if need_forces or need_stress:
                E_r_by_r = torch.where(valid, -s6 * dv_dr / r, 0.0)
                accumulate_pair_grad(
                    pos_grad_mine, lat_grad_mine, E_r_by_r, r_vec, Rbasis
                )

        if system.electrons.group.size() > 1:
            dist.all_reduce(E_mine, group=system.electrons.group)
        finish_pair_grad(system, pos_grad_mine, lat_grad_mine)
        return E_mine

    @staticmethod
    def get_params(
        atomic_number: int,
        overrides: Mapping[str, D2.Params] | None = None,
        symbol: str | None = None,
    ) -> D2.Params:
        """Return DFT-D2 `(C6, R0)` parameters in atomic units for `atomic_number`."""
        if atomic_number == -1:  # Unit particle used by fluid dispersion models
            return D2.Params(_SI_TO_C6_AU, 0.0)
        if overrides and symbol and (symbol in overrides):
            return overrides[symbol]
        d2_params_si = _get_d2_params_si()
        if atomic_number not in d2_params_si:
            raise InvalidInputException(
                f"DFT-D2 parameters unavailable for atomic number {atomic_number}"
            )
        c6_si, r0_si = d2_params_si[atomic_number]
        return D2.Params(c6_si * _SI_TO_C6_AU, r0_si * _SI_TO_R0_AU)

    @staticmethod
    def get_scale_factor(functional_name: str, s6: float | None = None) -> float:
        """Return DFT-D2 `s6` scale factor for `functional_name` or explicit `s6`."""
        if s6 is not None:
            return float(s6)
        key = functional_name.lower().replace("-", "_")
        if key in _S6_BY_FUNCTIONAL:
            return _S6_BY_FUNCTIONAL[key]
        raise InvalidInputException(
            f"DFT-D2 scale factor (s6) not known for XC functional '{functional_name}'. "
            "Please specify s6 explicitly."
        )

    @staticmethod
    def pair_potential(
        r: torch.Tensor, C6: torch.Tensor | float, R0: torch.Tensor | float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return unsigned Grimme D2 pair value `v(r) = C6 * f_dmp(r) / r^6` and `dv/dr`.

        Uses JDFTx's short-range plateau for `r / R0 < 0.3000002494598603` when `R0 > 0`.
        """
        R0_t = torch.as_tensor(R0, dtype=r.dtype, device=r.device)
        C6_t = torch.as_tensor(C6, dtype=r.dtype, device=r.device)
        has_damp = R0_t > 0.0
        r_by_R0 = torch.where(has_damp, r / torch.where(has_damp, R0_t, 1.0), 1.0)
        in_plateau = has_damp & (r_by_R0 < _R_BY_R0_CUT)

        # Guard denominator away from zero on plateau points so gradients remain finite:
        r_safe = torch.where(in_plateau | (r == 0.0), 1.0, r)
        inv_r = 1.0 / r_safe
        C6_r6 = C6_t * inv_r.square().pow(3)

        exp_arg = torch.clamp(-_D_DAMP * (r_by_R0 - 1.0), max=50.0)
        exp_term = torch.where(has_damp, torch.exp(exp_arg), 0.0)
        f_dmp = 1.0 / (1.0 + exp_term)
        df_dmp_dr = torch.where(
            has_damp,
            (f_dmp * f_dmp) * exp_term * (_D_DAMP / torch.where(has_damp, R0_t, 1.0)),
            0.0,
        )

        v_std = C6_r6 * f_dmp
        dv_dr_std = C6_r6 * (df_dmp_dr - 6.0 * f_dmp * inv_r)

        R0_safe = torch.where(has_damp, R0_t, 1.0)
        v_plateau = _PLATEAU_PREFAC * C6_t / R0_safe.square().pow(3)
        v = torch.where(in_plateau, v_plateau, v_std)
        dv_dr = torch.where(in_plateau, 0.0, dv_dr_std)
        return v, dv_dr


# --- Internal helpers and tabulated constants ---


def _parse_overrides(
    raw: Mapping[str, Mapping[str, float] | Sequence[float] | D2.Params] | str | None,
) -> dict[str, D2.Params]:
    """Validate and normalize per-element D2 parameter overrides."""
    if raw is None:
        return {}
    if isinstance(raw, str):
        raw = json.loads(raw)
    assert isinstance(raw, Mapping)
    result: dict[str, D2.Params] = {}
    for sym, entry in raw.items():
        if sym not in symbols.ATOMIC_NUMBERS:
            raise InvalidInputException(
                f"Unknown element symbol '{sym}' in DFT-D2 overrides."
            )
        if isinstance(entry, D2.Params):
            c6, r0 = entry.C6, entry.R0
        elif isinstance(entry, Mapping):
            norm = {k.upper(): v for k, v in entry.items()}
            if ("C6" not in norm) or ("R0" not in norm):
                raise InvalidInputException(
                    f"DFT-D2 override for '{sym}' must specify both C6 and R0."
                )
            c6, r0 = float(norm["C6"]), float(norm["R0"])
        elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
            if len(entry) != 2:
                raise InvalidInputException(
                    f"DFT-D2 override for '{sym}' must be [C6, R0]."
                )
            c6, r0 = float(entry[0]), float(entry[1])
        else:
            raise InvalidInputException(
                f"Invalid DFT-D2 override entry for '{sym}': {entry!r}"
            )
        if c6 < 0.0 or r0 < 0.0:
            raise InvalidInputException(
                f"DFT-D2 override parameters for '{sym}' must be non-negative."
            )
        result[sym] = D2.Params(c6, r0)
    return result


@cache
def _get_d2_params_si() -> dict[int, tuple[float, float]]:
    """Return cached elemental `(C6 [J*nm^6/mol], R0 [Angstrom])` table.

    Z = 1..54 from S. Grimme, J. Comput. Chem. 27, 1787 (2006);
    Z = 55..118 extrapolated following JDFTx VanDerWaalsD2.
    """
    return {
        1: (0.14, 1.001),
        2: (0.08, 1.012),
        3: (1.61, 0.825),
        4: (1.61, 1.408),
        5: (3.13, 1.485),
        6: (1.75, 1.452),
        7: (1.23, 1.397),
        8: (0.70, 1.342),
        9: (0.75, 1.287),
        10: (0.63, 1.243),
        11: (5.71, 1.144),
        12: (5.71, 1.364),
        13: (10.79, 1.639),
        14: (9.23, 1.716),
        15: (7.84, 1.705),
        16: (5.57, 1.683),
        17: (5.07, 1.639),
        18: (4.61, 1.595),
        19: (10.80, 1.485),
        20: (10.80, 1.474),
        **{Z: (10.80, 1.562) for Z in range(21, 31)},
        31: (16.99, 1.650),
        32: (17.10, 1.727),
        33: (16.37, 1.760),
        34: (12.64, 1.771),
        35: (12.47, 1.749),
        36: (12.01, 1.727),
        37: (24.67, 1.628),
        38: (24.67, 1.606),
        **{Z: (24.67, 1.639) for Z in range(39, 49)},
        49: (37.32, 1.672),
        50: (38.71, 1.804),
        51: (38.44, 1.881),
        52: (31.74, 1.892),
        53: (31.50, 1.892),
        54: (29.99, 1.881),
        55: (47.0, 1.798),
        56: (47.0, 1.764),
        **{Z: (47.0, 1.76) for Z in range(57, 81)},
        81: (63.7, 1.754),
        82: (50.8, 1.816),
        83: (51.5, 1.881),
        84: (53.4, 1.898),
        85: (56.3, 1.915),
        86: (54.8, 1.907),
        87: (55.0, 1.851),
        88: (55.0, 1.844),
        **{Z: (55.0, 1.75) for Z in range(89, _MAX_Z + 1)},
    }


_SI_TO_C6_AU = Unit.MAP["J"] * (Unit.MAP["nm"] ** 6) / Unit.MAP["mol"]
_SI_TO_R0_AU = Unit.MAP["Angstrom"]
_MAX_Z_GRIMME = 54
_MAX_Z = 118

# Short-range regularization matching JDFTx VanDerWaalsD2:
# g(x) = x^-6 / (1 + exp(-20*(x - 1))) has a minimum at x_cut with g'(x_cut) = 0.
_R_BY_R0_CUT = 0.3000002494598603
_PLATEAU_PREFAC = 0.00114064201325433
_D_DAMP = 20.0

_S6_BY_FUNCTIONAL: dict[str, float] = {
    "gga_pbe": 0.75,
    "gga_xc_pbe": 0.75,
    "mgga_tpss": 1.0,
    "mgga_xc_tpss": 1.0,
    "hyb_gga_xc_b3lyp": 1.05,
}
