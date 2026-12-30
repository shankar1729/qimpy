"""Soft-sphere atomic-radii continuum solvation cavity variant."""

from __future__ import annotations
from collections.abc import Mapping, Sequence
from functools import cache
import json
import math
from typing import NamedTuple

import numpy as np
import torch
import torch.distributed as dist

import qimpy
from qimpy import Energy, TreeNode, log, rc
from qimpy.grid import FieldR, Grid
from qimpy.io import CheckpointPath, InvalidInputException, Unit
from qimpy.io._unit import UnitOrFloat
from qimpy.lattice import Lattice
from .._cavity import CavityFields
from .._nonlocal import fluid_ion_positions
from .._solvent_properties import set_component_properties
from ._isodensity import surface_cavitation


class SoftSphere(TreeNode):
    """Soft-sphere continuum solvation cavity from atomic radii, as defined in:

        G. Fisicaro, L. Genovese, O. Andreussi, S. Mandal, N. N. Nair, N. Marzari,
        and S. Goedecker, J. Chem. Theory Comput. 13, 3829 (2017).

    with the nonlinear electrochemical soft-sphere (NESS) parameterization from:

        R. Sundararaman, K. Letchworth-Weaver, and K. A. Schwarz,
        J. Chem. Phys. 148, 144105 (2018) (arXiv:1801.07705).
    """

    sigma: float  #: Transition width of soft atomic spheres [a0]
    cavity_tension: float  #: Effective surface tension for cavitation [Eh/a0^2]
    cavity_scale: float  #: Overall scaling factor applied to atomic radii
    cavity_pressure: float  #: Effective pressure for cavitation volume [Eh/a0^3]
    ion_spacing: float  #: Extra radius offset from dielectric to ionic cavity [a0]
    radii: dict[str, float]  #: Per-species atomic radius overrides [a0]
    zero_nyquist: bool  #: Whether to zero Nyquist frequencies in cavitation terms

    shape: FieldR  #: Dielectric cavity shape function
    _shape_ion: FieldR | None  #: Optional expanded ionic exclusion cavity
    _cache: _ShapeCache | None
    _grad_cache: _SoftSphereGradCache | None

    def __init__(
        self,
        *,
        sigma: float | None = None,
        cavity_tension: float | None = None,
        cavity_scale: float | None = None,
        cavity_pressure: float = 0.0,
        ion_spacing: float = 0.0,
        radii: Mapping[str, UnitOrFloat] | str | None = None,
        zero_nyquist: bool = True,
        solvent: str = "",
        linear: bool = True,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize soft-sphere cavity variant.

        Parameters
        ----------
        sigma
            :yaml:`Smoothing width of soft atomic spheres (in Bohr).`
        cavity_tension
            :yaml:`Effective surface tension for cavitation energy (in Eh/a0^2).`
        cavity_scale
            :yaml:`Multiplicative scale factor on UFF/overridden atomic radii.`
        cavity_pressure
            :yaml:`Effective pressure for cavitation volume energy (in Eh/a0^3).`
        ion_spacing
            :yaml:`Extra radial spacing from dielectric to ionic cavity (in Bohr).`
        radii
            :yaml:`Per-element atomic radius overrides before scaling (map of symbol to radius).`
        zero_nyquist
            :yaml:`Whether to zero Nyquist frequencies in cavitation gradient/divergence.`
        """
        super().__init__()
        set_component_properties(
            solvent,
            self._get_params(linear),
            dict(
                sigma=sigma,
                cavity_tension=cavity_tension,
                cavity_scale=cavity_scale,
            ),
            self,
        )
        self.sigma = float(self.sigma)
        self.cavity_tension = float(self.cavity_tension)
        self.cavity_scale = float(self.cavity_scale)
        self.cavity_pressure = float(cavity_pressure)
        self.ion_spacing = float(ion_spacing)
        self.zero_nyquist = bool(zero_nyquist)

        if self.sigma <= 0.0:
            raise InvalidInputException("SoftSphere `sigma` must be positive.")
        if self.cavity_scale <= 0.0:
            raise InvalidInputException("SoftSphere `cavity_scale` must be positive.")
        if self.ion_spacing < 0.0:
            raise InvalidInputException(
                "SoftSphere `ion_spacing` must be non-negative."
            )

        self.radii = {}
        if isinstance(radii, str):
            radii = json.loads(radii)
        if radii is not None:
            for sym, val in radii.items():
                r_val = float(val)
                if r_val < 0.0:
                    raise InvalidInputException(
                        f"SoftSphere radius for {sym!r} must be non-negative."
                    )
                self.radii[sym] = r_val

        self._shape_ion = None
        self._cache = None
        self._grad_cache = None
        radii_str = f"  radii_overrides: {self.radii}" if self.radii else ""
        mode_str = "Linear" if linear else "NESS"
        log.info(
            f"  Variant: SoftSphere ({mode_str})  sigma: {self.sigma:g} a0"
            f"  cavity_scale: {self.cavity_scale:g}"
            f"  cavity_tension: {self.cavity_tension:g} Eh/a0^2"
            f"  cavity_pressure: {self.cavity_pressure:g} Eh/a0^3"
            f"  ion_spacing: {self.ion_spacing:g} a0"
            f"  zero_nyquist: {self.zero_nyquist}{radii_str}"
        )

    @staticmethod
    @cache
    def _get_params(linear: bool) -> dict[str, "SoftSphere_Params"]:
        dyn_per_cm = 1e-3 * Unit.MAP["N"] / Unit.MAP["m"]
        if linear:
            return {
                "H2O": SoftSphere_Params(
                    sigma=0.5, cavity_tension=9.67e-6, cavity_scale=1.11
                ),
                "Ethanol": SoftSphere_Params(
                    sigma=0.5, cavity_tension=-4.0 * dyn_per_cm, cavity_scale=1.22
                ),
            }
        return {
            "H2O": SoftSphere_Params(
                sigma=0.5, cavity_tension=1.02e-5, cavity_scale=1.00
            ),
            "Ethanol": SoftSphere_Params(
                sigma=0.5, cavity_tension=-4.0 * dyn_per_cm, cavity_scale=1.22
            ),
        }

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["sigma"] = self.sigma
        attrs["cavity_tension"] = self.cavity_tension
        attrs["cavity_scale"] = self.cavity_scale
        attrs["cavity_pressure"] = self.cavity_pressure
        attrs["ion_spacing"] = self.ion_spacing
        attrs["zero_nyquist"] = self.zero_nyquist
        if self.radii:
            attrs["radii"] = json.dumps(self.radii)

    @property
    def shape_ion(self) -> FieldR:
        """Cavity shape seen by ionic screening (`shape` if `ion_spacing == 0`)."""
        return self.shape if (self._shape_ion is None) else self._shape_ion

    def _get_atomic_radii(self, ions: qimpy.dft.ions.Ions) -> torch.Tensor:
        """Return scaled per-atom dielectric radii `(n_ions,)` on `rc.device`."""
        radii = torch.empty(ions.n_ions, dtype=torch.double, device=rc.device)
        for sym, ps, sl in zip(ions.symbols, ions.pseudopotentials, ions.slices):
            r0 = (
                self.radii[sym]
                if (sym in self.radii)
                else _get_uff_radius(ps.atomic_number)
            )
            radii[sl] = self.cavity_scale * r0
        return radii

    def update_shape(self, fields: CavityFields) -> None:
        """Update soft-sphere dielectric (and optional ionic) cavity shapes."""
        grid = fields.n.grid
        ions = fields.ions
        embedder = fields.embedder
        if (ions is None) or (not ions.n_ions):
            self.shape = FieldR(
                grid,
                data=torch.ones(grid.shapeR_mine, dtype=torch.double, device=rc.device),
            )
            self._shape_ion = None
            self._cache = None
            self._grad_cache = None
            return

        pos_fluid, inv_dim_scale = fluid_ion_positions(ions, grid, embedder)
        radii = self._get_atomic_radii(ions)
        Rbasis_det = grid.lattice.Rbasis.detach()
        periodic = tuple(bool(p) for p in grid.lattice.periodic)

        # Reuse cached cavities across electronic SCF steps when geometry is unchanged:
        if self._cache is not None:
            c = self._cache
            if (
                (c.grid is grid)
                and (c.periodic == periodic)
                and torch.equal(c.pos_fluid, pos_fluid)
                and torch.equal(c.radii, radii)
                and torch.equal(c.Rbasis, Rbasis_det)
            ):
                self.shape.requires_grad_(False, clear=True)
                if self._shape_ion is not None:
                    self._shape_ion.requires_grad_(False, clear=True)
                return

        radii_ion = (radii + self.ion_spacing) if (self.ion_spacing > 0.0) else None
        r_max = float((radii_ion if (radii_ion is not None) else radii).max().item())
        reps = _get_lattice_reps(grid.lattice, r_max + 6.0 * self.sigma)
        self.shape = _compute_soft_sphere_shape(
            grid, pos_fluid, reps, radii, self.sigma
        )
        self._shape_ion = (
            _compute_soft_sphere_shape(grid, pos_fluid, reps, radii_ion, self.sigma)
            if (radii_ion is not None)
            else None
        )
        self._cache = _ShapeCache(
            grid=grid,
            pos_fluid=pos_fluid.clone(),
            radii=radii.clone(),
            Rbasis=Rbasis_det.clone(),
            periodic=periodic,
        )
        self._grad_cache = _SoftSphereGradCache(
            grid=grid,
            pos_fluid=pos_fluid,
            inv_dim_scale=inv_dim_scale,
            reps=reps,
            radii=radii,
            radii_ion=radii_ion,
        )

    def update_energy(self, energy: Energy, fields: CavityFields) -> None:
        """Surface-tension and pressure cavitation energies and shape gradients."""
        surface_cavitation(
            self.shape,
            cavity_tension=self.cavity_tension,
            energy=energy,
            zero_nyquist=self.zero_nyquist,
            cavity_pressure=self.cavity_pressure,
            lattice_grad=fields.lattice_grad,
        )

    def propagate_shape_grad(self, fields: CavityFields) -> None:
        """Propagate dielectric and ionic cavity gradients to `ions.positions.grad` and `lattice_grad`."""
        ions = fields.ions
        need_forces = (ions is not None) and ions.positions.requires_grad
        need_stress = fields.lattice_grad is not None
        if (
            (ions is None)
            or (not (need_forces or need_stress))
            or (self._grad_cache is None)
        ):
            return
        gc = self._grad_cache

        pos_grad = torch.zeros_like(gc.pos_fluid) if need_forces else None
        local_lattice_grad = (
            torch.zeros((3, 3), dtype=torch.double, device=rc.device)
            if need_stress
            else None
        )
        if self.shape.requires_grad and (self.shape.grad is not None):
            _accumulate_soft_sphere_grad(
                pos_grad,
                local_lattice_grad,
                gc.grid,
                gc.pos_fluid,
                gc.reps,
                gc.radii,
                self.sigma,
                self.shape,
                self.shape.grad,
            )
        if (
            (self._shape_ion is not None)
            and (gc.radii_ion is not None)
            and self._shape_ion.requires_grad
            and (self._shape_ion.grad is not None)
        ):
            _accumulate_soft_sphere_grad(
                pos_grad,
                local_lattice_grad,
                gc.grid,
                gc.pos_fluid,
                gc.reps,
                gc.radii_ion,
                self.sigma,
                self._shape_ion,
                self._shape_ion.grad,
            )

        if pos_grad is not None:
            assert ions.positions.grad is not None
            if (gc.grid.group is not None) and (gc.grid.group.size() > 1):
                dist.all_reduce(pos_grad, group=gc.grid.group)
            if gc.inv_dim_scale is not None:
                pos_grad *= gc.inv_dim_scale
            ions.positions.grad += pos_grad
        if local_lattice_grad is not None:
            assert fields.lattice_grad is not None
            if (gc.grid.group is not None) and (gc.grid.group.size() > 1):
                dist.all_reduce(local_lattice_grad, group=gc.grid.group)
            fields.lattice_grad += local_lattice_grad


# --- Periodic lattice image selection and vectorized soft-sphere kernels ---


def _get_lattice_reps(lattice: Lattice, r_margin: float) -> torch.Tensor:
    """Return periodic lattice translation vectors covering `r_margin` around Wigner-Seitz cell."""
    Rbasis = lattice.Rbasis.detach()
    Gbasis = lattice.Gbasis.detach()
    periodic = tuple(bool(p) for p in lattice.periodic)
    corner_1d = [
        (
            torch.tensor([-0.5, 0.0, 0.5], dtype=torch.double, device=rc.device)
            if p
            else torch.zeros(1, dtype=torch.double, device=rc.device)
        )
        for p in periodic
    ]
    corners = torch.stack(torch.meshgrid(*corner_1d, indexing="ij")).reshape(-1, 3)
    circum_R = float((corners @ Rbasis.T).norm(dim=-1).max().item())
    r_cut = circum_R + r_margin

    G_norm = Gbasis.norm(dim=0) / (2.0 * np.pi)
    n_cut = [
        int(math.ceil(r_cut * float(G_norm[d].item()))) if periodic[d] else 0
        for d in range(3)
    ]
    rep_1d = [
        torch.arange(-n, n + 1, dtype=torch.double, device=rc.device) for n in n_cut
    ]
    reps = torch.stack(torch.meshgrid(*rep_1d, indexing="ij")).reshape(-1, 3)
    keep = (reps @ Rbasis.T).norm(dim=-1) <= r_cut
    return reps[keep]


def _get_grid_coords(grid: Grid) -> torch.Tensor:
    """Return local fractional real-space coordinates of shape `(N_pts_mine, 3)`."""
    shape_t = torch.tensor(grid.shape, dtype=torch.double, device=rc.device)
    return grid.get_mesh("R", mine=True).reshape(-1, 3).to(torch.double) / shape_t


def _chunk_sizes(n_atoms: int, n_reps: int, n_pts: int) -> tuple[int, int]:
    """Choose bounded-memory `(atom_blk, pt_blk)` chunk sizes."""
    atom_blk = max(1, min(n_atoms, 256 // max(1, n_reps)))
    pt_blk = max(1, min(n_pts, 2_000_000 // max(1, atom_blk * n_reps)))
    return atom_blk, pt_blk


def _compute_soft_sphere_shape(
    grid: Grid,
    pos_fluid: torch.Tensor,
    reps: torch.Tensor,
    radii: torch.Tensor,
    sigma: float,
) -> FieldR:
    """Evaluate product of `0.5 * erfc((R_i - r) / sigma)` over atoms and periodic images."""
    x_grid = _get_grid_coords(grid)
    n_pts = x_grid.shape[0]
    n_atoms = pos_fluid.shape[0]
    n_reps = reps.shape[0]
    RbasisT = grid.lattice.Rbasis.detach().T
    sigma_inv = 1.0 / sigma

    shape_flat = torch.ones(n_pts, dtype=torch.double, device=rc.device)
    atom_blk, pt_blk = _chunk_sizes(n_atoms, n_reps, n_pts)
    for a0 in range(0, n_atoms, atom_blk):
        a1 = min(a0 + atom_blk, n_atoms)
        pos_blk = pos_fluid[a0:a1]
        rad_blk = radii[a0:a1, None, None]
        for p0 in range(0, n_pts, pt_blk):
            p1 = min(p0 + pt_blk, n_pts)
            dx0 = pos_blk[:, None, :] - x_grid[None, p0:p1, :]
            dx0 -= torch.floor(0.5 + dx0)
            dx = dx0[:, None, :, :] + reps[None, :, None, :]
            dr = (dx @ RbasisT).norm(dim=-1)
            shape_flat[p0:p1] *= (
                (0.5 * torch.erfc(sigma_inv * (rad_blk - dr))).flatten(0, 1).prod(dim=0)
            )
    return FieldR(grid, data=shape_flat.view(grid.shapeR_mine))


def _accumulate_soft_sphere_grad(
    pos_grad: torch.Tensor | None,
    lattice_grad: torch.Tensor | None,
    grid: Grid,
    pos_fluid: torch.Tensor,
    reps: torch.Tensor,
    radii: torch.Tensor,
    sigma: float,
    shape: FieldR,
    shape_grad: FieldR,
) -> None:
    """Accumulate local-rank gradients wrt `pos_fluid` and `lattice_grad` from `shape_grad`."""
    x_grid = _get_grid_coords(grid)
    shape_flat = shape.data.reshape(-1)
    s_grad_flat = shape_grad.data.reshape(-1)
    active_idx = torch.where((shape_flat > 1e-14) & (s_grad_flat != 0.0))[0]
    n_act = active_idx.shape[0]
    if not n_act:
        return

    n_atoms = pos_fluid.shape[0]
    n_reps = reps.shape[0]
    Rbasis = grid.lattice.Rbasis.detach()
    RbasisT = Rbasis.T
    sigma_inv = 1.0 / sigma
    prefac = sigma_inv / math.sqrt(math.pi)
    dV = grid.dV

    atom_blk, pt_blk = _chunk_sizes(n_atoms, n_reps, n_act)
    for a0 in range(0, n_atoms, atom_blk):
        a1 = min(a0 + atom_blk, n_atoms)
        pos_blk = pos_fluid[a0:a1]
        rad_blk = radii[a0:a1, None, None]
        for p0 in range(0, n_act, pt_blk):
            p1 = min(p0 + pt_blk, n_act)
            idx_blk = active_idx[p0:p1]
            dx0 = pos_blk[:, None, :] - x_grid[None, idx_blk, :]
            dx0 -= torch.floor(0.5 + dx0)
            dx = dx0[:, None, :, :] + reps[None, :, None, :]
            r_vec = dx @ RbasisT
            dr = r_vec.norm(dim=-1)
            comb = sigma_inv * (rad_blk - dr)
            f = 0.5 * torch.erfc(comb)
            df_ddr = prefac * torch.exp(-comb * comb)
            valid = dr > 1e-14
            denom = torch.where(valid, f * dr, 1.0)
            weight = (dV * s_grad_flat[idx_blk] * shape_flat[idx_blk])[None, None, :]
            coeff = torch.where(valid, weight * df_ddr / denom, 0.0)
            if pos_grad is not None:
                grad_cart = torch.einsum("arp, arpc -> ac", coeff, r_vec)
                pos_grad[a0:a1] += grad_cart @ Rbasis
            if lattice_grad is not None:
                lattice_grad += torch.einsum(
                    "arp, arpc, arpd -> cd", coeff, r_vec, r_vec
                )


# --- Solvation parameters and UFF atomic radii (Z = 1..103) ---


class SoftSphere_Params(NamedTuple):
    """Default solvent parameters for `SoftSphere`."""

    sigma: float  #: Sphere transition width [a0]
    cavity_tension: float  #: Surface tension for cavitation [Eh/a0^2]
    cavity_scale: float  #: Multiplicative factor on atomic radii


def _get_uff_radius(atomic_number: int) -> float:
    """Return UFF van der Waals radius [a0] (with Bondi N override), matching JDFTx."""
    # UFF diameters [Angstrom] for Z = 1..103 (Z=7 N overridden to Bondi vdW 3.100):
    uff_dia_angst = (
        2.886,
        2.362,
        2.451,
        2.745,
        4.083,
        3.851,
        3.100,
        3.500,
        3.364,
        3.243,  # 1..10
        2.983,
        3.021,
        4.499,
        4.295,
        4.147,
        4.035,
        3.947,
        3.868,
        3.812,
        3.399,  # 11..20
        3.295,
        3.175,
        3.144,
        3.023,
        2.961,
        2.912,
        2.872,
        2.834,
        3.495,
        2.763,  # 21..30
        4.383,
        4.280,
        4.230,
        4.205,
        4.189,
        4.141,
        4.114,
        3.641,
        3.345,
        3.124,  # 31..40
        3.165,
        3.052,
        2.998,
        2.963,
        2.929,
        2.899,
        3.148,
        2.848,
        4.463,
        4.392,  # 41..50
        4.420,
        4.470,
        4.500,
        4.404,
        4.517,
        3.703,
        3.522,
        3.556,
        3.606,
        3.575,  # 51..60
        3.547,
        3.520,
        3.493,
        3.368,
        3.451,
        3.428,
        3.409,
        3.391,
        3.374,
        3.355,  # 61..70
        3.640,
        3.141,
        3.170,
        3.069,
        2.954,
        3.120,
        2.840,
        2.754,
        3.293,
        2.705,  # 71..80
        4.347,
        4.297,
        4.370,
        4.709,
        4.750,
        4.765,
        4.900,
        3.677,
        3.478,
        3.396,  # 81..90
        3.424,
        3.395,
        3.424,
        3.424,
        3.381,
        3.326,
        3.339,
        3.313,
        3.299,
        3.286,  # 91..100
        3.274,
        3.248,
        3.236,  # 101..103
    )
    if not (1 <= atomic_number <= len(uff_dia_angst)):
        raise InvalidInputException(
            f"SoftSphere UFF radius unavailable for atomic number {atomic_number}."
        )
    return 0.5 * uff_dia_angst[atomic_number - 1] * Unit.MAP["Angstrom"]


class _ShapeCache(NamedTuple):
    """Cached geometry state for skipping redundant soft-sphere cavity builds."""

    grid: Grid
    pos_fluid: torch.Tensor
    radii: torch.Tensor
    Rbasis: torch.Tensor
    periodic: tuple[bool, bool, bool]


class _SoftSphereGradCache(NamedTuple):
    """Cached geometry intermediates for soft-sphere force/stress backpropagation."""

    grid: Grid
    pos_fluid: torch.Tensor
    inv_dim_scale: torch.Tensor | None
    reps: torch.Tensor
    radii: torch.Tensor
    radii_ion: torch.Tensor | None
