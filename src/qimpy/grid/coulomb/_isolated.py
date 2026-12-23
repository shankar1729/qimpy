from __future__ import annotations
from collections.abc import Sequence
import math

import numpy as np
import torch

from qimpy import log, rc
from qimpy.math import special
from qimpy.lattice import Lattice, WignerSeitz
from qimpy.grid import Grid, FieldC, FieldR
from ._cached import KernelCached


class KernelIsolated(KernelCached):
    """Coulomb interactions with Wigner-Seitz truncation on k-mesh supercell."""

    k_size: tuple[int, int, int]
    _ws_super: WignerSeitz
    _r_in_super: float
    _sigma_opt: float

    def __init__(self, grid: Grid, *, k_size: Sequence[int] = (1, 1, 1)) -> None:
        self.k_size = (int(k_size[0]), int(k_size[1]), int(k_size[2]))
        super().__init__(grid)
        self._sync_cache()
        log.info(
            f"Constructing isolated kernel with range separation width {self._sigma_opt:.6}"
        )

    def _on_lattice_update(self) -> None:
        lattice = self.grid.lattice
        if self.k_size == (1, 1, 1):
            ws_super = lattice.wigner_seitz_cell
        else:
            k_scale = torch.tensor(self.k_size, dtype=torch.double, device=rc.device)
            ws_super = WignerSeitz((lattice.Rbasis * k_scale).detach())
        grid_shape_t = torch.tensor(self.grid.shape, device=rc.device)
        Gnyq = np.pi * (grid_shape_t / lattice.Rbasis.norm(dim=0)).min().item()
        r_in_super = ws_super.in_radius()
        self._ws_super = ws_super
        self._r_in_super = r_in_super
        self._sigma_opt = float(np.sqrt(r_in_super / Gnyq))

    def _compute(
        self,
        *,
        is_complex: bool,
        dk_tensor: torch.Tensor | None,
        omega: float,
        need_stress: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert is_complex or (dk_tensor is None)
        grid = self.grid
        lattice = grid.lattice
        Rbasis = lattice.Rbasis
        volume = lattice.volume

        sigma = self._sigma_opt
        eta = np.sqrt(0.5) / sigma
        skip_real = bool(omega and (omega >= eta) and (omega * self._r_in_super > 6.5))
        if skip_real:
            eta = omega
            sigma = np.sqrt(0.5) / omega

        kernel_real_tilde: torch.Tensor | None = None
        stress_tilde: torch.Tensor | None = None
        if not skip_real:
            FieldSpace = FieldC if is_complex else FieldR
            dtype_r = torch.cdouble if (dk_tensor is not None) else torch.double
            grid_shape_t = torch.tensor(
                grid.shape, dtype=torch.double, device=rc.device
            )
            x_unit = (grid.get_mesh("R") / grid_shape_t).reshape(-1, 3)
            n_unit = x_unit.shape[0]
            m_axes = [
                torch.arange(nk, dtype=torch.double, device=rc.device)
                for nk in self.k_size
            ]
            m_all = torch.stack(torch.meshgrid(*m_axes, indexing="ij"), dim=-1).reshape(
                -1, 3
            )
            q_cart = (dk_tensor @ lattice.Gbasis.T) if (dk_tensor is not None) else None

            k_unit = torch.zeros(n_unit, dtype=dtype_r, device=rc.device)
            s_unit = (
                torch.zeros((n_unit, 3, 3), dtype=dtype_r, device=rc.device)
                if need_stress
                else None
            )
            chunk_m = max(1, 2_000_000 // max(1, n_unit))
            for i_start in range(0, m_all.shape[0], chunk_m):
                m_chunk = m_all[i_start : i_start + chunk_m]
                r_shifted = (x_unit[:, None, :] + m_chunk[None, :, :]) @ Rbasis.T
                r_ws, bdy_idx, r_bdy, w_bdy = self._ws_super.wrap_symmetrized(r_shifted)
                r = r_ws.norm(dim=-1)
                val = eta * special.erf_by_x(eta * r)
                if omega:
                    val = val - omega * special.erf_by_x(omega * r)
                val *= volume
                if q_cart is not None:
                    phase = torch.exp((-1j) * (r_ws @ q_cart))
                    term = val * phase
                else:
                    phase = None
                    term = val

                if (bdy_idx is not None) and (q_cart is not None):
                    assert (r_bdy is not None) and (w_bdy is not None)
                    phase_b = torch.exp((-1j) * (r_bdy @ q_cart))
                    val_b = val.reshape(-1)[bdy_idx]
                    term_flat = term.reshape(-1).clone()
                    term_flat[bdy_idx] = val_b * (w_bdy * phase_b).sum(dim=-1)
                    term = term_flat.view_as(term)
                else:
                    phase_b = None
                k_unit += term.sum(dim=-1)

                if need_stress:
                    assert s_unit is not None
                    prime = (eta**3) * special.erf_by_x_prime_by_x(eta * r)
                    if omega:
                        prime = prime - (omega**3) * special.erf_by_x_prime_by_x(
                            omega * r
                        )
                    prime *= volume
                    s_term = torch.einsum("..., ...a, ...b -> ...ab", prime, r_ws, r_ws)
                    if phase is not None:
                        s_term = s_term * phase[..., None, None]
                    if bdy_idx is not None:
                        assert (r_bdy is not None) and (w_bdy is not None)
                        w_p = (w_bdy * phase_b) if (phase_b is not None) else w_bdy
                        prime_b = prime.reshape(-1)[bdy_idx]
                        r_bdy_w = r_bdy.to(w_p.dtype)
                        rr_b = prime_b[:, None, None] * torch.einsum(
                            "ns, nsa, nsb -> nab", w_p, r_bdy_w, r_bdy_w
                        )
                        s_flat = s_term.reshape(-1, 3, 3).clone()
                        s_flat[bdy_idx] = rr_b
                        s_term = s_flat.view_as(s_term)
                    s_unit += s_term.sum(dim=1)

            k_data = k_unit.view(grid.shapeR_mine)
            if is_complex and (not k_data.is_complex()):
                k_data = k_data.to(torch.cdouble)
            kernel_real_tilde = (~FieldSpace(grid, data=k_data)).data.real
            if need_stress:
                assert s_unit is not None
                s_data = s_unit.view(*grid.shapeR_mine, 3, 3).movedim((-2, -1), (0, 1))
                if is_complex and (not s_data.is_complex()):
                    s_data = s_data.to(torch.cdouble)
                stress_tilde = (~FieldSpace(grid, data=s_data)).data.real
                stress_tilde.diagonal(dim1=0, dim2=1).add_(kernel_real_tilde[..., None])

        # Reciprocal space part:
        q_vec = self._get_q_vectors(dk_tensor, is_complex)
        minus_sigmaG_sq = (-0.5 * sigma**2) * q_vec.square().sum(dim=-1)
        kernel_recip = (2 * np.pi * sigma**2) * special.expm1_by_x(minus_sigmaG_sq)
        kernel = (
            (kernel_real_tilde + kernel_recip)
            if (kernel_real_tilde is not None)
            else kernel_recip
        )
        if not need_stress:
            return kernel, None
        prime_recip = (2 * np.pi * sigma**4) * special.expm1_by_x_prime(minus_sigmaG_sq)
        stress_recip = torch.einsum(
            "..., ...a, ...b -> ab...", prime_recip, q_vec, q_vec
        )
        stress_kernel = (
            (stress_tilde + stress_recip)
            if (stress_tilde is not None)
            else stress_recip
        )
        return kernel, stress_kernel


class KernelSpherical(KernelCached):
    """Coulomb interactions with spherical truncation."""

    k_size: tuple[int, int, int]
    match_volume: bool  #: Whether default radius matches supercell volume
    _radius_override: float  #: Explicit radius if non-zero

    def __init__(
        self,
        grid: Grid,
        radius: float = 0.0,
        *,
        k_size: Sequence[int] = (1, 1, 1),
        match_volume: bool = False,
    ) -> None:
        """Initialize truncated spherical Coulomb kernel."""
        super().__init__(grid)
        self.k_size = (int(k_size[0]), int(k_size[1]), int(k_size[2]))
        self._radius_override = float(radius)
        self.match_volume = match_volume

        if self._radius_override and (not match_volume):
            Rc_max = grid.lattice.wigner_seitz_cell.in_radius()
            if not (0.0 < self._radius_override <= Rc_max):
                raise ValueError(
                    f"Spherical truncation radius {self._radius_override:g} must be in "
                    f"(0, {Rc_max:g}] bohrs (Wigner-Seitz cell in-radius)."
                )
            method = "specified"
        elif match_volume:
            method = "from supercell volume"
        else:
            method = "from Wigner-Seitz cell"
        log.info(f"Spherical truncated kernel with radius {self.radius:.5} ({method})")

    @property
    def radius(self) -> float:
        """Effective spherical truncation radius for current lattice."""
        if self._radius_override:
            return self._radius_override
        lattice = self.grid.lattice
        if self.match_volume:
            supercell_volume = lattice.volume * math.prod(self.k_size)
            return (3.0 * supercell_volume / (4.0 * np.pi)) ** (1.0 / 3)
        return lattice.wigner_seitz_cell.in_radius()

    def _compute(
        self,
        *,
        is_complex: bool,
        dk_tensor: torch.Tensor | None,
        omega: float,
        need_stress: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if omega:
            raise NotImplementedError(
                "Screened spherical-truncated exchange kernel is not implemented; "
                "use 'wigner-seitz-truncated' instead."
            )
        radius = self.radius
        q_vec = self._get_q_vectors(dk_tensor, is_complex)
        q = q_vec.norm(dim=-1)
        if not need_stress:
            j0 = special.jl_by_xl(0, 0.5 * radius * q)[0]
            return (2 * np.pi * (radius**2)) * j0.square(), None

        # Corresponding stress kernel:
        j0, j1_by_x = special.jl_by_xl(1, 0.5 * radius * q)
        kernel = (2 * np.pi * (radius**2)) * j0.square()
        stress_prefac = (np.pi * (radius**4)) * j0 * j1_by_x
        stress_kernel = torch.einsum(
            "..., ...a, ...b -> ab...", stress_prefac, q_vec, q_vec
        )
        if self.match_volume:
            # Extra stress contribution due to change of radius with cell:
            j0_full = special.jl_by_xl(0, radius * q)[0]
            stress_kernel.diagonal(dim1=0, dim2=1).add_(
                ((4.0 * np.pi / 3.0) * (radius**2)) * j0_full[..., None]
            )
        return kernel, stress_kernel


class EwaldIsolated:
    """Coulomb interactions between point charges with no periodicity."""

    lattice: Lattice  #: Lattice associated with point charges

    def __init__(self, lattice: Lattice) -> None:
        self.lattice = lattice

    def __call__(self, positions: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        if (not len(positions)) or (not Z.any()):
            return torch.tensor(0.0, dtype=Z.dtype, device=Z.device)
        lattice = self.lattice
        Rbasis = lattice.Rbasis
        ws = lattice.wigner_seitz_cell
        r_pos = ws.wrap((positions.detach() - lattice.center) @ Rbasis.T)
        r_vec = r_pos[:, None, :] - r_pos[None, :, :]  # Cartesian pair separations
        if ws.boundary_distance(r_vec).max().item() >= 0.0:
            raise ValueError("Inter-atomic separation exceeds Wigner-Seitz cell.")
        r = r_vec.norm(dim=-1)
        r_inv = torch.where(r == 0, 0, 1 / r)
        ZZ_by_r = Z[:, None] * r_inv * Z
        E = 0.5 * ZZ_by_r.sum()

        # Optional derivatives:
        ZZ_by_r3 = ZZ_by_r * r_inv.square()
        if positions.requires_grad:
            positions.grad += -torch.einsum("ij, ija -> ia", ZZ_by_r3, r_vec @ Rbasis)
        if lattice.requires_grad:
            stress = 0.5 * torch.einsum("ij, ija, ijb -> ab", ZZ_by_r3, r_vec, r_vec)
            lattice.grad -= stress
        return E
