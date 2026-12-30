from __future__ import annotations
from collections import OrderedDict
from collections.abc import Sequence
from typing import NamedTuple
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
    _real_cache: _RealData | None
    _m_fft_cache: OrderedDict[tuple[float, tuple[float, float, float]], _MFFTEntry]

    def __init__(
        self,
        grid: Grid,
        *,
        k_size: Sequence[int] = (1, 1, 1),
        verbose: bool = True,
    ) -> None:
        self.k_size = (int(k_size[0]), int(k_size[1]), int(k_size[2]))
        self._real_cache = None
        self._m_fft_cache = OrderedDict()
        super().__init__(grid)
        self._sync_cache()
        if verbose:
            log.info(
                "  Coulomb kernel: 0D Wigner-Seitz isolated"
                f" (range-separation width {self._sigma_opt:.6})"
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
        self._real_cache = None
        self._m_fft_cache.clear()

    def _compute(
        self,
        *,
        is_complex: bool,
        dk_tensor: torch.Tensor | None,
        omega: float,
        need_stress: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert is_complex or (dk_tensor is None)
        sigma = self._sigma_opt
        eta = np.sqrt(0.5) / sigma
        skip_real = bool(omega and (omega >= eta) and (omega * self._r_in_super > 6.5))
        if skip_real:
            eta = omega
            sigma = np.sqrt(0.5) / omega

        # Real-space short-range part:
        kernel_real_tilde: torch.Tensor | None = None
        stress_tilde: torch.Tensor | None = None
        if not skip_real:
            kernel_real_tilde, stress_tilde = self._compute_real(
                is_complex=is_complex,
                dk_tensor=dk_tensor,
                eta=eta,
                omega=omega,
                need_stress=need_stress,
            )

        # Reciprocal-space long-range part:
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

    def _compute_real(
        self,
        *,
        is_complex: bool,
        dk_tensor: torch.Tensor | None,
        eta: float,
        omega: float,
        need_stress: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute real-space kernel (and stress) for any `delta_k`.

        Here `m` in `[0, k_size)` indexes the unit-cell lattice replicas forming the
        `k_size` supercell. Each supercell grid point `(x, m)` wraps under Wigner-Seitz
        truncation to `(x + m_tilde) @ Rbasis.T` with `m_tilde = m - k_size * S` for
        supercell integer shift `S`. Factoring `delta_k = q0 + d_index / k_size + G0`
        separates the sum over `m` into:
        - `exp(-2pi i delta_k . x)` on the unit cell,
        - `exp(-2pi i q0 . m_tilde)` depending only on the fractional remainder `q0`,
        - `exp(-2pi i (d_index / k_size) . m)`, evaluated at all `d_index` together
          by a single FFT over the `m` axes (`m_fft`, shared across the entire k-mesh).
        """
        grid = self.grid
        FieldSpace = FieldC if is_complex else FieldR

        # Factor delta_k = q0 + d_index / k_size (mod G) to share m-FFT across k-mesh:
        d_index, q0_tensor, q0_key = _split_delta_k(dk_tensor, self.k_size)
        m_fft = self._get_m_fft(
            omega=omega,
            eta=eta,
            q0=q0_tensor,
            q0_key=q0_key,
            need_stress=need_stress,
        )

        # Unit-cell real-space phase factor exp(-2pi i delta_k . x):
        if dk_tensor is not None:
            phase_x: torch.Tensor | None = torch.exp(
                (-2j * np.pi) * (_unit_mesh(grid) @ dk_tensor)
            )
        else:
            phase_x = None

        # Evaluate kernel mode and transform unit cell to reciprocal space:
        k_data = _eval_m_fft(m_fft.k_m_fft, d_index, self.k_size)
        k_data = (k_data * phase_x) if (phase_x is not None) else k_data.real
        if is_complex and (not k_data.is_complex()):
            k_data = k_data.to(torch.cdouble)
        kernel_real_tilde = (~FieldSpace(grid, data=k_data)).data.real
        if not need_stress:
            return kernel_real_tilde, None

        # Evaluate packed symmetric stress modes and transform unit cell:
        assert m_fft.s_m_fft is not None
        s_packed = _eval_m_fft(m_fft.s_m_fft, d_index, self.k_size)
        s_packed = (
            (s_packed * phase_x[..., None]) if (phase_x is not None) else s_packed.real
        )
        unpack = torch.tensor(_SYMM_UNPACK, device=rc.device)
        s_data = s_packed.movedim(-1, 0)[unpack]
        if is_complex and (not s_data.is_complex()):
            s_data = s_data.to(torch.cdouble)
        stress_tilde = (~FieldSpace(grid, data=s_data)).data.real
        stress_tilde.diagonal(dim1=0, dim2=1).add_(kernel_real_tilde[..., None])
        return kernel_real_tilde, stress_tilde

    def _get_m_fft(
        self,
        *,
        omega: float,
        eta: float,
        q0: torch.Tensor | None,
        q0_key: tuple[float, float, float],
        need_stress: bool,
    ) -> _MFFTEntry:
        """Return (and cache) `rfftn`/`fftn` over supercell shifts `m` for `(omega, q0)`."""
        key = (omega, q0_key)
        cached = self._m_fft_cache.get(key)
        if (cached is not None) and ((not need_stress) or (cached.s_m_fft is not None)):
            self._m_fft_cache.move_to_end(key)
            return cached

        grid = self.grid
        lattice = grid.lattice
        real_data = self._get_real_data(omega, eta)
        n_unit, n_k = real_data.val.shape
        x_unit = _unit_mesh(grid).reshape(-1, 3)
        chunk_m = max(1, 2_000_000 // max(1, n_unit))
        fft_fn = torch.fft.rfftn if (q0 is None) else torch.fft.fftn

        # Kernel m-FFT (commensurate uses real val directly; incommensurate applies q0 phase):
        if cached is not None:
            k_m_fft = cached.k_m_fft
        elif q0 is None:
            k_m_fft = fft_fn(
                real_data.val.view(*grid.shapeR_mine, *self.k_size), dim=(-3, -2, -1)
            )
        else:
            k_data = torch.empty((n_unit, n_k), dtype=torch.cdouble, device=rc.device)
            for i_start in range(0, n_k, chunk_m):
                i_stop = min(n_k, i_start + chunk_m)
                m_chunk = real_data.m_tilde[:, i_start:i_stop].to(torch.double)
                phase = torch.exp((-2j * np.pi) * (m_chunk @ q0))
                k_data[:, i_start:i_stop] = real_data.val[:, i_start:i_stop] * phase
            if real_data.bdy_x is not None:
                assert real_data.bdy_m is not None
                w_eff = _bdy_phase_weights(real_data, q0)
                val_b = real_data.val[real_data.bdy_x, real_data.bdy_m]
                k_data[real_data.bdy_x, real_data.bdy_m] = val_b * w_eff.sum(dim=-1)
            k_m_fft = fft_fn(
                k_data.view(*grid.shapeR_mine, *self.k_size), dim=(-3, -2, -1)
            )
            del k_data

        # Stress m-FFT (6 packed symmetric components, shared across q0):
        if not need_stress:
            s_m_fft = None if (cached is None) else cached.s_m_fft
        else:
            s_dtype = torch.double if (q0 is None) else torch.cdouble
            s_real = torch.empty((n_unit, 6, n_k), dtype=s_dtype, device=rc.device)
            for i_start in range(0, n_k, chunk_m):
                i_stop = min(n_k, i_start + chunk_m)
                m_chunk = real_data.m_tilde[:, i_start:i_stop].to(torch.double)
                r_ws = (x_unit[:, None, :] + m_chunk) @ lattice.Rbasis.T
                prime = _eval_prime(r_ws.norm(dim=-1), eta, omega, lattice.volume)
                rr = r_ws[..., _SYMM_I] * r_ws[..., _SYMM_J]
                weight = (
                    prime
                    if (q0 is None)
                    else prime * torch.exp((-2j * np.pi) * (m_chunk @ q0))
                )
                s_chunk = weight[..., None] * rr
                s_real[:, :, i_start:i_stop] = s_chunk.movedim(1, 2)
            if real_data.bdy_x is not None:
                assert (real_data.bdy_m is not None) and (
                    real_data.m_tilde_bdy is not None
                )
                r_bdy = (
                    x_unit[real_data.bdy_x][:, None, :]
                    + real_data.m_tilde_bdy.to(torch.double)
                ) @ lattice.Rbasis.T
                rr_bdy = r_bdy[:, :, _SYMM_I] * r_bdy[:, :, _SYMM_J]
                r_b = (
                    x_unit[real_data.bdy_x]
                    + real_data.m_tilde[real_data.bdy_x, real_data.bdy_m].to(
                        torch.double
                    )
                ) @ lattice.Rbasis.T
                prime_b = _eval_prime(r_b.norm(dim=-1), eta, omega, lattice.volume)
                w_eff = _bdy_phase_weights(real_data, q0)
                s_real[real_data.bdy_x, :, real_data.bdy_m] = prime_b[:, None] * (
                    w_eff[:, :, None] * rr_bdy
                ).sum(dim=1)
            s_m_fft = fft_fn(
                s_real.view(*grid.shapeR_mine, 6, *self.k_size), dim=(-3, -2, -1)
            )
            del s_real

        entry = _MFFTEntry(k_m_fft, s_m_fft)
        self._store_m_fft(key, entry)
        return entry

    def _get_real_data(self, omega: float, eta: float) -> _RealData:
        """Return (and cache) wrapped WS shifts, boundary ties, and `val`."""
        grid = self.grid
        lattice = grid.lattice
        x_unit, m_all = _supercell_mesh(grid, self.k_size)
        n_unit, n_k = x_unit.shape[0], m_all.shape[0]
        chunk_m = max(1, 2_000_000 // max(1, n_unit))

        # Reuse wrapped WS geometry if only (omega, eta) changed:
        if self._real_cache is not None:
            cached = self._real_cache
            if (cached.omega == omega) and (cached.eta == eta):
                return cached
            val = torch.empty((n_unit, n_k), dtype=torch.double, device=rc.device)
            for i_start in range(0, n_k, chunk_m):
                i_stop = min(n_k, i_start + chunk_m)
                m_chunk = cached.m_tilde[:, i_start:i_stop].to(torch.double)
                r = ((x_unit[:, None, :] + m_chunk) @ lattice.Rbasis.T).norm(dim=-1)
                val[:, i_start:i_stop] = _eval_val(r, eta, omega, lattice.volume)
            updated = cached._replace(omega=omega, eta=eta, val=val)
            self._real_cache = updated
            return updated

        # Wrap full supercell once and record integer unit-cell shifts and boundary ties:
        invRbasisT = lattice.invRbasis.detach().T
        m_tilde = torch.empty((n_unit, n_k, 3), dtype=torch.int16, device=rc.device)
        val = torch.empty((n_unit, n_k), dtype=torch.double, device=rc.device)
        bdy_x_list: list[torch.Tensor] = []
        bdy_m_list: list[torch.Tensor] = []
        m_tilde_bdy_list: list[torch.Tensor] = []
        w_bdy_list: list[torch.Tensor] = []
        for i_start in range(0, n_k, chunk_m):
            m_chunk = m_all[i_start : i_start + chunk_m]
            n_m = len(m_chunk)
            r_shifted = (x_unit[:, None, :] + m_chunk[None, :, :]) @ lattice.Rbasis.T
            r_ws, bdy_idx, r_bdy, w_bdy = self._ws_super.wrap_symmetrized(r_shifted)
            m_tilde_f = r_ws.detach() @ invRbasisT - x_unit[:, None, :]
            m_tilde[:, i_start : i_start + n_m] = m_tilde_f.round().to(torch.int16)
            val[:, i_start : i_start + n_m] = _eval_val(
                r_ws.norm(dim=-1), eta, omega, lattice.volume
            )
            if bdy_idx is not None:
                assert (r_bdy is not None) and (w_bdy is not None)
                bx = bdy_idx // n_m
                bm = i_start + (bdy_idx % n_m)
                mt_bdy = (
                    (r_bdy.detach() @ invRbasisT - x_unit[bx][:, None, :])
                    .round()
                    .to(torch.int16)
                )
                bdy_x_list.append(bx)
                bdy_m_list.append(bm)
                m_tilde_bdy_list.append(mt_bdy)
                w_bdy_list.append(w_bdy)

        self._real_cache = _RealData(
            m_tilde=m_tilde,
            omega=omega,
            eta=eta,
            val=val,
            bdy_x=torch.cat(bdy_x_list) if bdy_x_list else None,
            bdy_m=torch.cat(bdy_m_list) if bdy_m_list else None,
            m_tilde_bdy=torch.cat(m_tilde_bdy_list) if m_tilde_bdy_list else None,
            w_bdy=torch.cat(w_bdy_list) if w_bdy_list else None,
        )
        return self._real_cache

    def _store_m_fft(
        self, key: tuple[float, tuple[float, float, float]], entry: _MFFTEntry
    ) -> None:
        """Cache `entry` under LRU byte budget for non-zero `q0` (keeping `q0=0`)."""
        self._m_fft_cache[key] = entry
        self._m_fft_cache.move_to_end(key)
        total_bytes = sum(
            e.k_m_fft.nbytes + (0 if e.s_m_fft is None else e.s_m_fft.nbytes)
            for k, e in self._m_fft_cache.items()
            if k[1] != (0.0, 0.0, 0.0)
        )
        while total_bytes > _MAX_M_FFT_CACHE_BYTES:
            evict_key = next(
                (k for k in self._m_fft_cache if k[1] != (0.0, 0.0, 0.0) and k != key),
                None,
            )
            if evict_key is None:
                break
            evicted = self._m_fft_cache.pop(evict_key)
            total_bytes -= evicted.k_m_fft.nbytes + (
                0 if evicted.s_m_fft is None else evicted.s_m_fft.nbytes
            )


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
        verbose: bool = True,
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
        if verbose:
            log.info(
                f"  Coulomb kernel: 0D spherical-truncated with radius {self.radius:.5}"
                f" ({method})"
            )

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

    def __init__(self, lattice: Lattice, *, verbose: bool = True) -> None:
        self.lattice = lattice
        if verbose:
            log.info("  Ewald: direct sum (0D isolated)")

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


# ---------- Supercell / Wigner-Seitz real-space helpers ----------

_SYMM_I = (0, 1, 2, 0, 0, 1)
_SYMM_J = (0, 1, 2, 1, 2, 2)
_SYMM_UNPACK = ((0, 3, 4), (3, 1, 5), (4, 5, 2))
_MAX_M_FFT_CACHE_BYTES = 512 * 1024 * 1024


class _RealData(NamedTuple):
    """Cached wrapped supercell integer shifts, boundary ties, and values."""

    m_tilde: torch.Tensor  #: Wrapped unit-cell shifts (n_unit, n_k, 3)
    omega: float  #: Screening parameter cached in `val`
    eta: float  #: Range-separation parameter cached in `val`
    val: torch.Tensor  #: Short-range kernel values `float64 (n_unit, n_k)`
    bdy_x: torch.Tensor | None  #: Unit-cell indices of WS boundary points (n_bdy,)
    bdy_m: torch.Tensor | None  #: Corresponding supercell shift indices (n_bdy,)
    m_tilde_bdy: torch.Tensor | None  #: Tied WS boundary shifts (n_bdy, n_shifts, 3)
    w_bdy: torch.Tensor | None  #: Corresponding averaging weights (n_bdy, n_shifts)


class _MFFTEntry(NamedTuple):
    """Cached supercell m-FFT tensors for one `(omega, q0)`."""

    k_m_fft: torch.Tensor  #: FFT over `m` axes for kernel (*shapeR_mine, *k_size_fft)
    s_m_fft: torch.Tensor | None  #: Corresponding stress (*shapeR_mine, 6, *k_size_fft)


def _split_delta_k(
    dk_tensor: torch.Tensor | None, k_size: tuple[int, int, int]
) -> tuple[tuple[int, int, int], torch.Tensor | None, tuple[float, float, float]]:
    """Decompose `delta_k` into `q0 + d_index / k_size (mod G)`."""
    if dk_tensor is None:
        return (0, 0, 0), None, (0.0, 0.0, 0.0)
    k_size_t = torch.tensor(k_size, dtype=torch.double, device=rc.device)
    d_float = dk_tensor * k_size_t
    d_base = torch.floor(d_float + 1.0e-8)
    frac = d_float - d_base
    d_index = (
        int(d_base[0].item()) % k_size[0],
        int(d_base[1].item()) % k_size[1],
        int(d_base[2].item()) % k_size[2],
    )
    if float(frac.abs().max().item()) < 1.0e-8:
        return d_index, None, (0.0, 0.0, 0.0)
    frac_clean = torch.where(frac.abs() < 1.0e-8, 0.0, frac)
    q0 = frac_clean / k_size_t
    q0_key = (
        round(float(q0[0].item()), 12),
        round(float(q0[1].item()), 12),
        round(float(q0[2].item()), 12),
    )
    return d_index, q0, q0_key


def _unit_mesh(grid: Grid) -> torch.Tensor:
    """Return fractional unit-cell real-space coordinates `(*shapeR_mine, 3)`."""
    grid_shape_t = torch.tensor(grid.shape, dtype=torch.double, device=rc.device)
    return grid.get_mesh("R") / grid_shape_t


def _supercell_mesh(
    grid: Grid, k_size: tuple[int, int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unit-cell real-space mesh `(n_unit, 3)` and supercell shifts `(n_k, 3)`."""
    x_unit = _unit_mesh(grid).reshape(-1, 3)
    m_axes = [torch.arange(nk, dtype=torch.double, device=rc.device) for nk in k_size]
    m_all = torch.stack(torch.meshgrid(*m_axes, indexing="ij"), dim=-1).reshape(-1, 3)
    return x_unit, m_all


def _eval_val(r: torch.Tensor, eta: float, omega: float, volume: float) -> torch.Tensor:
    """Evaluate short-range interaction value `volume * (erf(eta*r) - erf(omega*r)) / r`."""
    val = eta * special.erf_by_x(eta * r)
    if omega:
        val = val - omega * special.erf_by_x(omega * r)
    return val * volume


def _eval_prime(
    r: torch.Tensor, eta: float, omega: float, volume: float
) -> torch.Tensor:
    """Evaluate short-range radial stress factor `(d val / dr) / r`."""
    prime = (eta**3) * special.erf_by_x_prime_by_x(eta * r)
    if omega:
        prime = prime - (omega**3) * special.erf_by_x_prime_by_x(omega * r)
    return prime * volume


def _bdy_phase_weights(real_data: _RealData, q0: torch.Tensor | None) -> torch.Tensor:
    """Return boundary tie weights modulated by `exp(-2pi i q0 . m_tilde_bdy)`."""
    assert (real_data.m_tilde_bdy is not None) and (real_data.w_bdy is not None)
    if q0 is None:
        return real_data.w_bdy
    phase_b = torch.exp((-2j * np.pi) * (real_data.m_tilde_bdy.to(torch.double) @ q0))
    return real_data.w_bdy * phase_b


def _eval_m_fft(
    m_fft: torch.Tensor, d: tuple[int, int, int], k_size: tuple[int, int, int]
) -> torch.Tensor:
    """Extract Fourier mode `d` from `fftn` or `rfftn` over the last 3 `k_size` axes."""
    d0, d1, d2 = d
    if d2 < m_fft.shape[-1]:
        return m_fft[..., d0, d1, d2]
    nk0, nk1, nk2 = k_size
    return m_fft[..., (-d0) % nk0, (-d1) % nk1, nk2 - d2].conj()
