from __future__ import annotations
from typing import NamedTuple

import numpy as np
import torch

from qimpy import log, rc
from qimpy.lattice import Lattice
from qimpy.math import quintic_spline, special
from qimpy.mpi import TaskDivision, all_gather_padded
from qimpy.grid import Grid, coulomb
from ._cached import KernelCached, screened_periodic_kernel
from ._periodic import ewald_real_space, get_mesh


class KernelWire(KernelCached):
    """Coulomb interactions between fields with 1D periodicity: Wigner-Seitz version."""

    i_dir: int  #: Periodic direction (wire axis)
    rho0: float  #: Reference radius used in the log-divergent part of the kernel
    _sigma: float  #: Range-separation width for numerical long-range table

    def __init__(self, grid: Grid, i_dir: int, *, verbose: bool = True) -> None:
        self.i_dir = i_dir
        self.rho0 = 1.0
        self._verbose = verbose
        super().__init__(grid)
        self._sync_cache()

    def _on_lattice_update(self) -> None:
        lattice = self.grid.lattice
        ws = lattice.wigner_seitz_cell
        i_dir = self.i_dir
        perp_dirs = ((i_dir + 1) % 3, (i_dir + 2) % 3)
        S = self.grid.shape
        grid_shape_perp = torch.tensor([S[d] for d in perp_dirs], device=rc.device)
        R_norm_perp = lattice.Rbasis[:, perp_dirs].norm(dim=0)
        Gnyq = np.pi * (grid_shape_perp / R_norm_perp).min().item()
        self._sigma = float(np.sqrt(ws.in_radius(i_dir) / Gnyq))
        if self._verbose:
            log.info(
                f"  Coulomb kernel: 1D wire along axis {i_dir}"
                f" (range-separation width {self._sigma:.6})"
            )

    def _compute(
        self,
        *,
        is_complex: bool,
        dk_tensor: torch.Tensor | None,
        omega: float,
        need_stress: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        grid = self.grid
        lattice = grid.lattice
        ws = lattice.wigner_seitz_cell
        i_dir = self.i_dir
        j_dir = (i_dir + 1) % 3
        k_dir = (i_dir + 2) % 3
        S = grid.shape

        if dk_tensor is not None:
            assert (
                max(abs(float(dk_tensor[j_dir])), abs(float(dk_tensor[k_dir]))) < 1.0e-8
            )

        # Skip truncation if screening range is negligible at transverse boundary:
        q_vec = self._get_q_vectors(dk_tensor, is_complex)
        if omega and (omega * ws.in_radius(i_dir) > 6.5):
            return screened_periodic_kernel(q_vec, omega, need_stress)

        sigma = self._sigma
        # 2D real-space coordinates on plane perpendicular to i_dir:
        x_j = torch.arange(S[j_dir], device=rc.device, dtype=torch.double) / S[j_dir]
        x_k = torch.arange(S[k_dir], device=rc.device, dtype=torch.double) / S[k_dir]
        x = torch.zeros((S[j_dir], S[k_dir], 3), device=rc.device, dtype=torch.double)
        x[..., j_dir] = x_j[:, None]
        x[..., k_dir] = x_k[None, :]
        r_vec = ws.wrap(x @ lattice.Rbasis.T)
        rho = r_vec.norm(dim=-1)

        # Collect distinct |k_axis| planes across shifted reciprocal mesh:
        L = lattice.Rbasis[:, i_dir].norm().item()
        area = lattice.volume / L
        dk_axis = 0.0 if (dk_tensor is None) else float(dk_tensor[i_dir].item())
        i_axis_all = torch.arange(
            -(S[i_dir] // 2), S[i_dir] // 2 + 1, dtype=torch.double, device=rc.device
        )
        k_all = ((i_axis_all + dk_axis) * (2.0 * np.pi / L)).abs()
        k_sorted = k_all.sort()[0]
        keep = torch.ones_like(k_sorted, dtype=torch.bool)
        keep[1:] = (k_sorted[1:] - k_sorted[:-1]) > 1.0e-12
        k_planes_all_t = k_sorted[keep]
        k_planes_all = rc.to_np(k_planes_all_t)
        n_planes = len(k_planes_all)

        # Split planes across MPI if needed:
        if grid.is_split and i_dir == 2 and (dk_tensor is None) and (not is_complex):
            iG_z_mine = grid.get_mesh("H")[..., 2].unique()
            k_mine = (iG_z_mine.to(torch.double).abs() * (2.0 * np.pi / L)).sort()[0]
            k_keep = torch.ones_like(k_mine, dtype=torch.bool)
            k_keep[1:] = (k_mine[1:] - k_mine[:-1]) > 1.0e-12
            k_planes_mine_t = k_mine[k_keep]
            k_planes = rc.to_np(k_planes_mine_t)
            split_planes = None
        else:
            split_planes = TaskDivision(
                n_tot=n_planes, n_procs=grid.n_procs, i_proc=grid.i_proc
            )
            k_planes_mine_t = k_planes_all_t[split_planes.i_start : split_planes.i_stop]
            k_planes = k_planes_all[split_planes.i_start : split_planes.i_stop]

        # Evaluate long-range real-space kernel and transform each plane:
        n_planes_mine = len(k_planes)
        rho_max = ws.circum_radius(i_dir)
        n_k_keep = 1 + S[k_dir] // 2

        if n_planes_mine > 0:
            cbar = _Cbar(
                k_planes,
                sigma,
                rho_max,
                rho0=self.rho0,
                compute_deriv_k=need_stress,
            )
            cbar_scr = (
                _Cbar(
                    k_planes,
                    float(np.sqrt(0.5) / omega),
                    rho_max,
                    rho0=self.rho0,
                    compute_deriv_k=need_stress,
                )
                if omega
                else None
            )
            if need_stress:
                val, val_rho_by_rho = cbar.value_and_deriv_by_rho(rho)
                minus_val_k = cbar.minus_deriv_k(rho)
                if cbar_scr is not None:
                    v_s, dv_s = cbar_scr.value_and_deriv_by_rho(rho)
                    val = val - v_s
                    val_rho_by_rho = val_rho_by_rho - dv_s
                    minus_val_k = minus_val_k - cbar_scr.minus_deriv_k(rho)
            else:
                val = cbar.value(rho)
                if cbar_scr is not None:
                    val = val - cbar_scr.value(rho)
            term = area * val

            if need_stress:
                k_planes_t = k_planes_mine_t[:, None, None]
                axis_hat = lattice.Rbasis[:, i_dir] / L
                axis_hat_outer = torch.outer(axis_hat, axis_hat)
                zz_coeff = area * (minus_val_k * k_planes_t - val)
                rho_coeff = area * val_rho_by_rho
                stress_real = torch.einsum(
                    "p..., ...a, ...b -> abp...", rho_coeff, r_vec, r_vec
                ) + torch.einsum("p..., ab -> abp...", zz_coeff, axis_hat_outer)
                stress_real.diagonal(dim1=0, dim2=1).add_(term[..., None])
                planes_real = torch.cat((term[None], stress_real.flatten(0, 1)), dim=0)
            else:
                planes_real = term[None]

            planes_tilde = torch.fft.rfft2(planes_real, norm="forward").real
        else:
            n_arr = 10 if need_stress else 1
            planes_tilde = torch.empty(
                (n_arr, 0, S[j_dir], n_k_keep),
                device=rc.device,
                dtype=torch.double,
            )

        # Gather planes across MPI if not split natively along axis 2:
        if (split_planes is not None) and grid.is_split:
            planes_tilde = all_gather_padded(
                planes_tilde.swapaxes(0, 1),
                sizes=np.diff(split_planes.n_prev),
                group=grid.group,
            ).swapaxes(0, 1)

        # Map 2D planes onto grid's local reciprocal mesh:
        iG = grid.get_mesh("G" if is_complex else "H")
        k_ref_t = (
            k_planes_mine_t
            if ((split_planes is None) and grid.is_split and i_dir == 2)
            else k_planes_all_t
        )
        k_local = (
            (iG[..., i_dir].to(torch.double) + dk_axis) * (2.0 * np.pi / L)
        ).abs()
        i_plane_idx = (
            torch.zeros(iG.shape[:-1], dtype=torch.int64, device=rc.device)
            if (k_ref_t.numel() == 0)
            else torch.argmin((k_local[..., None] - k_ref_t).abs(), dim=-1)
        )

        ik = iG[..., k_dir]
        ij = iG[..., j_dir]
        flip = ik < 0
        ik = torch.where(flip, -ik, ik)
        ij = torch.where(flip, -ij, ij)
        ij = torch.where(ij < 0, ij + S[j_dir], ij)

        mapped = planes_tilde[:, i_plane_idx, ij, ik]
        kernel = mapped[0]
        stress_kernel = mapped[1:].unflatten(0, (3, 3)) if need_stress else None

        # Add analytical short-range part in reciprocal space:
        minus_sigmaG_sq = (-0.5 * sigma**2) * q_vec.square().sum(dim=-1)
        kernel = kernel + (2 * np.pi * sigma**2) * special.expm1_by_x(minus_sigmaG_sq)
        if stress_kernel is not None:
            prime = (2 * np.pi * sigma**4) * special.expm1_by_x_prime(minus_sigmaG_sq)
            stress_kernel = stress_kernel + torch.einsum(
                "..., ...a, ...b -> ab...", prime, q_vec, q_vec
            )
        return kernel, stress_kernel


class KernelCylindrical(KernelCached):
    """Coulomb interactions between fields with 1D periodicity: analytic version."""

    i_dir: int  #: Periodic direction (cylinder axis)
    _radius_override: float  #: Explicit radius if non-zero

    def __init__(
        self, grid: Grid, i_dir: int, radius: float = 0.0, *, verbose: bool = True
    ) -> None:
        self.i_dir = i_dir
        self._radius_override = float(radius)
        super().__init__(grid)
        Rc_max = grid.lattice.wigner_seitz_cell.in_radius(i_dir)
        if self._radius_override:
            if not (0.0 < self._radius_override <= Rc_max):
                raise ValueError(
                    f"Cylindrical truncation radius {self._radius_override:g} must be in "
                    f"(0, {Rc_max:g}] bohrs (2D Wigner-Seitz cell in-radius)."
                )
            method = "specified"
        else:
            method = "from Wigner-Seitz cell"
        self._sync_cache()
        if verbose:
            log.info(
                f"  Coulomb kernel: 1D cylindrical-truncated along axis {i_dir}"
                f" with radius {self.radius:.5} ({method})"
            )

    @property
    def radius(self) -> float:
        """Effective cylindrical truncation radius for current lattice."""
        if self._radius_override:
            return self._radius_override
        return self.grid.lattice.wigner_seitz_cell.in_radius(self.i_dir)

    @property
    def rho0(self) -> float:
        """Reference radius used in log-divergent part of Ewald match."""
        return self.radius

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
                "Screened cylindrical kernel; use KernelWire (analytic=False)"
            )
        # Compute cylindrical truncated kernel from Bessel functions:
        Rc = self.radius
        Gbasis = self.grid.lattice.Gbasis
        G = self._get_G_components(dk_tensor, is_complex)
        Gsq_inv = torch.where(G.Gsq == 0.0, 0.0, 1.0 / G.Gsq)
        Vc0 = (4 * np.pi) * Gsq_inv
        RG_plane = Rc * G.G_plane
        RG_axis = Rc * G.G_axis
        RG_axis_safe = torch.where(G.G_axis > 0.0, RG_axis, 1.0)
        from scipy.special import j0, j1, k0, k1

        J0 = rc.from_np(j0(rc.to_np(RG_plane)))
        J1 = rc.from_np(j1(rc.to_np(RG_plane)))
        K0 = rc.from_np(k0(rc.to_np(RG_axis_safe)))
        K1 = rc.from_np(k1(rc.to_np(RG_axis_safe)))

        Vc_nz_axis = Vc0 * (1.0 + (RG_plane * J1) * K0 - J0 * (K1 * RG_axis))
        Vc_zero_axis = Vc0 * (1.0 - J0)
        Vc = torch.where(
            G.G_axis > 0.0,
            Vc_nz_axis,
            torch.where(G.G_plane > 0.0, Vc_zero_axis, np.pi * (Rc**2)),
        )
        if not need_stress:
            return Vc, None

        # Compute cylindrical kernel stress derivatives in plane and axis components:
        G_axis_sq_inv = torch.where(G.G_axis > 0.0, 1.0 / G.G_axis.square(), 0.0)
        G_plane_sq_inv = torch.where(G.G_plane > 0.0, 1.0 / G.G_plane.square(), 0.0)
        J0_prime = -J1
        xJ1_prime = J0 * RG_plane
        K0_prime = -K1
        xK1_prime = -K0 * RG_axis

        minus_Vc_Gplane_by_Gplane_nz = 2.0 * Vc * Gsq_inv - (
            RG_plane * G_plane_sq_inv
        ) * Vc0 * (xJ1_prime * K0 - J0_prime * (K1 * RG_axis))
        minus_Vc_Gplane_by_Gplane_z0 = (Vc0 * G_plane_sq_inv) * (
            2.0 * (1.0 - J0) - RG_plane * J1
        )
        minus_Vc_Gplane_by_Gplane = torch.where(
            G.G_plane == 0.0,
            0.0,
            torch.where(
                G.G_axis > 0.0,
                minus_Vc_Gplane_by_Gplane_nz,
                minus_Vc_Gplane_by_Gplane_z0,
            ),
        )
        minus_Vc_Gaxis_by_Gaxis = torch.where(
            G.G_axis > 0.0,
            2.0 * Vc * Gsq_inv
            - (RG_axis * G_axis_sq_inv)
            * Vc0
            * ((RG_plane * J1) * K0_prime - J0 * xK1_prime),
            0.0,
        )

        kernel = torch.einsum(
            "..., ...a, ...b -> ab...", minus_Vc_Gplane_by_Gplane, G.q_plane, G.q_plane
        )
        kernel[self.i_dir, self.i_dir] = minus_Vc_Gaxis_by_Gaxis * G.q_axis.square()
        stress_kernel = torch.einsum("ab..., ca, db -> cd...", kernel, Gbasis, Gbasis)
        return Vc, stress_kernel

    def _get_G_components(
        self, dk_tensor: torch.Tensor | None, is_complex: bool
    ) -> _GComponents:
        """Calculate Gsq, G_axis, G_plane, q_axis, and q_plane."""
        Gbasis = self.grid.lattice.Gbasis
        iG = self.grid.get_mesh("G" if is_complex else "H").to(torch.double)
        q_in = (iG + dk_tensor) if (dk_tensor is not None) else iG
        if dk_tensor is not None:
            for d in range(3):
                if d != self.i_dir:
                    assert abs(float(dk_tensor[d].item())) < 1.0e-8
        q_axis = q_in[..., self.i_dir].clone()
        q_plane = q_in.clone()
        q_plane[..., self.i_dir] = 0.0
        G_axis = q_axis.abs() * Gbasis[:, self.i_dir].norm()
        G_plane = (q_plane @ Gbasis.T).norm(dim=-1)
        Gsq = G_axis.square() + G_plane.square()
        return _GComponents(
            Gsq=Gsq,
            G_axis=G_axis,
            G_plane=G_plane,
            q_axis=q_axis,
            q_plane=q_plane,
        )


class EwaldWire:
    """Coulomb interactions between point charges with 1D periodicity."""

    lattice: Lattice  #: Lattice associated with point charges
    i_dir: int  #: Periodic direction (wire axis)
    rho0: float  #: Reference radius used in the log-divergent part of the sum
    sigma: float  #: Ewald range-separation parameter
    iR: torch.Tensor  #: Ewald real-space mesh points
    n_recip: int  #: Max reciprocal-space index along periodic direction
    rho_max: float  #: Maximum transverse separation supported by lookup table
    _cbar: _Cbar

    def __init__(
        self,
        lattice: Lattice,
        i_dir: int,
        rho0: float = 1.0,
        *,
        verbose: bool = True,
    ) -> None:
        self.lattice = lattice
        self.i_dir = i_dir
        self.rho0 = rho0

        L = lattice.Rbasis[:, i_dir].norm().item()
        G_norm = lattice.Gbasis[:, i_dir].norm().item()
        self.sigma = float(np.sqrt(10.0 * L / G_norm))

        self.iR = get_mesh(
            self.sigma,
            lattice.Rbasis,
            lattice.Gbasis,
            lattice.periodic,
            include_margin=True,
            exclude_zero=False,
        )
        self.n_recip = 1 + int(
            np.ceil(coulomb.N_SIGMAS_PER_WIDTH * L / (2 * np.pi * self.sigma))
        )
        self.rho_max = lattice.wigner_seitz_cell.circum_radius(i_dir)
        k_planes = np.arange(self.n_recip + 1) * (2.0 * np.pi / L)
        self._cbar = _Cbar(
            k_planes,
            self.sigma,
            self.rho_max,
            rho0=rho0,
            compute_deriv_k=lattice.compute_stress,
        )
        if verbose:
            log.info(
                f"  Ewald:  sigma: {self.sigma:f}"
                f"  nR: {self.iR.shape[0]}  nG: {self.n_recip + 1}"
            )

    def __call__(self, positions: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        if (not len(positions)) or (not Z.any()):
            return torch.tensor(0.0, dtype=Z.dtype, device=Z.device)
        lattice = self.lattice
        i_dir = self.i_dir
        sigma = self.sigma

        # Reduce positions into Wigner-Seitz cell centered on lattice.center:
        ws = lattice.wigner_seitz_cell
        pos = (
            lattice.center
            + ws.wrap((positions.detach() - lattice.center) @ lattice.Rbasis.T)
            @ lattice.invRbasis.T
        )
        E = ewald_real_space(lattice, self.iR, pos, positions, Z, sigma)

        # Reciprocal-space sum:
        L = lattice.Rbasis[:, i_dir].norm().item()
        prefac = (0.5 / L) * Z[:, None] * Z[None, :]
        r12 = pos[:, None, :] - pos[None, :, :]
        rho12_vec = r12.clone()
        rho12_vec[..., i_dir] = 0.0
        rho12_cart = rho12_vec @ lattice.Rbasis.T
        rho12 = rho12_cart.norm(dim=-1)
        if (
            ws.boundary_distance(rho12_cart).max().item() >= 0.0
            or rho12.max().item() > self.rho_max
        ):
            raise ValueError(
                "Transverse inter-atomic separation exceeds 2D Wigner-Seitz cell."
            )
        z12 = r12[..., i_dir]

        iGz = torch.arange(1, self.n_recip + 1, device=Z.device, dtype=torch.double)
        phase = (2 * np.pi) * z12[..., None] * iGz[None, None, :]
        c = 2.0 * torch.cos(phase)

        need_grad = positions.requires_grad or lattice.requires_grad
        if need_grad:
            cbar_val, cbar_deriv_by_rho = self._cbar.value_and_deriv_by_rho(rho12)
        else:
            cbar_val = self._cbar.value(rho12)

        E12 = (prefac * cbar_val[0]).sum() + torch.einsum(
            "ij, ijg, gij -> ", prefac, c, cbar_val[1:]
        )
        E += E12

        if need_grad:
            E_rho_by_rho = cbar_deriv_by_rho[0] + torch.einsum(
                "ijg, gij -> ij", c, cbar_deriv_by_rho[1:]
            )
            if positions.requires_grad:
                s = 2.0 * torch.sin(phase)
                positions.grad[:, i_dir] += (4 * np.pi) * torch.einsum(
                    "ij, ijg, gij, g -> i", prefac, -s, cbar_val[1:], iGz
                )
                positions.grad += 2.0 * torch.einsum(
                    "ij, ija -> ia", prefac * E_rho_by_rho, rho12_cart @ lattice.Rbasis
                )
            if lattice.requires_grad:
                self._cbar.ensure_deriv_k()
                minus_cbar_k = self._cbar.minus_deriv_k(rho12)
                k_nz = iGz * (2 * np.pi / L)
                E_RRTzz = (
                    torch.einsum(
                        "ij, ijg, gij, g -> ", prefac, c, minus_cbar_k[1:], k_nz
                    )
                    - E12
                )
                z_hat = lattice.Rbasis[:, i_dir] / L
                lattice.grad += E_RRTzz * torch.outer(z_hat, z_hat)
                lattice.grad += torch.einsum(
                    "ij, ija, ijb -> ab",
                    prefac * E_rho_by_rho,
                    rho12_cart,
                    rho12_cart,
                )
        return E


class _Cbar:
    """Quintic-spline lookup table for Cbar_k^sigma(rho) and optional -dCbar/dk."""

    drho: float
    _has_k0: bool
    _ks_nz: np.ndarray
    _sigma: float
    _rho_grid: np.ndarray
    _coeff0: torch.Tensor | None
    _coeff_nz: torch.Tensor | None
    _coeff_dk_nz: torch.Tensor | None

    def __init__(
        self,
        k_planes: np.ndarray,
        sigma: float,
        rho_max: float,
        rho0: float = 1.0,
        compute_deriv_k: bool = False,
    ) -> None:
        assert rho_max > 0.0
        self._sigma = sigma
        self.drho = 0.03 * sigma
        n_samples = int(rho_max / self.drho) + 10
        self._rho_grid = np.arange(n_samples, dtype=float) * self.drho

        k0_mask = k_planes == 0.0
        self._has_k0 = bool(np.any(k0_mask))
        self._ks_nz = k_planes[~k0_mask]

        if self._has_k0:
            cbar0 = _cbar_k0(sigma, self._rho_grid, rho0)
            self._coeff0 = quintic_spline.get_coeff(
                torch.from_numpy(cbar0).to(rc.device)
            )
        else:
            self._coeff0 = None

        if len(self._ks_nz):
            log_cbar = _log_cbar_k_positive(self._ks_nz, sigma, self._rho_grid)
            self._coeff_nz = quintic_spline.get_coeff(
                torch.from_numpy(log_cbar).to(rc.device)
            )
        else:
            self._coeff_nz = None

        self._coeff_dk_nz = None
        if compute_deriv_k:
            self.ensure_deriv_k()

    def ensure_deriv_k(self) -> None:
        """Initialize -dCbar/dk lookup table if not already computed."""
        if (self._coeff_dk_nz is not None) or (not len(self._ks_nz)):
            return
        dk = self._ks_nz * 1e-5
        # Batch k - dk and k + dk in one quadrature call:
        ks_fd = np.concatenate((self._ks_nz - dk, self._ks_nz + dk))
        log_fd = _log_cbar_k_positive(ks_fd, self._sigma, self._rho_grid)
        n_k = len(self._ks_nz)
        log_m, log_p = log_fd[:n_k], log_fd[n_k:]
        u = 0.5 * (log_m - log_p)
        log_minus_dk = 0.5 * (log_m + log_p) + np.log(np.sinh(u) / dk[:, None])
        self._coeff_dk_nz = quintic_spline.get_coeff(
            torch.from_numpy(log_minus_dk).to(rc.device)
        )

    def _eval(
        self, rho: torch.Tensor, need_deriv_rho: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Evaluate Cbar_k^sigma(rho) and optionally (dCbar/drho)/rho."""
        interp0 = quintic_spline.Interpolator(rho, self.drho, deriv=0)
        interp1 = (
            quintic_spline.Interpolator(rho, self.drho, deriv=1)
            if need_deriv_rho
            else None
        )
        parts_val = []
        parts_drho = []
        if self._coeff0 is not None:
            v0 = interp0(self._coeff0)[None]
            parts_val.append(v0)
            if interp1 is not None:
                parts_drho.append(interp1(self._coeff0)[None])
        if self._coeff_nz is not None:
            vk = interp0(self._coeff_nz).exp()
            parts_val.append(vk)
            if interp1 is not None:
                parts_drho.append(interp1(self._coeff_nz) * vk)
        val = torch.cat(parts_val, dim=0)
        if interp1 is None:
            return val, None
        drho_raw = torch.cat(parts_drho, dim=0)
        deriv_by_rho = torch.where(rho == 0.0, 0.0, drho_raw / rho)
        return val, deriv_by_rho

    def value(self, rho: torch.Tensor) -> torch.Tensor:
        """Evaluate Cbar_k^sigma(rho) for all k planes."""
        return self._eval(rho, need_deriv_rho=False)[0]

    def value_and_deriv_by_rho(
        self, rho: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate Cbar_k^sigma(rho) and (dCbar/drho)/rho for all k planes."""
        val, deriv_by_rho = self._eval(rho, need_deriv_rho=True)
        assert deriv_by_rho is not None
        return val, deriv_by_rho

    def minus_deriv_k(self, rho: torch.Tensor) -> torch.Tensor:
        """Evaluate -d(Cbar_k^sigma(rho))/dk (0 for k = 0)."""
        interp0 = quintic_spline.Interpolator(rho, self.drho, deriv=0)
        parts = []
        if self._has_k0:
            parts.append(torch.zeros((1,) + rho.shape, device=rho.device))
        if self._coeff_dk_nz is not None:
            parts.append(interp0(self._coeff_dk_nz).exp())
        return torch.cat(parts, dim=0)


def _cbar_k0(sigma: float, rho: np.ndarray, rho0: float = 1.0) -> np.ndarray:
    """Compute Cbar_0^sigma(rho) analytically via exponential integral E_1."""
    from scipy.special import exp1

    hlf_sigma_inv_sq = 0.5 / (sigma * sigma)
    x = hlf_sigma_inv_sq * (rho * rho)
    x0 = hlf_sigma_inv_sq * (rho0 * rho0)
    small = x < 3.5e-3
    taylor = (np.euler_gamma + np.log(x0)) - x * (
        1.0 - x * (1.0 / 4 - x * (1.0 / 18 - x * (1.0 / 96)))
    )
    rho_safe = np.where(small, rho0, rho)
    x_safe = np.where(small, 1.0, x)
    e1 = np.where(x_safe > 700.0, 0.0, exp1(x_safe))
    asymp = -2.0 * np.log(rho_safe / rho0) - e1
    return np.where(small, taylor, asymp)


def _log_cbar_k_positive(ks: np.ndarray, sigma: float, rhos: np.ndarray) -> np.ndarray:
    """Compute log(Cbar_k^sigma(rho)) for k > 0 across shape (len(ks), len(rhos))."""
    from scipy.integrate import quad_vec
    from scipy.special import i0e, k0e

    K_grid, R_grid = np.broadcast_arrays(ks[:, None] * sigma, rhos[None, :] / sigma)
    asymp = R_grid * (R_grid - 2.0 * K_grid) > 100.0
    out = np.empty_like(R_grid)
    if np.any(asymp):
        kr = K_grid[asymp] * R_grid[asymp]
        out[asymp] = np.log(2.0 * k0e(kr)) - kr
    need = ~asymp
    if np.any(need):
        Rn = R_grid[need]
        Kn = K_grid[need]
        Rsq = np.where(Rn < 1.0, Rn, Rn * Rn)
        KR = np.where(Rn < 1.0, Kn, Kn * Rn)
        scale = np.where(Rn < 1.0, 1.0, Rn * Rn)
        offset = np.where(Rn <= Kn, 0.5 * (Kn * Kn + Rn * Rn), Kn * Rn)

        def integrand(s: float) -> np.ndarray:
            t = np.exp(s)
            arg = (
                -0.5 * scale * (t * t)
                + t * (Rsq - KR)
                + offset
                - 0.5 * (Kn * Kn + Rn * Rn)
            )
            return 2.0 * (t * t) * scale * np.exp(arg) * i0e(Rsq * t) * k0e(KR * t)

        res, _ = quad_vec(
            integrand, -20.0, 3.0, epsabs=0.0, epsrel=1e-13, norm="max", limit=1000
        )
        out[need] = np.log(res) - offset
    return out


class _GComponents(NamedTuple):
    """Reciprocal-space axis and transverse components for cylindrical kernels."""

    Gsq: torch.Tensor
    G_axis: torch.Tensor
    G_plane: torch.Tensor
    q_axis: torch.Tensor
    q_plane: torch.Tensor
