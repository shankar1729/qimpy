from __future__ import annotations
from typing import Callable
from functools import cache

import numpy as np
import torch

from qimpy import rc
from qimpy.mpi import ProcessGrid
from qimpy.profiler import stopwatch
from qimpy.io import CheckpointPath, CheckpointContext, InvalidInputException
from ...advect import limiter
from .. import BaseContactor, Material, TimeDependent, eval_at, fermi
from ._scattering_ee import ScatteringEE


class FermiCircle(Material):
    """Fermi-circle model material suitable for graphene and 2DEGs."""

    kF: float  #: Fermi wave-vector
    vF: float  #: Fermi velocity
    n_theta: int  #: Number of k along Fermi circle
    n_r: int  #: Number of radial k perpendicular to Fermi circle.`
    dk_r: float  #: Radial k grid spacing perpendicular to Fermi circle (for n_r > 1)
    m_star: float  #: Effective mass
    T: float  #: Temperature
    tau_inv_p: float  #: Momentum relaxation rate
    scattering_ee: ScatteringEE  #: Electron-electron scattering rate model
    theta0: float  #: Initial angle in fermi circle grid
    specularity: float  #: Specularity of reflection at all boundaries
    r_c: float  #: Cyclotron radius for extenral magnetic field (disabled if infinity)
    F_theta: float  #: Angular force in grid coordinates

    def __init__(
        self,
        *,
        kF: float,
        vF: float,
        n_theta: int,
        n_r: int = 1,
        dk_r: float = 0.0,
        m_star: float = np.inf,
        T: float = 0.0,
        tau_p: float = np.inf,
        scattering_ee: ScatteringEE | dict | str | None = None,
        r_c: float = np.inf,
        theta0: float = 0.0,
        specularity: float = 1.0,
        process_grid: ProcessGrid,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ):
        """
        Initialize Fermi-circle model material.

        Parameters
        ----------
        kF
            :yaml:`Fermi wave vector in atomic units.`
        vF
            :yaml:`Fermi velocity in atomic units.`
        n_theta
            :yaml:`Number of k along Fermi circle.`
        n_r
            :yaml:`Number of radial k perpendicular to Fermi circle.`
        dk_r
            :yaml:`Radial k grid spacing perpendicular to Fermi circle.`
            This is only relevant if `n_r` > 1, and should typically be ~ `T` / `vF`.
        m_star
            :yaml:`Longitudinal effective mass determining dispersion relation.`
            If `n_r` > 1, this controls the velocity and energy away from kF.
            The default infinite value sets a linear dispersion relation.
            Set to `kF` / `vF` for a parabolic dispersion relation.
        T
            :yaml:`Temperature of reference equilibrium state.`
            If `n_r` > 1, this controls the equilibrium Fermi distribution about
            which the change in occupations are referenced. It also controls the Fermi
            distributions used in defining the contacts and the `tau_p` relaxation.
            The `n_r` = 1 case does not resolve energies and is effectively T = 0
            (except as the reference temperature for Fermi-liquid scattering).
        tau_p
            :yaml:`Momentum relaxation time.`
        scattering_ee
            :yaml:`Electron-electron scattering model (momentum-conserving).`
        theta0
            :yaml:`Angle of first k-point.`
        r_c
            :yaml:`Cyclotron radius, corresponding to external magnetic field`.
            If infinite, disable magentic field (default).
        specularity
            :yaml:`Specularity of reflection at all surfaces.`
            Should be in the range of 0 for fully diffuse scattering,
            to 1 for perfectly specular reflection.
        """
        super().__init__()
        self.kF = kF
        self.vF = vF
        self.r_c = r_c
        self.tau_inv_p = 1.0 / tau_p

        # Initialize angular k grid:
        self.n_theta = n_theta
        self.theta0 = theta0
        dtheta = 2 * np.pi / n_theta
        theta = theta0 + torch.arange(n_theta, device=rc.device) * dtheta
        k_hat = torch.stack([theta.cos(), theta.sin()], dim=-1)

        # Initialize radial k grid (centered on kF):
        self.n_r = n_r
        self.dk_r = dk_r
        self.m_star = m_star
        self.T = T
        k_r = kF + dk_r * (torch.arange(n_r, device=rc.device) - 0.5 * (n_r - 1))
        v_r = vF + (k_r - kF) / m_star
        E_r = vF * (k_r - kF) + 0.5 * (k_r - kF).square() / m_star  # Ef = 0 WLOG
        wk = (2 / (2 * np.pi) ** 2) * (dtheta * k_r.repeat(n_theta))
        if n_r > 1:
            wk *= dk_r  # include radial grid spacing; n_r == 1 case is r-integrated
            if not dk_r:
                raise InvalidInputException("dk_r must be > 0 when n_r > 1")
            if not T:
                raise InvalidInputException("T must be > 0 when n_r > 1")
            assert vF * dk_r <= 2 * T  # Radial grid energy spacing should resolve T
            assert vF * dk_r * n_r >= 2 * T  # Energy range covers multiple T units

        self.initialize(
            wk=wk,
            nk=len(wk),
            n_bands=1,
            n_dim=2,
            process_grid=process_grid,
        )
        if self.group.size() > 1:
            raise NotImplementedError("FermiCircle does not parallelize over k")

        # Create theta grid on Fermi circle:
        self.k[:] = (k_hat[:, None] * k_r[:, None]).flatten(0, 1)
        self.k_hat = k_hat.repeat_interleave(n_r, dim=0)
        self.v[:, 0] = (k_hat[:, None] * v_r[:, None]).flatten(0, 1)
        self.E[:, 0] = E_r.repeat(n_theta)
        if n_r > 1:
            self.fermi0 = fermi(self.E[:, 0], 0.0, T)  # Reference Fermi distribution
        self.specularity = specularity

        self.add_child(
            "scattering_ee",
            ScatteringEE,
            scattering_ee,
            checkpoint_in,
            fermi_circle=self,
        )

        # Cached normalizations for collision integral:
        self.nk_inv = 1.0 / n_theta
        self.vv_inv = torch.linalg.inv(torch.einsum("...i, ...j -> ij", self.v, self.v))
        self._nj_basis = torch.cat((torch.ones_like(self.wk)[None], self.v[:, 0].T))

        # Initialize F*drho/dk calculator, if needed:
        if np.isfinite(r_c):
            self.F_theta = self.vF / (self.r_c * dtheta)
            self.dt_max = 0.5 / abs(self.F_theta)
        else:
            self.F_theta = 0.0

    def _save_checkpoint(
        self, cp_path: CheckpointPath, context: CheckpointContext
    ) -> list[str]:
        attrs = cp_path.attrs
        attrs["kF"] = self.kF
        attrs["vF"] = self.vF
        attrs["n_theta"] = self.n_theta
        attrs["n_r"] = self.n_r
        attrs["dk_r"] = self.dk_r
        attrs["m_star"] = self.m_star
        attrs["T"] = self.T
        attrs["tau_p"] = (1.0 / self.tau_inv_p) if self.tau_inv_p else np.inf
        attrs["r_c"] = self.r_c
        attrs["theta0"] = self.theta0
        attrs["specularity"] = self.specularity
        return list(attrs.keys())

    def initialize_fields(
        self, rho: torch.Tensor, params: dict[str, torch.Tensor]
    ) -> None:
        pass  # No spatially-varying / parameter sweep fields yet

    def get_contactor(
        self, n: torch.Tensor, **kwargs
    ) -> Callable[[float], torch.Tensor]:
        return Contactor(self, n, **kwargs)

    def get_reflector(self, n: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        v = self.v[:, 0].unflatten(0, (self.n_theta, self.n_r))
        return Reflector(n, v, self.theta0, self.specularity)

    @stopwatch
    def rho_dot(self, rho: torch.Tensor, t: float) -> torch.Tensor:
        # Collisions:
        result = torch.zeros_like(rho)
        if self.tau_inv_p:
            result += self.tau_inv_p * (self.get_rho_stationary(rho) - rho)
        if self.scattering_ee.enabled:
            tau_inv_ee, rho_comoving = self._comoving_state(rho)
            result += tau_inv_ee * (rho_comoving - rho)

        # Fields:
        if self.F_theta:  # k-space advection due to magnetic fields:
            result += advect_theta(
                rho.unflatten(1, (self.n_theta, self.n_r)), self.F_theta
            ).flatten(1, 2)
        return result

    def get_observable_names(self) -> list[str]:
        return ["n"] if self.n_r == 1 else ["n", "E"]

    @cache
    def get_observables(self, t: float) -> torch.Tensor:
        observables = [torch.ones(self.nk_mine, device=rc.device)]  # for density
        if self.n_r > 1:
            observables.append(self.E.flatten())  # add energy
        return torch.stack(observables)

    def get_flux_indices(self) -> list[int]:
        return [0]

    def get_rho_stationary(self, rho: torch.Tensor) -> torch.Tensor:
        """Get the stationary rho that matches `rho` in density."""
        if self.n_r == 1:
            return rho.mean(dim=-1, keepdim=True)  # broadcasts with rho

        # Find mu (for each spatial point) that matches density:
        TOL = 1e-12
        MAX_ITER = 30  # Usually converges in ~ 3 - 4 steps
        n0 = (rho + self.fermi0) @ self.wk  # reference densities to match
        mu = torch.zeros_like(n0)
        f = self.fermi0.tile((len(rho), 1))
        for i_iter in range(MAX_ITER):
            err = f @ self.wk - n0
            active = torch.where(err.abs() > TOL)[0]  # not yet converged
            if not len(active):
                return f - self.fermi0  # all converged
            # Newton update:
            f_active = f[active]
            derr_dmu = (f_active * (1.0 - f_active)) @ self.wk / self.T
            mu[active] -= (err[active] / derr_dmu).clamp(-self.T, self.T)  # bound step
            f[active] = fermi(self.E[:, 0], mu[active, None], self.T)
        raise RuntimeError("Failed to converge mu to match density")

    def get_rho_comoving(self, rho: torch.Tensor) -> torch.Tensor:
        """Get the comoving rho that matches `rho` in energy, density and current."""
        return self._comoving_state(rho)[1]

    def _comoving_state(
        self, rho: torch.Tensor
    ) -> tuple[torch.Tensor | float, torch.Tensor]:
        """Compute local relaxation rate(s) and conserved comoving rho target."""
        v = self.transport_velocity
        if self.n_r == 1:
            rho_v_coeff = torch.einsum("...k, ki, ij -> ...j", rho, v, self.vv_inv)
            if self.scattering_ee.is_constant:
                rho_v = torch.einsum("...j, kj -> ...k", rho_v_coeff, v)
                tau_inv = self.scattering_ee.get_rate(
                    self.k_hat, self.T, rho_v_coeff * (self.vF / self.kF)
                )
                return tau_inv, rho.mean(dim=-1, keepdim=True) + rho_v

            u_ov_vF = rho_v_coeff * (self.vF / self.kF)
            tau_inv = self.scattering_ee.get_rate(self.k_hat, self.T, u_ov_vF)
            assert isinstance(tau_inv, torch.Tensor)
            w_eff = (
                tau_inv / tau_inv.mean(dim=-1, keepdim=True).clamp(min=1e-30)
            ) * self.wk
            basis = self._nj_basis
            rhs = torch.einsum("rk, rk, ik -> ri", rho, w_eff, basis)
            gram = torch.einsum("rk, ik, jk -> rij", w_eff, basis, basis)
            coeff = torch.linalg.solve(gram, rhs)
            return tau_inv, torch.einsum("ri, ik -> rk", coeff, basis)

        # Solve unweighted local equilibrium matching energy, density, and current:
        enj_op = torch.cat((self.E.T, torch.ones_like(self.wk)[None], v.T))  # 4 x n_k
        params = torch.zeros((len(rho), 4), dtype=rho.dtype, device=rho.device)
        params[:, 0] = self.T
        f = self.fermi0.tile((len(rho), 1))
        w_unweighted = self.wk.expand(len(rho), -1)
        params, f = self._solve_comoving_newton(rho, enj_op, params, f, w_unweighted)
        if self.scattering_ee.is_constant:
            tau_inv = self.scattering_ee.get_rate(
                self.k_hat, params[:, :1], params[:, 2:4] / self.kF
            )
            return tau_inv, f - self.fermi0

        # Evaluate k-dependent rate and polish weighted moments for exact conservation:
        mu_eff = params[:, 1:] @ enj_op[1:]
        tau_inv = self.scattering_ee.get_rate(
            self.k_hat, params[:, :1], params[:, 2:4] / self.kF, self.E[:, 0] - mu_eff
        )
        assert isinstance(tau_inv, torch.Tensor)
        w_eff = (
            tau_inv / tau_inv.mean(dim=-1, keepdim=True).clamp(min=1e-30)
        ) * self.wk
        _, f = self._solve_comoving_newton(rho, enj_op, params, f, w_eff)
        return tau_inv, f - self.fermi0

    def _solve_comoving_newton(
        self,
        rho: torch.Tensor,
        enj_op: torch.Tensor,
        params: torch.Tensor,
        f: torch.Tensor,
        weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Find (T, mu, ex, ey) matching weighted {E, n, jx, jy} moments of rho."""
        TOL = 1e-12
        MAX_ITER = 30  # Usually converges in ~ 3 - 4 steps
        rho_tot = rho + self.fermi0
        weights_norm = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-30)
        for _ in range(MAX_ITER):
            err = torch.einsum("rk, ik, rk -> ri", f - rho_tot, enj_op, weights_norm)
            active = torch.where(err.norm(dim=1) > TOL)[0]  # not yet converged
            if not len(active):
                return params, f  # all converged
            f_active = f[active]
            mu_eff = params[active, 1:] @ enj_op[1:]
            T = params[active, 0]
            derr_dparams = torch.einsum(
                "rk, ik, rjk, rk -> rij",
                (f_active * (1.0 - f_active)) / T[:, None],
                enj_op,
                torch.cat(
                    (
                        ((self.E[:, 0] - mu_eff) / T[:, None])[:, None],
                        enj_op[1:].expand((len(active), -1, -1)),
                    ),
                    dim=1,
                ),
                weights_norm[active],
            )
            delta_params = torch.linalg.solve(derr_dparams, -err[active])
            params[active] += delta_params.clamp(-self.T, self.T)  # bound for stability
            params[active, 0] = params[active, 0].clamp(min=0.05 * self.T)
            mu_eff = params[active, 1:] @ enj_op[1:]
            T = params[active, 0]
            f[active] = fermi(self.E[:, 0], mu_eff, T[:, None])
        raise RuntimeError("Failed to converge T, mu, ex, ey to match E, n, jx, jy")


class Contactor(BaseContactor):
    fc: FermiCircle  #: Corresponding FermiCircle instance
    dmu: TimeDependent[float]  #: Constant or time-dependent chemical potential shift

    def __init__(
        self, fc: FermiCircle, n: torch.Tensor, *, dmu: TimeDependent[float] = 0.0
    ) -> None:
        """Return contact distribution function for chemical potential shift `dmu`."""
        self.fc = fc
        self.dmu = dmu
        self.rho_contact = torch.empty((len(n), fc.rho0.numel()), device=rc.device)
        self.init_cache(dmu)

    def _update(self, t: float) -> None:
        dmu_t = eval_at(self.dmu, t)
        fc = self.fc
        if fc.n_r == 1:
            self.rho_contact.fill_(dmu_t / fc.vF)  # include DOS factor for k_r integral
        else:
            self.rho_contact[:] = fermi(fc.E[:, 0], dmu_t, fc.T) - fc.fermi0


class Reflector:
    """Reflect velocities accounting for specular and diffuse contributions.
    Specular reflections map reflected angle = incident angle (relative to normals),
    mapping reflected angle to finite grid using linear interpolation. Any small flux
    mismatch due to inexact angle mapping and diffuse contributions (specularity < 1)
    are mapped to a uniform incoming distribution to conserve net flux exactly."""

    def __init__(
        self,
        n: torch.Tensor,
        v: torch.Tensor,
        theta0: float,
        specularity: float,
    ) -> None:
        # Calculate linearly-interpolated reflection for theta0:
        angle_n = torch.atan2(n[:, 1], n[:, 0])
        dtheta0_reflected = 2 * (angle_n - theta0) + np.pi  # deflection of theta0
        n_theta, n_r, _ = v.shape
        x0_reflected = dtheta0_reflected * (n_theta / (2 * np.pi))
        i0_reflected = x0_reflected.floor().to(torch.long)
        w1 = x0_reflected - i0_reflected

        # Map the rest correspondingly:
        i0 = (i0_reflected[:, None] - torch.arange(n_theta, device=rc.device)) % n_theta
        i01 = torch.stack((i0, (i0 + 1) % n_theta))  # reflected theta interval indices
        v_n = (n[:, None] * v[:, 0]).sum(dim=-1)  # for one radius (len(n) x n_theta)
        outward = torch.where(v_n.flatten() > 0)[0]  # only need to reflect outward flux

        # Construct sparse matrix for remapping theta with linear interpolation:
        w1 = torch.repeat_interleave(w1, n_theta)[outward]
        w0 = 1.0 - w1
        n_flattened = v_n.numel()
        i_boundary = torch.arange(len(n), device=rc.device)[:, None]
        index_out = torch.cat((outward, outward))
        index_in = (i_boundary * n_theta + i01).view(2, -1)[:, outward].flatten()
        inward = torch.where(v_n.flatten()[index_in] < 0)[0]  # only compute inward flux
        self.specular_matrix = torch.sparse_coo_tensor(
            indices=torch.stack((index_in[inward], index_out[inward])),
            values=torch.cat((w0, w1))[inward] * specularity,
            size=(n_flattened, n_flattened),
        ).to_sparse_csr()

        # Compute flux in and out weights for diffuse scattering and norm correction:
        self.flux_out = torch.where(v_n > 0, v_n, 0.0)[..., None]  # add dim for radial
        self.flux_in = torch.where(v_n < 0, -v_n, 0.0)[..., None]
        norm_factor = 1 / self.flux_in.sum(dim=1, keepdim=True)
        self.flux_in *= norm_factor
        self.flux_out *= norm_factor

    def __call__(self, rho: torch.Tensor) -> torch.Tensor:
        # Compute specular contribution:
        n_boundary, n_theta, _ = self.flux_out.shape
        shape_nt_r = (n_boundary * n_theta, -1)  # flatten except n_r
        shape_n_t_r = (n_boundary, n_theta, -1)  # all dimensions separate
        out = (self.specular_matrix @ rho.reshape(shape_nt_r).contiguous()).reshape(
            shape_n_t_r
        )
        # Fix difference between in and out fluxes diffusively:
        # (handles specularity < 1, and fixes norm errors for un-aligned walls)
        out += (rho.reshape(shape_n_t_r) * self.flux_out - out * self.flux_in).sum(
            dim=1, keepdim=True
        )
        return out.flatten(1, 2)  # recombine n_theta and n_r dimensions


def advect_theta(
    rho: torch.Tensor, F_theta: float, epsilon_sq: float = 0.0
) -> torch.Tensor:
    """Compute theta advection due to magnetic force.
    Applies smooth face-limiter and ensures upstream-only dependence of derivative."""
    # Compute +/- neighbor diffs and reconstruction to +/- faces along dim=0:
    drho = torch.stack((rho.roll(+1, dims=-2), rho.roll(-1, dims=-2))) - rho
    reconstruct = torch.tensor([+0.25, -0.25], device=rc.device).view(-1, 1, 1, 1)
    d = reconstruct * drho.diff(dim=0)
    lo, hi = drho.aminmax(dim=0, keepdim=True)
    rho_faces = rho + limiter(d, lo, hi, 0, epsilon_sq) * d
    if F_theta > 0.0:  # Use + face fluxes for +F.del calculation
        return F_theta * (rho_faces[0].roll(+1, dims=-2) - rho_faces[0])
    else:  # Use - face fluxes for -F.del calculation
        return F_theta * (rho_faces[1] - rho_faces[1].roll(-1, dims=-2))
