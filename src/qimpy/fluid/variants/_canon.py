"""CANON (Charge-Asymmetric Nonlinear Optimally-Nonlocal) fluid variant."""

from __future__ import annotations
from collections.abc import Sequence
from functools import cache
import math
from typing import NamedTuple

import torch

from qimpy import Energy, TreeNode, log, rc
from qimpy.grid import FieldH, FieldR, Grid
from qimpy.io import CheckpointPath, InvalidInputException
from .._cavity import CavityFields
from .._nonlocal import (
    convolve_stress,
    get_fluid_G,
    smoothed_ball_kernel,
    smoothed_ball_kernel_prime_by_G,
    spherical_shell_kernel,
    spherical_shell_kernel_prime_by_G,
)
from .._solvent_properties import get_cavitation_properties, set_component_properties
from ._isodensity import surface_cavitation


class CANON(TreeNode):
    """Charge-Asymmetric Nonlinear Optimally-Nonlocal (CANON) variant (Nonlinear only):

    R. Vasdev, K. A. Schwarz, and R. Sundararaman,
    under preparation (2026).
    """

    _BALL_SIGMA: float = 0.25  #: Gaussian smoothing width of ball kernel [a0]
    _SIGMA_C_SCALE: float = 7.1e-5  #: Empirical prefactor for |grad n|^2 threshold
    _R_REF: float = 0.436  #: Reference radius [a0] for |grad n|^2 threshold
    need_sigma: bool = True  #: Use DFT DensityFields.Dn to compute |grad n|^2

    eta_w_diel: float  #: Radial expansion width [a0] from vdW to dielectric cavity
    cavity_tension: (
        float  #: Effective surface tension for cavitation/dispersion [Eh/a0^2]
    )
    phi_cavity: float  #: Effective cavity potential for charge asymmetry [Eh]
    R_vdw: float  #: Solvent van der Waals radius [a0]
    cavity_pressure: float  #: Effective pressure for cavitation volume [Eh/a0^3]
    ion_spacing: float  #: Extra radius offset from solvent to ionic cavity [a0]
    zero_nyquist: bool  #: Whether to zero Nyquist frequencies in gradient/divergence

    shape: FieldR  #: Dielectric cavity shape function
    _shape_vdw: FieldR  #: Base vdW/cavitation cavity shape function
    _shape_ion: FieldR | None  #: Optional expanded ionic exclusion cavity
    _rho_tilde: FieldH | None  #: Total solute charge cached for `Aasym`
    _kernels: _CanonKernels | None
    _grad_cache: _CanonGradCache

    def __init__(
        self,
        *,
        eta_w_diel: float | None = None,
        cavity_tension: float | None = None,
        phi_cavity: float | None = None,
        R_vdw: float | None = None,
        cavity_pressure: float = 0.0,
        ion_spacing: float = 0.0,
        zero_nyquist: bool = True,
        solvent: str = "",
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize CANON cavity variant.

        Parameters
        ----------
        eta_w_diel
            :yaml:`Spherical-shell expansion width (Bohr) from vdW to dielectric cavity.`
        cavity_tension
            :yaml:`Effective surface tension for cavitation/dispersion energy (Eh/a0^2).`
        phi_cavity
            :yaml:`Effective cavity potential for charge asymmetry (Eh).`
        R_vdw
            :yaml:`Solvent van der Waals radius (Bohr) setting nonlocal kernel range.`
        cavity_pressure
            :yaml:`Effective pressure for cavitation volume energy (Eh/a0^3).`
        ion_spacing
            :yaml:`Extra radial spacing from solvent to ionic cavity (Bohr).`
        zero_nyquist
            :yaml:`Whether to zero Nyquist frequencies in gradient/divergence.`
        """
        super().__init__()
        set_component_properties(
            solvent,
            self._get_params(),
            dict(
                eta_w_diel=eta_w_diel,
                cavity_tension=cavity_tension,
                phi_cavity=phi_cavity,
            ),
            self,
        )
        set_component_properties(
            solvent, get_cavitation_properties(), dict(R_vdw=R_vdw), self
        )
        self.eta_w_diel = float(self.eta_w_diel)
        self.cavity_tension = float(self.cavity_tension)
        self.phi_cavity = float(self.phi_cavity)
        self.R_vdw = float(self.R_vdw)
        self.cavity_pressure = float(cavity_pressure)
        self.ion_spacing = float(ion_spacing)
        self.zero_nyquist = bool(zero_nyquist)

        if self.eta_w_diel <= 0.0:
            raise InvalidInputException("CANON `eta_w_diel` must be positive.")
        if self.R_vdw <= self._R_REF:
            raise InvalidInputException(f"CANON `R_vdw` must exceed {self._R_REF} a0.")
        if self.ion_spacing < 0.0:
            raise InvalidInputException("CANON `ion_spacing` must be non-negative.")

        self._inv_s_cut = self.eta_w_diel / self._BALL_SIGMA
        self._sigma_bar_c0 = self._SIGMA_C_SCALE * math.log(self.R_vdw / self._R_REF)
        self._sigma_bar_c1 = (
            self._SIGMA_C_SCALE
            * math.log((self.R_vdw + self.ion_spacing) / self._R_REF)
            if (self.ion_spacing > 0.0)
            else 0.0
        )
        self._shape_ion = None
        self._rho_tilde = None
        self._kernels = None
        sigma_c_str = f"{self._sigma_bar_c0:g}" + (
            f" / {self._sigma_bar_c1:g} (ion)" if (self.ion_spacing > 0.0) else ""
        )
        log.info(
            f"  Variant: CANON  eta_w_diel: {self.eta_w_diel:g} a0"
            f"  R_vdw: {self.R_vdw:g} a0  phi_cavity: {self.phi_cavity:g} Eh"
            f"  cavity_tension: {self.cavity_tension:g} Eh/a0^2"
            f"  cavity_pressure: {self.cavity_pressure:g} Eh/a0^3"
            f"  ion_spacing: {self.ion_spacing:g} a0  sigma_c: {sigma_c_str}"
            f"  zero_nyquist: {self.zero_nyquist}"
        )

    @staticmethod
    @cache
    def _get_params() -> dict[str, "CANON_Params"]:
        return {
            "H2O": CANON_Params(
                eta_w_diel=2.4,
                cavity_tension=5.0e-5,
                phi_cavity=-0.035,
            ),
        }

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["eta_w_diel"] = self.eta_w_diel
        attrs["cavity_tension"] = self.cavity_tension
        attrs["phi_cavity"] = self.phi_cavity
        attrs["R_vdw"] = self.R_vdw
        attrs["cavity_pressure"] = self.cavity_pressure
        attrs["ion_spacing"] = self.ion_spacing
        attrs["zero_nyquist"] = self.zero_nyquist

    @property
    def shape_ion(self) -> FieldR:
        """Cavity shape seen by ionic screening (`shape` if `ion_spacing == 0`)."""
        return self.shape if (self._shape_ion is None) else self._shape_ion

    def _get_kernels(self, grid: Grid) -> _CanonKernels:
        """Return cached G-space kernels and derivatives on `grid`."""
        if (
            (self._kernels is None)
            or (self._kernels.grid is not grid)
            or (self._kernels.Gbasis is not grid.lattice.Gbasis)
        ):
            G_cart, Gmag = get_fluid_G(grid)
            w_expand0 = smoothed_ball_kernel(Gmag, self.R_vdw, self._BALL_SIGMA)
            w_expand0_p = smoothed_ball_kernel_prime_by_G(
                Gmag, w_expand0, self.R_vdw, self._BALL_SIGMA
            )
            if self.ion_spacing > 0.0:
                w_expand1: torch.Tensor | None = smoothed_ball_kernel(
                    Gmag, self.R_vdw + self.ion_spacing, self._BALL_SIGMA
                )
                w_expand1_p: torch.Tensor | None = smoothed_ball_kernel_prime_by_G(
                    Gmag, w_expand1, self.R_vdw + self.ion_spacing, self._BALL_SIGMA
                )
            else:
                w_expand1 = None
                w_expand1_p = None
            w_eta = spherical_shell_kernel(Gmag, self.eta_w_diel)
            w_eta_p = spherical_shell_kernel_prime_by_G(Gmag, self.eta_w_diel)
            self._kernels = _CanonKernels(
                grid=grid,
                Gbasis=grid.lattice.Gbasis,
                G_cart=G_cart,
                w_expand0=w_expand0,
                w_expand1=w_expand1,
                w_eta=w_eta,
                w_expand0_p=w_expand0_p,
                w_expand1_p=w_expand1_p,
                w_eta_p=w_eta_p,
            )
        return self._kernels

    def update_shape(self, fields: CavityFields) -> None:
        """Update nonlocal gradient-squared vdW, dielectric, and ionic cavities."""
        assert fields.sigma is not None
        sigma_cav = fields.sigma
        grid = sigma_cav.grid
        kernels = self._get_kernels(grid)

        # Base vdW cavity from expanded |grad n|^2 and erf-activated dielectric cavity:
        sigma_ex0 = sigma_cav.convolve(kernels.w_expand0).data
        s_vdw_data, active0, comb0, sign0 = _eval_log_erfc(
            sigma_ex0, self._sigma_bar_c0
        )
        self._shape_vdw = FieldR(grid, data=s_vdw_data)
        x_act = self._shape_vdw.convolve(kernels.w_eta).data * self._inv_s_cut
        self.shape = FieldR(grid, data=torch.erf(x_act))
        activation_prime = (
            (2.0 / math.sqrt(math.pi)) * self._inv_s_cut * torch.exp(-x_act * x_act)
        )

        # Optional separate expanded ionic exclusion cavity:
        if (self.ion_spacing > 0.0) and (kernels.w_expand1 is not None):
            sigma_ex1 = sigma_cav.convolve(kernels.w_expand1).data
            s_ion_data, active1, comb1, sign1 = _eval_log_erfc(
                sigma_ex1, self._sigma_bar_c1
            )
            self._shape_ion = FieldR(grid, data=s_ion_data)
        else:
            self._shape_ion = None
            active1 = comb1 = sign1 = None

        self._rho_tilde = fields.rho_tilde
        self._grad_cache = _CanonGradCache(
            activation_prime=activation_prime,
            active0=active0,
            comb0=comb0,
            sign0=sign0,
            active1=active1,
            comb1=comb1,
            sign1=sign1,
        )

    def update_energy(self, energy: Energy, fields: CavityFields) -> None:
        """Compute cavitation tension/pressure and charge-asymmetry cavity potential terms."""
        lattice_grad = fields.lattice_grad
        need_grad = (
            self.shape.requires_grad
            or ((self._shape_ion is not None) and self._shape_ion.requires_grad)
            or (lattice_grad is not None)
        )
        self._shape_vdw.requires_grad_(need_grad, clear=True)
        surface_cavitation(
            self._shape_vdw,
            cavity_tension=self.cavity_tension,
            energy=energy,
            zero_nyquist=self.zero_nyquist,
            cavity_pressure=self.cavity_pressure,
            lattice_grad=lattice_grad,
        )
        if (self._rho_tilde is not None) and self.phi_cavity:
            rho_r = ~self._rho_tilde
            energy["Aasym"] = (
                self.phi_cavity
                * (
                    FieldR(self._shape_vdw.grid, data=1.0 - self._shape_vdw.data)
                    ^ rho_r
                )
            ).detach()
            if lattice_grad is not None:
                lattice_grad += float(energy["Aasym"]) * torch.eye(
                    3, dtype=torch.double, device=rc.device
                )
            if need_grad:
                assert self._shape_vdw.grad is not None
                self._shape_vdw.grad.data -= self.phi_cavity * rho_r.data

    def propagate_shape_grad(self, fields: CavityFields) -> None:
        """Propagate cavity and charge-asymmetry gradients to `sigma` and `rho_tilde`."""
        grid = self._shape_vdw.grid
        rho_tilde = fields.rho_tilde
        lattice_grad = fields.lattice_grad
        need_stress = lattice_grad is not None
        if (rho_tilde is not None) and rho_tilde.requires_grad and self.phi_cavity:
            assert rho_tilde.grad is not None
            grad_rho = self.phi_cavity * (
                ~FieldR(grid, data=1.0 - self._shape_vdw.data)
            )
            if self.zero_nyquist:
                grad_rho.zero_nyquist()
            rho_tilde.grad += grad_rho

        sigma = fields.sigma
        assert sigma is not None
        if not (sigma.requires_grad or need_stress):
            self._shape_vdw.requires_grad_(False, clear=True)
            return

        kernels = self._get_kernels(grid)
        gc = self._grad_cache

        A_shape_vdw = (
            self._shape_vdw.grad.data.clone()
            if (self._shape_vdw.grad is not None)
            else torch.zeros_like(self._shape_vdw.data)
        )
        if self.shape.grad is not None:
            A_shape0_arg = FieldR(grid, data=self.shape.grad.data * gc.activation_prime)
            A_shape_vdw += A_shape0_arg.convolve(kernels.w_eta).data
            if need_stress:
                assert lattice_grad is not None
                lattice_grad += convolve_stress(
                    kernels.G_cart, kernels.w_eta_p, ~A_shape0_arg, ~self._shape_vdw
                )
        self._shape_vdw.requires_grad_(False, clear=True)

        sigma_tilde = ~sigma if need_stress else None
        A_sigma_ex0 = FieldR(
            grid,
            data=A_shape_vdw
            * _d_log_erfc(gc.active0, gc.comb0, gc.sign0, self._sigma_bar_c0),
        )
        if need_stress:
            assert (lattice_grad is not None) and (sigma_tilde is not None)
            lattice_grad += convolve_stress(
                kernels.G_cart, kernels.w_expand0_p, ~A_sigma_ex0, sigma_tilde
            )
        A_sigma_cav = A_sigma_ex0.convolve(kernels.w_expand0).data
        if (
            (self._shape_ion is not None)
            and (kernels.w_expand1 is not None)
            and self._shape_ion.requires_grad
            and (self._shape_ion.grad is not None)
        ):
            assert (
                (gc.active1 is not None)
                and (gc.comb1 is not None)
                and (gc.sign1 is not None)
            )
            A_sigma_ex1 = FieldR(
                grid,
                data=self._shape_ion.grad.data
                * _d_log_erfc(gc.active1, gc.comb1, gc.sign1, self._sigma_bar_c1),
            )
            if need_stress:
                assert (
                    (lattice_grad is not None)
                    and (sigma_tilde is not None)
                    and (kernels.w_expand1_p is not None)
                )
                lattice_grad += convolve_stress(
                    kernels.G_cart, kernels.w_expand1_p, ~A_sigma_ex1, sigma_tilde
                )
            A_sigma_cav += A_sigma_ex1.convolve(kernels.w_expand1).data

        if sigma.requires_grad and (sigma.grad is not None):
            sigma.grad.data += A_sigma_cav


# --- Log-erfc shape helper and solvent parameter table ---


def _eval_log_erfc(
    val: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(0.5 * erfc(log(|val|/threshold)), active, comb, sign)`."""
    val_abs = val.abs()
    active = val_abs > 1e-30
    safe_abs = torch.where(active, val_abs, threshold)
    comb = torch.log(safe_abs / threshold)
    shape = torch.where(active, 0.5 * torch.erfc(comb), 1.0)
    return shape, active, comb, val.sign()


def _d_log_erfc(
    active: torch.Tensor,
    comb: torch.Tensor,
    sign: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Return analytical derivative `d(shape)/d(val)` corresponding to `_eval_log_erfc`."""
    return torch.where(
        active,
        (-1.0 / (threshold * math.sqrt(math.pi)))
        * sign
        * torch.exp(-comb * (comb + 1.0)),
        0.0,
    )


class _CanonKernels(NamedTuple):
    """Cached G-space convolution kernels and radial derivatives for CANON."""

    grid: Grid
    Gbasis: torch.Tensor
    G_cart: torch.Tensor
    w_expand0: torch.Tensor
    w_expand1: torch.Tensor | None
    w_eta: torch.Tensor
    w_expand0_p: torch.Tensor
    w_expand1_p: torch.Tensor | None
    w_eta_p: torch.Tensor


class _CanonGradCache(NamedTuple):
    """Cached forward-pass intermediates for CANON gradient backpropagation."""

    activation_prime: torch.Tensor
    active0: torch.Tensor
    comb0: torch.Tensor
    sign0: torch.Tensor
    active1: torch.Tensor | None
    comb1: torch.Tensor | None
    sign1: torch.Tensor | None


class CANON_Params(NamedTuple):
    """Parameters for the CANON nonlinear solvation model."""

    eta_w_diel: float  #: Dielectric cavity expansion width [a0]
    cavity_tension: float  #: Cavitation + dispersion surface tension [Eh/a0^2]
    phi_cavity: float  #: Cavity potential for charge asymmetry [Eh]
