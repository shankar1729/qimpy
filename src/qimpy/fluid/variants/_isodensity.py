"""Isodensity-cavity solvation model variants."""

from collections.abc import Sequence
from functools import cache
from typing import Literal, NamedTuple

import torch
import numpy as np

from qimpy import TreeNode, Energy, log, rc
from qimpy.io import CheckpointPath, InvalidInputException, Unit
from qimpy.grid import FieldR
from .._cavity import CavityFields
from .._nonlocal import vector_field_stress
from .._solvent_properties import set_component_properties


class LA12(TreeNode):
    """Purely electrostatic model with an isodensity cavity, as defined in:

    K. Letchworth-Weaver and T.A. Arias, Phys. Rev. B 86, 075140 (2012).
    """

    nc: float  #: threshold electron density
    sigma: float  #: transition width in log(n)

    shape: FieldR  #: cavity shape function
    _erfc_arg: torch.Tensor  #: erfc argument cached for gradient propagation
    _n_sign: torch.Tensor  #: sign(n) for derivative of n.abs()

    def __init__(
        self,
        *,
        nc: float | None = None,
        sigma: float | None = None,
        solvent: str = "",
        log_init: bool = True,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ):
        """Initialize LA12 isodensity cavity variant.

        Parameters
        ----------
        nc
            :yaml:`Threshold electron density for dielectric cavity.`
        sigma
            :yaml:`Transition width of cavity in log(n).`
        """
        super().__init__()
        set_component_properties(
            solvent, self._get_params(), dict(nc=nc, sigma=sigma), self
        )
        if log_init:
            log.info(
                f"  Variant: LA12 (electrostatic only)  nc: {self.nc:g}"
                f"  sigma: {self.sigma:g}"
            )

    @staticmethod
    @cache
    def _get_params() -> dict[str, "LA12_Params"]:
        return {"H2O": LA12_Params(nc=7e-4, sigma=0.6)}

    def update_shape(self, fields: CavityFields) -> None:
        n_in = fields.n
        n = n_in.data[0]
        eta = np.sqrt(0.5) / self.sigma
        self._n_sign = n.sign()
        self._erfc_arg = eta * (n.abs() / self.nc).log()
        self.shape = FieldR(n_in.grid, data=0.5 * torch.erfc(self._erfc_arg))

    @property
    def shape_ion(self) -> FieldR:
        """Ionic cavity shape (same as dielectric `shape` for `LA12`)."""
        return self.shape

    def propagate_shape_grad(self, fields: CavityFields) -> None:
        n_in = fields.n
        if (not n_in.requires_grad) or (n_in.grad is None):
            return
        assert self.shape.grad is not None
        eta = np.sqrt(0.5) / self.sigma
        prefactor = (
            (-eta / (self.nc * np.sqrt(np.pi))) * self.shape.grad.data * self._n_sign
        )
        exp_arg = -self._erfc_arg * (self._erfc_arg + 1.0 / eta)
        n_in.grad.data[0] += prefactor * torch.exp(exp_arg)

    def update_energy(self, energy: Energy, fields: CavityFields) -> None:
        pass  # purely electrostatic model

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["nc"] = self.nc
        attrs["sigma"] = self.sigma


class LA12_Params(NamedTuple):
    """Parameters for the LA12 model"""

    nc: float  #: threshold electron density
    sigma: float  #: transition width in log(n)


class GLSSA13(TreeNode):
    """Electrostatic + surface tension model with an isodensity cavity, as defined in:

        D. Gunceler, K. Letchworth-Weaver, R. Sundararaman, K.A. Schwarz and T.A. Arias,
        Modelling Simul. Mater. Sci. Eng. 21, 074005 (2013).

    This model was subsequently implemented in VASP as VASPsol:

        K. Matthew, R. Sundararaman, K. Letchworth-Weaver, T.A. Arias and R. Hennig,
        J. Chem. Phys. 140, 084106 (2014).
    """

    nc: float  #: threshold electron density
    sigma: float  #: transition width in log(n)
    cavity_tension: float  #: Cavitation energy per unit area
    zero_nyquist: bool  #: Whether to zero nyquist frequencies in cavitation calculation

    def __init__(
        self,
        *,
        nc: float | None = None,
        sigma: float | None = None,
        cavity_tension: float | None = None,
        zero_nyquist: bool = True,
        solvent: str = "",
        linear: bool = True,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ):
        """Initialize GLSSA13 / SS17 isodensity + surface-tension cavity variant.

        Parameters
        ----------
        nc
            :yaml:`Threshold electron density for dielectric cavity.`
        sigma
            :yaml:`Transition width of cavity in log(n).`
        cavity_tension
            :yaml:`Effective surface tension for cavitation energy (Eh/a0^2).`
        zero_nyquist
            :yaml:`Whether to zero Nyquist frequencies in cavitation gradient/divergence.`
        """
        super().__init__()
        set_component_properties(
            solvent,
            self._get_params(linear),
            dict(nc=nc, sigma=sigma, cavity_tension=cavity_tension),
            self,
        )
        self.zero_nyquist = bool(zero_nyquist)
        log.info(
            f"  Variant: {type(self).__name__}  nc: {self.nc:g}  sigma: {self.sigma:g}"
            f"  cavity_tension: {self.cavity_tension:g} Eh/a0^2"
            f"  zero_nyquist: {self.zero_nyquist}"
        )

    @staticmethod
    @cache
    def _get_params(linear: bool) -> dict[str, "GLSSA13_Params"]:
        shared: dict[str, GLSSA13_Params] = {
            "CHCl3": GLSSA13_Params(nc=2.4e-5, sigma=0.6, cavity_tension=-9.066e-6),
            "CH3CN": GLSSA13_Params(nc=1.8e-4, sigma=0.6, cavity_tension=-6.3e-7),
            "CH2Cl2": GLSSA13_Params(nc=9.3e-4, sigma=0.6, cavity_tension=-2.7e-6),
            "Ethanol": GLSSA13_Params(nc=1.3e-3, sigma=0.6, cavity_tension=-5.1e-6),
            "Methanol": GLSSA13_Params(nc=6.5e-4, sigma=0.6, cavity_tension=-5.2e-6),
            "EthylEther": GLSSA13_Params(
                nc=2.63e-4, sigma=0.6, cavity_tension=-1.08e-5
            ),
            "Chlorobenzene": GLSSA13_Params(
                nc=4.28e-5, sigma=0.6, cavity_tension=-6.2e-6
            ),
            "Isobutanol": GLSSA13_Params(
                nc=1.51e-3, sigma=0.6, cavity_tension=-8.96e-6
            ),
            "EC": GLSSA13_Params(nc=1.8e-3, sigma=0.6, cavity_tension=1.55e-5),
            "PC": GLSSA13_Params(nc=9.8e-4, sigma=0.6, cavity_tension=9.53e-6),
            "THF": GLSSA13_Params(nc=1.6e-3, sigma=0.6, cavity_tension=-1.7e-6),
            "DMSO": GLSSA13_Params(nc=9.5e-4, sigma=0.6, cavity_tension=8.42e-6),
        }
        if linear:
            return {
                "H2O": GLSSA13_Params(nc=3.7e-4, sigma=0.6, cavity_tension=5.4e-6),
                **shared,
                # Nonpolar solvents (`p_mol = 0`, Linear only):
                "CCl4": GLSSA13_Params(nc=1.15e-4, sigma=0.6, cavity_tension=-8.99e-6),
                "EthyleneGlycol": GLSSA13_Params(
                    nc=5.4e-4, sigma=0.6, cavity_tension=1.15e-5
                ),
                "Glyme": GLSSA13_Params(nc=8.36e-5, sigma=0.6, cavity_tension=-8.03e-6),
                "CarbonDisulfide": GLSSA13_Params(
                    nc=1.6e-5, sigma=0.6, cavity_tension=-6.8e-6
                ),
            }
        return {
            "H2O": GLSSA13_Params(nc=1.0e-3, sigma=0.6, cavity_tension=9.5e-6),
            **shared,
        }

    # Share cavity definition with LA12 (only differs in fit nc values):
    shape_ion = LA12.shape_ion
    update_shape = LA12.update_shape
    propagate_shape_grad = LA12.propagate_shape_grad

    def update_energy(self, energy: Energy, fields: CavityFields) -> None:
        """Surface-area based cavitation energy."""
        surface_cavitation(
            self.shape,
            cavity_tension=self.cavity_tension,
            energy=energy,
            zero_nyquist=self.zero_nyquist,
            lattice_grad=fields.lattice_grad,
        )

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["nc"] = self.nc
        attrs["sigma"] = self.sigma
        attrs["cavity_tension"] = self.cavity_tension
        attrs["zero_nyquist"] = self.zero_nyquist


class SS17(GLSSA13):
    """Refit GLSSA13 linear and nonlinear solvation models, as defined in:

    R. Sundararaman and K. A. Schwarz,
    J. Chem. Phys. 146, 084111 (2017) (arXiv:1612.00931).
    """

    @staticmethod
    @cache
    def _get_params(linear: bool) -> dict[str, "GLSSA13_Params"]:
        if linear:
            return {
                "H2O": GLSSA13_Params(nc=1.4e-3, sigma=0.6, cavity_tension=4.2e-5),
            }
        return {
            "H2O": GLSSA13_Params(nc=2.2e-3, sigma=0.6, cavity_tension=2.6e-5),
        }


class GLSSA13_Params(NamedTuple):
    """Parameters for GLSSA13-family isodensity + surface-tension models."""

    nc: float  #: threshold electron density
    sigma: float  #: transition width in log(n)
    cavity_tension: float  #: Cavitation energy per unit area


SCCS_ParamName = Literal[
    "g09", "g03", "g03p", "g09beta", "g03beta", "g03pbeta", "cation", "anion"
]


class SCCS(TreeNode):
    """Self-consistent continuum solvation (SCCS) model, as defined in:

        O. Andreussi, I. Dabo, and N. Marzari,
        J. Chem. Phys. 136, 064102 (2012).

    with charged-system parameterizations from:

        C. Dupont, O. Andreussi, and N. Marzari,
        J. Chem. Phys. 139, 214110 (2013).
    """

    rho_min: float  #: Lower electron density cutoff for smooth dielectric transition
    rho_max: float  #: Upper electron density cutoff for smooth dielectric transition
    rho_delta: float  #: Density finite-difference step for quantum surface area
    cavity_tension: float  #: Cavitation energy per unit area
    cavity_pressure: float  #: Cavitation pressure (volume term)
    zero_nyquist: bool  #: Whether to zero Nyquist frequencies in surface calculation
    epsilon_0: float  #: Bulk dielectric constant (set internally by Linear)

    shape: FieldR  #: Cavity shape function
    _n: FieldR  #: Scalar electron density cached for quantum-surface calculation
    _n_surface_grad: torch.Tensor  #: Surface-term contribution to n.grad

    def __init__(
        self,
        *,
        parameterization: SCCS_ParamName = "g09beta",
        rho_min: float | None = None,
        rho_max: float | None = None,
        rho_delta: float = 1e-4,
        cavity_tension: float | None = None,
        cavity_pressure: float | None = None,
        zero_nyquist: bool = True,
        solvent: str = "",
        epsilon_0: float = 78.4,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ):
        """Initialize SCCS cavity variant.

        Parameters
        ----------
        parameterization
            :yaml:`Named SCCS H2O parameterization from Andreussi/Dupont et al.`
            Supported values: ``g09``, ``g03``, ``g03p``, ``g09beta``, ``g03beta``,
            ``g03pbeta``, ``cation``, ``anion``.
        rho_min
            :yaml:`Lower electron density threshold for dielectric transition.`
        rho_max
            :yaml:`Upper electron density threshold for dielectric transition.`
        rho_delta
            :yaml:`Electron density step for quantum-surface area finite difference.`
        cavity_tension
            :yaml:`Effective surface tension for cavitation energy.`
        cavity_pressure
            :yaml:`Effective pressure for cavitation volume energy.`
        zero_nyquist
            :yaml:`Whether to zero Nyquist frequencies in gradient/divergence.`
        """
        super().__init__()
        params = self._get_params()
        if parameterization not in params:
            raise InvalidInputException(
                f"{parameterization=} not supported for SCCS. "
                f"Available options: {', '.join(params.keys())}"
            )
        set_component_properties(
            solvent,
            params[parameterization],
            dict(
                rho_min=rho_min,
                rho_max=rho_max,
                cavity_tension=cavity_tension,
                cavity_pressure=cavity_pressure,
            ),
            self,
        )
        self.parameterization = str(parameterization)
        self.rho_delta = float(rho_delta)
        self.zero_nyquist = bool(zero_nyquist)
        self.epsilon_0 = float(epsilon_0)
        log.info(
            f"  Variant: SCCS ({self.parameterization})  rho_min: {self.rho_min:g}"
            f"  rho_max: {self.rho_max:g}  rho_delta: {self.rho_delta:g}"
            f"  cavity_tension: {self.cavity_tension:g} Eh/a0^2"
            f"  cavity_pressure: {self.cavity_pressure:g} Eh/a0^3"
            f"  zero_nyquist: {self.zero_nyquist}"
        )

    @staticmethod
    @cache
    def _get_params() -> dict[SCCS_ParamName, dict[str, "SCCS_Params"]]:
        dyn_per_cm = 1e-3 * Unit.MAP["N"] / Unit.MAP["m"]
        gpa = Unit.MAP["GPa"]
        return {
            "g09": {"H2O": SCCS_Params(1.00e-4, 1.50e-3, 2.50 * dyn_per_cm, 0.0)},
            "g03": {"H2O": SCCS_Params(1.00e-4, 5.00e-3, 11.5 * dyn_per_cm, 0.0)},
            "g03p": {"H2O": SCCS_Params(3.00e-4, 3.00e-3, 12.0 * dyn_per_cm, 0.0)},
            "g09beta": {
                "H2O": SCCS_Params(1.00e-4, 1.50e-3, 11.0 * dyn_per_cm, -0.08 * gpa)
            },
            "g03beta": {
                "H2O": SCCS_Params(1.00e-4, 5.00e-3, 50.0 * dyn_per_cm, -0.35 * gpa)
            },
            "g03pbeta": {
                "H2O": SCCS_Params(3.00e-4, 3.00e-3, 20.0 * dyn_per_cm, -0.08 * gpa)
            },
            "cation": {
                "H2O": SCCS_Params(2.00e-4, 3.50e-3, 5.00 * dyn_per_cm, 0.125 * gpa)
            },
            "anion": {"H2O": SCCS_Params(2.40e-3, 1.55e-2, 0.0, 0.450 * gpa)},
        }

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        attrs = cp_path.attrs
        attrs["parameterization"] = self.parameterization
        attrs["rho_min"] = self.rho_min
        attrs["rho_max"] = self.rho_max
        attrs["rho_delta"] = self.rho_delta
        attrs["cavity_tension"] = self.cavity_tension
        attrs["cavity_pressure"] = self.cavity_pressure
        attrs["zero_nyquist"] = self.zero_nyquist

    def _eval_shape(
        self, rho: torch.Tensor, *, need_grad: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute SCCS shape(rho) and optionally d(shape)/d(rho)."""
        log_den = np.log(self.rho_max / self.rho_min)
        rho_clamped = rho.clamp(min=self.rho_min, max=self.rho_max)
        f = torch.log(self.rho_max / rho_clamped) / log_den
        t = f - torch.sin(2.0 * np.pi * f) / (2.0 * np.pi)
        eps0 = self.epsilon_0
        if eps0 == 1.0:
            shape = t
        else:
            log_eps0 = np.log(eps0)
            eps_t = torch.exp(log_eps0 * t)
            shape = (eps_t - 1.0) / (eps0 - 1.0)
        shape = torch.where(rho <= self.rho_min, 1.0, shape)
        shape = torch.where(rho >= self.rho_max, 0.0, shape)
        if not need_grad:
            return shape, None

        # Analytic derivative ds/drho, zero outside (rho_min, rho_max):
        f_rho = -1.0 / (rho_clamped * log_den)
        t_f = 1.0 - torch.cos(2.0 * np.pi * f)
        s_t = 1.0 if (eps0 == 1.0) else (log_eps0 / (eps0 - 1.0)) * eps_t
        dshape = torch.where(
            (rho > self.rho_min) & (rho < self.rho_max),
            s_t * t_f * f_rho,
            0.0,
        )
        return shape, dshape

    def update_shape(self, fields: CavityFields) -> None:
        n_in = fields.n
        n = n_in.data[0]
        self._n = FieldR(n_in.grid, data=n)
        shape_data, _ = self._eval_shape(n)
        self.shape = FieldR(n_in.grid, data=shape_data)

    @property
    def shape_ion(self) -> FieldR:
        """Ionic cavity shape (same as dielectric `shape` for `SCCS`)."""
        return self.shape

    def update_energy(self, energy: Energy, fields: CavityFields) -> None:
        """Quantum-surface tension and cavitation volume energy."""
        lattice_grad = fields.lattice_grad
        if self.cavity_pressure:
            volume = self.shape.grid.lattice.volume - self.shape.integral().detach()
            energy["Apressure"] = self.cavity_pressure * volume
            if lattice_grad is not None:
                lattice_grad += float(energy["Apressure"]) * torch.eye(
                    3, dtype=torch.double, device=rc.device
                )
            if self.shape.requires_grad:
                assert self.shape.grad is not None
                self.shape.grad -= float(self.cavity_pressure)

        if self.cavity_tension:
            n = self._n.data
            need_grad = self.shape.requires_grad
            need_deriv = need_grad or (lattice_grad is not None)
            shape_plus, dshape_plus = self._eval_shape(
                n + 0.5 * self.rho_delta, need_grad=need_grad
            )
            shape_minus, dshape_minus = self._eval_shape(
                n - 0.5 * self.rho_delta, need_grad=need_grad
            )
            Dn = self._n.gradient(zero_nyquist=self.zero_nyquist)
            Dn_len = Dn.data.norm(dim=0)
            dshape_delta = shape_minus - shape_plus
            tension_scale = self.cavity_tension / self.rho_delta
            surface_area = (
                FieldR(Dn.grid, data=Dn_len * dshape_delta).integral().detach()
                / self.rho_delta
            )
            energy["Acavity"] = self.cavity_tension * surface_area
            if need_deriv:
                inv_Dn_len = torch.where(Dn_len > 0.0, 1.0 / Dn_len, 0.0)
                Dn_grad = FieldR(
                    Dn.grid, data=Dn.data * (tension_scale * dshape_delta * inv_Dn_len)
                )
                if lattice_grad is not None:
                    lattice_grad += float(energy["Acavity"]) * torch.eye(
                        3, dtype=torch.double, device=rc.device
                    ) + vector_field_stress(Dn_grad, Dn)
                if need_grad:
                    assert (dshape_plus is not None) and (dshape_minus is not None)
                    self._n_surface_grad = (
                        tension_scale * Dn_len * (dshape_minus - dshape_plus)
                        - Dn_grad.divergence(zero_nyquist=self.zero_nyquist).data
                    )

    def propagate_shape_grad(self, fields: CavityFields) -> None:
        n_in = fields.n
        if (not n_in.requires_grad) or (n_in.grad is None):
            return
        assert self.shape.grad is not None
        _, dshape = self._eval_shape(n_in.data[0], need_grad=True)
        assert dshape is not None
        n_in.grad.data[0] += self.shape.grad.data * dshape
        if self.cavity_tension:
            n_in.grad.data[0] += self._n_surface_grad


class SCCS_Params(NamedTuple):
    """Parameters for the SCCS model"""

    rho_min: float  #: Lower electron density cutoff
    rho_max: float  #: Upper electron density cutoff
    cavity_tension: float  #: Cavitation energy per unit area
    cavity_pressure: float  #: Cavitation pressure (volume term)


def surface_cavitation(
    shape: FieldR,
    *,
    cavity_tension: float,
    energy: Energy,
    zero_nyquist: bool,
    cavity_pressure: float = 0.0,
    lattice_grad: torch.Tensor | None = None,
) -> None:
    """Evaluate surface-tension (`Acavity`) and volume (`Apressure`) cavitation terms."""
    if cavity_tension:
        Dshape = shape.gradient(zero_nyquist=zero_nyquist)
        surface_density = FieldR(Dshape.grid, data=Dshape.data.norm(dim=0))
        surface_area = surface_density.integral().detach()
        energy["Acavity"] = cavity_tension * surface_area
        if shape.requires_grad or (lattice_grad is not None):
            inv_surface_density = torch.where(
                surface_density.data > 0.0, 1.0 / surface_density.data, 0.0
            )
            tension_grad = FieldR(
                Dshape.grid, data=Dshape.data * (cavity_tension * inv_surface_density)
            )
            if lattice_grad is not None:
                lattice_grad += float(energy["Acavity"]) * torch.eye(
                    3, dtype=torch.double, device=rc.device
                ) + vector_field_stress(tension_grad, Dshape)
            if shape.requires_grad:
                assert shape.grad is not None
                shape.grad -= tension_grad.divergence(zero_nyquist=zero_nyquist)
    if cavity_pressure:
        volume = shape.grid.lattice.volume - shape.integral().detach()
        energy["Apressure"] = cavity_pressure * volume
        if lattice_grad is not None:
            lattice_grad += float(energy["Apressure"]) * torch.eye(
                3, dtype=torch.double, device=rc.device
            )
        if shape.requires_grad:
            assert shape.grad is not None
            shape.grad -= float(cavity_pressure)
