from __future__ import annotations

import numpy as np
import torch

from qimpy import TreeNode
from qimpy.io import CheckpointPath, CheckpointContext, InvalidInputException
from qimpy.transport import material


class Constant(TreeNode):
    """Empirical constant electron-electron relaxation time."""

    tau_inv: float  #: Constant e-e relaxation rate (1 / tau_ee)

    def __init__(
        self,
        *,
        fermi_circle: material.FermiCircle,
        tau_ee: float = np.inf,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize constant e-e relaxation time model.

        Parameters
        ----------
        tau_ee
            :yaml:`Electron-electron scattering time (momentum-conserving).`
        """
        super().__init__()
        if tau_ee <= 0.0:
            raise InvalidInputException(f"tau_ee must be positive, got {tau_ee}")
        self.tau_inv = 1.0 / tau_ee

    def _save_checkpoint(
        self, cp_path: CheckpointPath, context: CheckpointContext
    ) -> list[str]:
        attrs = cp_path.attrs
        attrs["tau_ee"] = (1.0 / self.tau_inv) if self.tau_inv else np.inf
        return list(attrs.keys())

    @property
    def enabled(self) -> bool:
        return bool(self.tau_inv)

    def get_rate(
        self,
        k_hat: torch.Tensor,
        T: torch.Tensor | float,
        u_ov_vF: torch.Tensor,
        eps: torch.Tensor | None = None,
    ) -> float:
        """Return constant relaxation rate 1 / tau_ee."""
        return self.tau_inv


class FermiLiquid(TreeNode):
    r"""Drifted 2D Fermi-liquid electron-electron relaxation rate model:

    .. math::

        \tau_{ee}^{-1}(\mathbf{k}; T, \mathbf{u}) =
        \bigl(c_0 + c_1 \ln(\mu/T)\bigr)
        \left(1 + \alpha_1 \frac{\mathbf{u}}{v_F}\cdot\hat{\mathbf{k}}\right)
        \bigl[(\pi T)^2 + \varepsilon^2\bigr]

    where :math:`\varepsilon = E_{\mathbf{k}} - \mathbf{u}\cdot\mathbf{k} - \mu`
    when energy-resolved (:attr:`n_r` > 1), and averaged thermally over
    :math:`-\partial f_{\mathrm{FD}}/\partial \varepsilon` as
    :math:`\tfrac{4}{3}(\pi T)^2` when radially integrated (:attr:`n_r` = 1).
    """

    c0: float  #: Constant log-prefactor offset in D_ee(T)
    c1: float  #: Logarithmic T-dependence slope in D_ee(T)
    alpha1: float  #: Linear drift-direction asymmetry coefficient
    mu: float  #: Equilibrium chemical potential for log(mu / T)
    min_factor: float  #: Positivity floor on angular modulation factor

    def __init__(
        self,
        *,
        fermi_circle: material.FermiCircle,
        c0: float,
        c1: float,
        alpha1: float = 0.0,
        mu: float = np.nan,
        min_factor: float = 1e-3,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize drifted Fermi-liquid scattering model.

        Parameters
        ----------
        c0
            :yaml:`Constant offset c0 in D_ee(T) = c0 + c1 * ln(mu / T).`
        c1
            :yaml:`Logarithmic slope c1 in D_ee(T) = c0 + c1 * ln(mu / T).`
        alpha1
            :yaml:`Linear drift-direction asymmetry coefficient alpha1.`
        mu
            :yaml:`Chemical potential mu entering ln(mu / T).`
            If unspecified, defaults to `kF * vF` for linear dispersion
            (`m_star = inf`) and `0.5 * kF * vF` for parabolic dispersion
            (`m_star = kF / vF`).
        min_factor
            :yaml:`Positivity lower bound on (1 + alpha1 * (u/vF) . k_hat).`
        """
        super().__init__()
        if fermi_circle.T <= 0.0:
            raise InvalidInputException(
                "FermiCircle T must be > 0 when using FermiLiquid scattering"
            )
        if not np.isfinite(mu):
            if np.isinf(fermi_circle.m_star):
                mu = fermi_circle.kF * fermi_circle.vF
            elif np.isclose(fermi_circle.m_star, fermi_circle.kF / fermi_circle.vF):
                mu = 0.5 * fermi_circle.kF * fermi_circle.vF
            else:
                raise InvalidInputException(
                    "Specify mu explicitly in fermi-liquid when m_star is finite"
                )
        if mu <= 0.0:
            raise InvalidInputException(f"mu must be > 0, got {mu}")
        if min_factor <= 0.0:
            raise InvalidInputException(f"min_factor must be > 0, got {min_factor}")
        self.c0 = float(c0)
        self.c1 = float(c1)
        self.alpha1 = float(alpha1)
        self.mu = float(mu)
        self.min_factor = float(min_factor)

    def _save_checkpoint(
        self, cp_path: CheckpointPath, context: CheckpointContext
    ) -> list[str]:
        attrs = cp_path.attrs
        attrs["c0"] = self.c0
        attrs["c1"] = self.c1
        attrs["alpha1"] = self.alpha1
        attrs["mu"] = self.mu
        attrs["min_factor"] = self.min_factor
        return list(attrs.keys())

    @property
    def enabled(self) -> bool:
        return True

    def get_rate(
        self,
        k_hat: torch.Tensor,
        T: torch.Tensor | float,
        u_ov_vF: torch.Tensor,
        eps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute k-resolved relaxation rate 1 / tau_ee(k; T, u)."""
        T_tensor = torch.as_tensor(T, dtype=k_hat.dtype, device=k_hat.device)
        T_safe = T_tensor.clamp(min=1e-12, max=0.99 * self.mu)
        D_T = (self.c0 + self.c1 * torch.log(self.mu / T_safe)).clamp(min=0.0)
        angular = (1.0 + self.alpha1 * (u_ov_vF @ k_hat.T)).clamp(min=self.min_factor)
        if eps is None:
            energy = (4.0 / 3.0) * (np.pi * T_safe).square()
        else:
            energy = (np.pi * T_safe).square() + eps.square()
        return D_T * angular * energy


class ScatteringEE(TreeNode):
    """Pluggable electron-electron relaxation rate model selector."""

    model: Constant | FermiLiquid  #: Selected e-e scattering model

    def __init__(
        self,
        *,
        fermi_circle: material.FermiCircle,
        constant: Constant | dict | None = None,
        fermi_liquid: FermiLiquid | dict | None = None,
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ) -> None:
        """Initialize electron-electron scattering model.

        Parameters
        ----------
        constant
            :yaml:`Empirical constant relaxation time.`
        fermi_liquid
            :yaml:`Drifted 2D Fermi-liquid relaxation rate model.`
        """
        super().__init__()
        self.add_child_one_of(
            "model",
            checkpoint_in,
            TreeNode.ChildOptions(
                "constant", Constant, constant, fermi_circle=fermi_circle
            ),
            TreeNode.ChildOptions(
                "fermi-liquid", FermiLiquid, fermi_liquid, fermi_circle=fermi_circle
            ),
            have_default=True,
        )

    @property
    def enabled(self) -> bool:
        return self.model.enabled

    @property
    def is_constant(self) -> bool:
        return isinstance(self.model, Constant)

    def get_rate(
        self,
        k_hat: torch.Tensor,
        T: torch.Tensor | float,
        u_ov_vF: torch.Tensor,
        eps: torch.Tensor | None = None,
    ) -> torch.Tensor | float:
        """Evaluate e-e relaxation rate for the active model."""
        return self.model.get_rate(k_hat, T, u_ov_vF, eps)
