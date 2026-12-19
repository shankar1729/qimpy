"""Isodensity-cavity solvation model variants."""

from typing import NamedTuple

import torch
import numpy as np

from qimpy import TreeNode, Energy
from qimpy.io import CheckpointPath
from qimpy.grid import FieldR, FieldH
from .. import set_solvent_properties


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
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ):
        super().__init__()
        set_solvent_properties(solvent, LA12_PARAMS, dict(nc=nc, sigma=sigma), self)

    def update_shape(self, n_tilde: FieldH) -> None:
        n = (~n_tilde[0]).data
        eta = np.sqrt(0.5) / self.sigma
        self._n_sign = n.sign()
        self._erfc_arg = eta * (n.abs() / self.nc).log()
        self.shape = FieldR(n_tilde.grid, data=0.5 * torch.erfc(self._erfc_arg))

    def propagate_shape_grad(self, n_tilde: FieldH) -> None:
        assert self.shape.grad is not None
        eta = np.sqrt(0.5) / self.sigma
        prefactor = (
            (-eta / (self.nc * np.sqrt(np.pi))) * self.shape.grad.data * self._n_sign
        )
        exp_arg = -self._erfc_arg * (self._erfc_arg + 1.0 / eta)
        n_tilde.grad[0] += ~FieldR(n_tilde.grid, data=prefactor * torch.exp(exp_arg))

    def update_energy(self, energy: Energy) -> None:
        pass  # purely electrostatic model


class LA12_Params(NamedTuple):
    """Parameters for the LA12 model"""

    nc: float  #: threshold electron density
    sigma: float  #: transition width in log(n)


LA12_PARAMS: dict[str, LA12_Params] = {"H2O": LA12_Params(nc=7e-4, sigma=0.6)}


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
        checkpoint_in: CheckpointPath = CheckpointPath(),
    ):
        super().__init__()
        set_solvent_properties(
            solvent,
            GLSSA13_PARAMS,
            dict(nc=nc, sigma=sigma, cavity_tension=cavity_tension),
            self,
        )
        self.zero_nyquist = zero_nyquist

    # Share cavity definition with LA12 (only differs in fit nc values):
    update_shape = LA12.update_shape
    propagate_shape_grad = LA12.propagate_shape_grad

    def update_energy(self, energy: Energy) -> None:
        """Surface-area based cavitation energy."""
        Dshape = self.shape.gradient(zero_nyquist=self.zero_nyquist)
        surface_density = FieldR(Dshape.grid, data=Dshape.data.norm(dim=0))
        surface_area = surface_density.integral().detach()
        energy["Acavity"] = self.cavity_tension * surface_area
        if self.shape.requires_grad:
            self.shape.grad -= self.cavity_tension * (
                Dshape / surface_density
            ).divergence(zero_nyquist=self.zero_nyquist)


class GLSSA13_Params(NamedTuple):
    """Parameters for the LA12 model"""

    nc: float  #: threshold electron density
    sigma: float  #: transition width in log(n)
    cavity_tension: float  #: Cavitation energy per unit area


GLSSA13_PARAMS: dict[str, GLSSA13_Params] = {
    "H2O": GLSSA13_Params(nc=3.7e-4, sigma=0.6, cavity_tension=5.4e-6),
}
