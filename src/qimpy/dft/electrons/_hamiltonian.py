from __future__ import annotations

from qimpy import dft
from . import Wavefunction


def _hamiltonian(self: dft.electrons.Electrons, C: Wavefunction) -> Wavefunction:
    """Apply electronic Hamiltonian on wavefunction `C`"""
    basis = C.basis
    ions = basis.ions
    HC = basis.apply_ke(C)
    self.density.add_hamiltonian(C, HC)
    # Nonlocal ps:
    HC += C.beta @ (ions.D_eff @ C.proj)

    # DFT+U:
    if self.xc.plus_U:
        HC += self.xc.plus_U.rhoAtom_grad(C)
    return HC
