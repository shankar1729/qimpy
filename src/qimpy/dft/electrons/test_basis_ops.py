from __future__ import annotations
from collections.abc import Callable

import pytest
import torch

from qimpy import dft, rc
from qimpy.grid import FieldH


@pytest.mark.parametrize(
    "variant",
    ["real", "complex", "polarized", "spinorial", "spinorial-polarized"],
)
def test_combined_n_tau_basis_ops(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify coupled n+tau `collect_density` and `apply_potential` vs uncoupled ops."""
    tags = variant.split("-")
    real_wfn = "real" in tags
    spin_polarized = "polarized" in tags
    spinorial = "spinorial" in tags
    system = make_dft_system(
        "D3h_ring",
        a=9.6,
        c=11.0,
        spinorial=spinorial,
        spin_polarized=spin_polarized,
        k_size=(1, 1, 1) if real_wfn else (2, 1, 2),
        ke_cutoff=4.0,
        real_wavefunctions=real_wfn,
        n_bands=16 if spinorial else 10,
        lcao_iterations=0,
        process_grid_shape=(1, 1, -1),
    )
    el = system.electrons
    basis = el.basis
    C = el.C.clone()
    C.randomize(seed=17)
    rng = torch.Generator().manual_seed(23)
    f = torch.rand(el.fillings.f.shape, dtype=torch.double, generator=rng).to(rc.device)

    # Compare coupled (n, tau) collection against separate uncoupled calls:
    coupled = basis.collect_density(C, f, el.need_Mvec, need_tau=True)
    n_ref = basis.collect_density(C, f, el.need_Mvec)[0]
    tau_ref = n_ref.zeros_like()
    for i_dir in range(3):
        C_grad = basis.apply_gradient(C, i_dir)
        tau_ref.add_(basis.collect_density(C_grad, f, el.need_Mvec)[0], alpha=0.5)
    assert torch.allclose(coupled[0].data, n_ref.data, atol=1e-12)
    assert torch.allclose(coupled[1].data, tau_ref.data, atol=1e-12)

    # Compare coupled (V_n, V_tau) application against separate uncoupled calls:
    V_tilde = FieldH(system.grid, shape_batch=(2, el.n_densities))
    V_tilde.randomize(seed=31)
    V_tilde.symmetrize(spin_vector=el.need_Mvec)
    HC_coupled = basis.apply_potential(V_tilde, C)
    HC_ref = basis.apply_potential(V_tilde[0], C)
    for i_dir in range(3):
        HC_ref -= basis.apply_gradient(
            basis.apply_potential(0.5 * V_tilde[1], basis.apply_gradient(C, i_dir)),
            i_dir,
        )
    assert torch.allclose(HC_coupled.coeff, HC_ref.coeff, atol=1e-12)
