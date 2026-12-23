from __future__ import annotations
from collections.abc import Callable

import pytest
import torch

from qimpy import dft, rc
from qimpy.conftest import CrystalGeometry
from qimpy.dft.ions import Lowdin, PseudoQuantumNumbers
from qimpy.symmetries import Symmetries


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    "variant",
    [
        "complex",
        "polarized",
        "spinorial",
        "spinorial-polarized",
        "spinorial-rel",
        "spinorial-polarized-rel",
    ],
)
def test_lowdin_symmetries(
    make_dft_system: Callable[..., dft.System], variant: str
) -> None:
    """Verify Lowdin.analyze symmetrizes Q and M cleanly in a real plane-wave basis."""
    tags = variant.split("-")
    spinorial = "spinorial" in tags
    spin_polarized = "polarized" in tags
    relativistic = "rel" in tags
    system = make_dft_system(
        "D3h_ring",
        a=6.0,
        c=8.0,
        relativistic=relativistic,
        spinorial=spinorial,
        spin_polarized=spin_polarized,
        ke_cutoff=4.0,
        k_size=(2, 2, 2),
        n_bands=16 if spinorial else 10,
    )
    sym = system.symmetries
    assert sym.n_sym >= 6

    # Create random wavefunctions and occupations on the reduced k-mesh:
    C = system.electrons.C.clone()
    C.randomize()
    rng = torch.Generator().manual_seed(17)
    f = torch.rand(
        (
            system.electrons.n_spins,
            system.electrons.kpoints.division.n_mine,
            C.n_bands(),
        ),
        dtype=torch.double,
        generator=rng,
    ).to(rc.device)

    # Compute raw (IBZ) vs symmetry-reduced Lowdin Q and M:
    lowdin = Lowdin(C)
    Q_raw, M_raw = lowdin.analyze(f, spin_polarized)
    Q_sym, M_sym = lowdin.analyze(f, spin_polarized, sym)

    # Equivalent atoms share identical symmetrized Lowdin charges:
    assert not torch.allclose(Q_raw[0], Q_raw[1])
    assert torch.allclose(Q_sym[sym.position_map], Q_sym[None], atol=1e-13)
    assert torch.allclose(Q_sym.mean(), Q_raw.mean(), atol=1e-13)

    # Verify polarization/spinor magnetic moments obey pseudovector symmetry:
    if not spin_polarized:
        assert M_sym is None
    elif spinorial:
        assert M_raw is not None and M_sym is not None
        assert M_raw[:, :2].abs().max() > 1e-4  # IBZ alone leaves spurious Mx, My
        assert M_sym[:, :2].abs().max() < 1e-13  # z-rotation symmetry cancels Mx, My
        rot_cart = sym.rot_cart
        rot_spin = rot_cart * torch.linalg.det(rot_cart).view(-1, 1, 1)
        assert torch.allclose(
            M_sym[sym.position_map] @ rot_spin, M_sym[None], atol=1e-12
        )
    else:
        assert M_raw is not None and M_sym is not None and M_sym.ndim == 1
        assert torch.allclose(M_sym[sym.position_map], M_sym[None], atol=1e-13)


@pytest.mark.mpi_skip
def test_lowdin_rho_symmetrization_equiv() -> None:
    """Verify symmetrizing atomic density matrix Rho agrees with (Q, M) symmetrization."""
    geom = CrystalGeometry.build("D3h_ring", a=6.0, c=8.0)
    sym = Symmetries(lattice=geom.lattice, labeled_positions=geom.labeled_positions)
    rot_cart = sym.rot_cart
    rot_spin = rot_cart * torch.linalg.det(rot_cart).view(-1, 1, 1)

    rng = torch.Generator().manual_seed(11)
    # Compare collinear and relativistic orbital configurations:
    pqn_configs = [
        (torch.tensor([0, 1, 2], device=rc.device), None),
        (
            torch.tensor([0, 1, 1, 2, 2], device=rc.device),
            torch.tensor([0.5, 0.5, 1.5, 1.5, 2.5], device=rc.device),
        ),
    ]
    for ls, js in pqn_configs:
        pqn = PseudoQuantumNumbers(ls, js)
        pauli = pqn.pauli_expectation()
        n_orb = pauli.shape[1]
        A = torch.randn((3, n_orb, n_orb), dtype=torch.cdouble, generator=rng).to(
            rc.device
        )
        Rho_raw = A @ A.adjoint()

        # Path 1: compute raw (N, Mvec), then symmetrize as scalar + pseudovector:
        obs_raw = torch.einsum("iab, dba -> id", Rho_raw, pauli).real
        N_sym = obs_raw[:, 0][sym.position_map].mean(dim=0)
        M_sym = (obs_raw[:, 1:][sym.position_map] @ rot_spin).mean(dim=0)

        # Path 2: symmetrize each (n, l) shell block of Rho_raw first, then trace with Pauli:
        Rho_sym = torch.zeros_like(Rho_raw)
        if pqn.is_relativistic:
            order = (100 * pqn.ns + 10 * pqn.ls + pqn.j).argsort(stable=True)
            i_start = 0
            while i_start < n_orb:
                l_cur = int(pqn.ls[order[i_start]].item())
                block_idx = order[i_start : i_start + 2 * (2 * l_cur + 1)]
                Rho_block_sym = sym.symmetrize_spherical(
                    Rho_raw[:, block_idx][:, :, block_idx],
                    slice(None),
                    l_cur,
                    spinor=True,
                    relativistic=True,
                )
                Rho_sym[:, block_idx[:, None], block_idx[None, :]] = Rho_block_sym
                i_start += 2 * (2 * l_cur + 1)
        else:
            i_start = 0
            for l_tensor in ls:
                l_cur = int(l_tensor.item())
                block_len = 2 * (2 * l_cur + 1)
                sl = slice(i_start, i_start + block_len)
                Rho_sym[:, sl, sl] = sym.symmetrize_spherical(
                    Rho_raw[:, sl, sl],
                    slice(None),
                    l_cur,
                    spinor=True,
                    relativistic=False,
                )
                i_start += block_len

        # Compare Pauli observables between both paths:
        obs_from_rho = torch.einsum("iab, dba -> id", Rho_sym, pauli).real
        assert torch.allclose(obs_from_rho[:, 0], N_sym, atol=1e-12)
        assert torch.allclose(obs_from_rho[:, 1:], M_sym, atol=1e-12)
