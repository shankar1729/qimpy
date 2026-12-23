from __future__ import annotations
from collections.abc import Callable

import pytest
import torch

from qimpy import dft, rc
from qimpy.dft.electrons import WavefunctionTransform
from qimpy.grid import FieldH
from qimpy.lattice import Kmesh


def test_single_k_basis(make_dft_system: Callable[..., dft.System]) -> None:
    """Verify `Basis.single_k` caching, auxiliary groups, and index match."""
    # Build multi-k system and compare single_k cached bases against full Basis:
    system = make_dft_system(
        "Fd3m_diamond",
        k_size=(2, 2, 2),
        use_inversion=False,
        sym_override="identity",
        ke_cutoff=4.0,
        lcao_iterations=0,
    )
    basis = system.electrons.basis
    kpoints = basis.kpoints
    for ik_mine in range(kpoints.division.n_mine):
        ik_global = kpoints.division.i_start + ik_mine
        k = kpoints.k[ik_global]
        basis_k = basis.single_k(k)
        assert basis.single_k(k) is basis_k
        assert basis_k.group.size() == 1
        assert basis_k.kpoints.group.size() == 1
        assert basis_k.grid is basis.grid
        n_k = int(basis.n[ik_mine].item())
        assert int(basis_k.n[0].item()) == n_k
        assert torch.equal(basis_k.iG[0, :n_k], basis.iG[ik_mine, :n_k])
        assert torch.equal(basis_k.fft_index[0, :n_k], basis.fft_index[ik_mine, :n_k])

        # Identity transform handles different n_tot between single-k and multi-k bases:
        xform = WavefunctionTransform(
            system.symmetries, 0, 1, basis_k, 0, basis, ik_mine
        )
        c_src = torch.arange(1, n_k + 1, dtype=torch.double, device=rc.device).to(
            torch.cdouble
        )[None]
        c_out = xform.transform_coeff(c_src)
        assert c_out.shape == (1, basis.n_tot)
        assert torch.equal(c_out[..., :n_k], c_src)
        assert not bool(c_out[..., n_k:].any().item())
        c_buf = torch.ones((1, basis.n_tot), dtype=torch.cdouble, device=rc.device)
        xform.transform_coeff(c_src, c_buf)
        assert torch.equal(c_buf, c_out)


_VARIANTS = [
    ("D4h-nonsymmorphic", False),
    ("Fd3m-spinorial-rel", False),
    ("D3h-spinorial-rel", True),
    ("D4h-uspp", False),
    ("C1-triclinic-polarized", True),
]


@pytest.mark.mpi_skip
@pytest.mark.parametrize("variant, expect_invert", _VARIANTS)
def test_wavefunction_transform(
    make_dft_system: Callable[..., dft.System], variant: str, expect_invert: bool
) -> None:
    """Verify `WavefunctionTransform` preserves O, KE, and full H across symmetries."""
    tags = variant.split("-")
    geom_name = (
        "D4h_nonsymmorphic"
        if "D4h" in tags
        else (
            "Fd3m_diamond"
            if "Fd3m" in tags
            else "D3h_ring" if "D3h" in tags else "C1_triclinic"
        )
    )
    spinorial = "spinorial" in tags
    spin_polarized = "polarized" in tags
    relativistic = "rel" in tags
    ultrasoft = "uspp" in tags
    k_size = (2, 2, 2) if geom_name == "Fd3m_diamond" else (3, 2, 2)

    common = dict(
        symbol="Si" if geom_name == "Fd3m_diamond" else "H",
        spinorial=spinorial,
        spin_polarized=spin_polarized,
        relativistic=relativistic,
        ultrasoft=ultrasoft,
        k_size=k_size,
        ke_cutoff=4.5,
        scf=dict(n_iterations=8),
    )
    # Initialize reduced- and full-BZ systems and align their Kohn-Sham potentials:
    sys_red = make_dft_system(geom_name, use_inversion=True, **common)
    sys_red.run()
    sys_full = make_dft_system(
        geom_name, sym_override="identity", use_inversion=False, **common
    )

    el_red = sys_red.electrons
    el_full = sys_full.electrons
    # Evaluate full-mesh Hamiltonian on the exact symmetrized potential from sys_red:
    el_red.n_tilde.symmetrize(spin_vector=(el_red.n_tilde.data.shape[0] == 4))
    el_red.update_potential(sys_red, requires_grad=True)
    el_full.n_tilde = FieldH(sys_full.grid, data=el_red.n_tilde.data.clone())
    el_full.tau_tilde = FieldH(sys_full.grid, data=el_red.tau_tilde.data.clone())
    el_full.update_potential(sys_full, requires_grad=True)
    el_full.density.set_potential(
        sys_full, FieldH(sys_full.grid, data=el_red.n_tilde.grad.data.clone())
    )

    # Prepare reduced-kpoint kinetic energies and Hamiltonian reference:
    kmesh = el_red.kpoints
    assert isinstance(kmesh, Kmesh)
    i_reduced = kmesh.i_reduced.flatten()
    i_sym_arr = kmesh.i_sym.flatten()
    invert_arr = kmesh.invert.flatten()
    if expect_invert:
        assert int(invert_arr.min().item()) == -1

    ke_red = el_red.C.band_ke()
    H_red = (el_red.C ^ el_red.hamiltonian(el_red.C)).wait()
    n_bands = el_red.C.n_bands()
    eye = torch.eye(n_bands, dtype=torch.cdouble, device=rc.device)[None, None]
    # Verify transform across every k-point in the full BZ:
    for ik_full in range(el_full.kpoints.k.shape[0]):
        ik_red = int(i_reduced[ik_full].item())
        i_sym = int(i_sym_arr[ik_full].item())
        invert = int(invert_arr[ik_full].item())

        # Transform via cached single-k basis:
        basis_sk = el_red.basis.single_k(el_full.kpoints.k[ik_full])
        xform_sk = WavefunctionTransform(
            sys_red.symmetries, i_sym, invert, el_red.basis, ik_red, basis_sk, 0
        )
        C_sk = xform_sk(el_red.C)
        assert torch.allclose(C_sk.band_ke()[:, 0], ke_red[:, ik_red], atol=1e-12)

        # Transform into sys_full for full Hamiltonian and overlap verification:
        xform_full = WavefunctionTransform(
            sys_red.symmetries,
            i_sym,
            invert,
            el_red.basis,
            ik_red,
            el_full.basis,
            ik_full,
        )
        C_dst = el_full.C.zeros_like(n_bands=n_bands)
        xform_full.transform_coeff(el_red.C.coeff[:, ik_red], C_dst.coeff[:, ik_full])
        C_dst._proj_invalidate()
        # Verify skip_index=True + fft_index_dst matches scatter into FFT grid:
        coeff_raw = xform_full.transform_coeff(
            el_red.C.coeff[:, ik_red], skip_index=True
        )
        n_grid = int(torch.prod(torch.tensor(el_full.basis.grid.shape)).item())
        fft_from_full = torch.zeros(
            (n_grid, *C_dst.coeff[:, ik_full].shape[:-1]),
            dtype=torch.cdouble,
            device=rc.device,
        )
        fft_from_skip = torch.zeros_like(fft_from_full)
        fft_from_full[el_full.basis.fft_index[ik_full]] = C_dst.coeff[
            :, ik_full
        ].movedim(-1, 0)
        fft_from_skip[xform_full.fft_index_dst] = coeff_raw.movedim(-1, 0)
        assert torch.equal(fft_from_skip, fft_from_full)
        n_k = int(basis_sk.n[0].item())
        assert torch.allclose(
            C_sk.coeff[:, 0, :, :, :n_k],
            C_dst.coeff[:, ik_full, :, :, :n_k],
            atol=1e-13,
        )

        # Check overlap orthonormality (tests USPP proj invalidation too):
        C_OC = (C_dst ^ C_dst.overlap()).wait()
        assert torch.allclose(C_OC[:, ik_full], eye[0], atol=1e-11)

        # Check full Kohn-Sham Hamiltonian matrix matches reduced k-point:
        H_sub = (C_dst ^ el_full.hamiltonian(C_dst)).wait()
        H_ref = H_red[:, ik_red].conj() if invert == -1 else H_red[:, ik_red]
        assert torch.allclose(H_sub[:, ik_full], H_ref, atol=1e-11)


def test_wavefunction_transform_band_split(
    make_dft_system: Callable[..., dft.System],
) -> None:
    """Verify `WavefunctionTransform` works in `band_division` across MPI ranks."""
    # Construct a band-split wavefunction and target rotated k-point:
    system = make_dft_system(
        "D4h_nonsymmorphic",
        symbol="H",
        k_size=(2, 2, 2),
        use_inversion=True,
        ke_cutoff=4.0,
        lcao_iterations=0,
    )
    el = system.electrons
    basis = el.basis
    kmesh = el.kpoints
    assert isinstance(kmesh, Kmesh)
    C_split = el.C if el.C.band_division else el.C.split_bands().wait()
    k0 = kmesh.k[0]
    basis_k0 = basis.single_k(k0)
    assert basis_k0 is basis.single_k(k0)

    matches = torch.where(kmesh.i_reduced.flatten() == 0)[0]
    ik_full = int(matches[-1].item())
    i_sym = int(kmesh.i_sym.flatten()[ik_full].item())
    invert = int(kmesh.invert.flatten()[ik_full].item())
    rot_inv = torch.linalg.inv(system.symmetries.rot[i_sym]).round()
    k_dst = invert * (k0 @ rot_inv)
    k_dst = k_dst - torch.floor(0.5 + k_dst)
    basis_dst = basis.single_k(k_dst)

    # Compare kinetic energy after symmetry transform on local band slice:
    ke_src = el.C.band_ke()
    b_div = C_split.band_division
    b_slice = slice(None) if b_div is None else slice(b_div.i_start, b_div.i_stop)
    if kmesh.division.is_mine(0):
        ik_mine = 0 - kmesh.division.i_start
        xform = WavefunctionTransform(
            system.symmetries, i_sym, invert, basis, ik_mine, basis_dst, 0
        )
        C_dst = xform(C_split)
        assert C_dst.band_division is C_split.band_division
        ke_dst = (
            C_dst.coeff[:, 0].abs().square().sum(dim=-2) * basis_dst.get_ke()[0]
        ).sum(dim=-1)
        assert torch.allclose(ke_dst, ke_src[:, ik_mine, b_slice], atol=1e-12)
