"""Tests for `qimpy.interfaces` checkpoint readers, XSF export, and X3D viewer."""

from __future__ import annotations
from importlib import resources
import lzma
from pathlib import Path
import sys
import types

import h5py
import numpy as np
import pytest

from qimpy import dft, rc
from qimpy.io import Unit
from ._checkpoint import (
    align_field_to_solute,
    prepare_solute_geometry,
    read_field,
    read_orbital,
)
from .xsf import write_xsf
from .x3d import Contour, read_checkpoint, view_checkpoint


@pytest.fixture
def h_pseudo(tmp_path: Path) -> str:
    """Decompress packaged H norm-conserving pseudopotential into `tmp_path`."""
    pkg = resources.files("qimpy.dft.ions.test_pseudos")
    out_path = tmp_path / "H.pbe-nc.upf"
    out_path.write_bytes(lzma.decompress((pkg / "H.pbe-nc.upf.xz").read_bytes()))
    return str(out_path)


def _run_dft_checkpoint(
    path: Path,
    pseudo: str,
    *,
    periodic: tuple[bool, bool, bool],
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    real_wavefunctions: bool = False,
    spin_polarized: bool = False,
    M: float = 0.0,
    fluid: dict | None = None,
    coords: list | None = None,
) -> dft.System:
    """Create, converge a minimal DFT system, and save an end checkpoint."""
    a = 8.0
    if coords is None:
        coords = [["H", *center]]
    system = dft.System(
        lattice=dict(
            system=dict(name="cubic", a=a),
            periodic=periodic,
            center=center,
        ),
        ions=dict(
            pseudopotentials=[pseudo],
            fractional=True,
            coordinates=coords,
        ),
        electrons=dict(
            spin_polarized=spin_polarized,
            xc=dict(functional="lda_pz"),
            basis=dict(
                ke_cutoff=6.0,
                real_wavefunctions=real_wavefunctions,
            ),
            fillings=dict(M=M, n_bands=2),
            scf=dict(n_iterations=8, energy_threshold=1e-6),
        ),
        fluid=fluid,
        checkpoint=str(path),
    )
    system.run()
    return system


@pytest.mark.parametrize("real_wfn", [False, True])
def test_read_orbital_and_spin(
    tmp_path: Path,
    h_pseudo: str,
    real_wfn: bool,
) -> None:
    """Verify real-space orbital FFT reconstruction matches density & normalization."""
    if rc.n_procs > 1:
        pytest.skip("Interface checkpoint tests run serially.")
    cp_path = tmp_path / f"h_{real_wfn}.h5"
    coords = (
        [["H", 0.0, 0.0, -0.1], ["H", 0.0, 0.0, +0.1]]
        if real_wfn
        else [["H", 0.0, 0.0, 0.0]]
    )
    system = _run_dft_checkpoint(
        cp_path,
        h_pseudo,
        periodic=(True, True, True),
        real_wavefunctions=real_wfn,
        spin_polarized=(not real_wfn),
        M=(0.0 if real_wfn else 1.0),
        coords=coords,
    )
    with h5py.File(cp_path, "r") as h5_file:
        shape_wfn = tuple(
            int(s) for s in h5_file["electrons/basis/grid"].attrs["shape"]
        )
        dV_wfn = system.lattice.volume / float(np.prod(shape_wfn))
        n_reconstructed = np.zeros(shape_wfn, dtype=float)
        n_spins = 1 if real_wfn else 2
        f = np.asarray(h5_file["electrons/fillings/f"][:], dtype=float)
        w_spin = 2.0 / n_spins

        for i_spin in range(n_spins):
            psi_sq = read_orbital(h5_file, spin=i_spin, k=0, band=0, part="density")
            assert np.isclose(psi_sq.sum() * dV_wfn, 1.0, atol=1e-10)
            psi_real = read_orbital(h5_file, spin=i_spin, k=0, band=0, part="real")
            if real_wfn:
                assert np.allclose(psi_real**2, psi_sq, atol=1e-12)
                assert np.allclose(
                    read_orbital(h5_file, spin=i_spin, k=0, band=0, part="imag"),
                    0.0,
                    atol=1e-14,
                )
            else:
                # Non-degenerate ground state at Gamma is real up to global gauge phase:
                assert np.allclose(psi_real**2, psi_sq, atol=1e-10)
            for i_band in range(f.shape[2]):
                orb_sq = read_orbital(
                    h5_file, spin=i_spin, k=0, band=i_band, part="density"
                )
                n_reconstructed += w_spin * f[i_spin, 0, i_band] * orb_sq

        n_expected = 2.0 if real_wfn else 1.0
        assert np.allclose(n_reconstructed.sum() * dV_wfn, n_expected, atol=1e-10)
        field_orb = read_field(h5_file, "orbital[0,0,0]:density")
        assert np.allclose(
            field_orb.data,
            read_orbital(h5_file, spin=0, k=0, band=0, part="density"),
            atol=1e-12,
        )

        xsf_orb = tmp_path / f"orb_{real_wfn}.xsf"
        write_xsf(str(cp_path), str(xsf_orb), dataset_symbol="orbital[0]")
        text = xsf_orb.read_text()
        assert "BEGIN_DATAGRID_3D_orbital[0]" in text
        if not real_wfn:
            field_nup = read_field(h5_file, "n_up")
            field_ndn = read_field(h5_file, "n_dn")
            field_n = read_field(h5_file, "n")
            assert np.allclose(
                field_nup.data + field_ndn.data, field_n.data, atol=1e-12
            )
            field_M = read_field(h5_file, "M")
            assert np.allclose(
                field_nup.data - field_ndn.data, field_M.data, atol=1e-12
            )


def test_embedded_fluid_xsf_and_centering(
    tmp_path: Path,
    h_pseudo: str,
) -> None:
    """Verify embedded fluid fields align atoms accurately in XSF with/without centering."""
    if rc.n_procs > 1:
        pytest.skip("Interface checkpoint tests run serially.")
    cp_path = tmp_path / "h2_solv.h5"
    _run_dft_checkpoint(
        cp_path,
        h_pseudo,
        periodic=(False, False, False),
        center=(0.25, 0.25, 0.25),
        coords=[["H", 0.25, 0.25, 0.15], ["H", 0.25, 0.25, 0.35]],
        fluid=dict(
            solvent="H2O",
            linear=dict(n_iterations=25),
            save=dict(end=["phi", "shape", "rho_bound"]),
        ),
    )

    with h5py.File(cp_path, "r") as h5_file:
        f_shape = read_field(h5_file, "fluid/shape")
        assert f_shape.is_fluid
        shape_small = np.asarray(h5_file["grid"].attrs["shape"], dtype=int)
        assert f_shape.data.shape == tuple(2 * shape_small)
        (
            Rbasis_sol,
            pos_disp,
            _,
            periodic,
            center_sol,
            shape_sol,
            shift_frac_sol,
            wrap_axes,
        ) = prepare_solute_geometry(h5_file, center=True)
        aligned = align_field_to_solute(
            h5_file,
            "fluid/shape",
            Rbasis_sol,
            shape_sol,
            periodic,
            center_sol,
            shift_frac_sol,
            wrap_axes,
        )
        assert np.allclose(pos_disp.mean(axis=0), [0.5, 0.5, 0.5], atol=1e-5)
        mid = tuple(s // 2 for s in aligned.data.shape)
        assert aligned.data[mid] < 0.1
        # Short alias without 'fluid/' prefix also resolves:
        assert np.allclose(
            read_field(h5_file, "rho_bound").data,
            read_field(h5_file, "fluid/rho_bound").data,
        )

    xsf_fluid = tmp_path / "fluid_centered.xsf"
    write_xsf(str(cp_path), str(xsf_fluid), dataset_symbol="fluid/shape", center=True)
    lines = xsf_fluid.read_text().splitlines()
    to_ang = Unit.convert(1, "Angstrom").value
    # PRIMVEC and PRIMCOORD stay on the solute box (8 a0, centered midpoint at 4 a0):
    primvec_vals = [float(x) for x in lines[2].split()]
    assert np.isclose(primvec_vals[0], 8.0 * to_ang, atol=1e-5)
    pos1 = np.array([float(x) for x in lines[7].split()[1:]])
    pos2 = np.array([float(x) for x in lines[8].split()[1:]])
    assert np.allclose(0.5 * (pos1 + pos2), [4.0 * to_ang] * 3, atol=1e-4)
    # DATAGRID_3D origin and spanning vectors carry the centered 16 a0 fluid box offset by -4 a0:
    origin_vals = [float(x) for x in lines[13].split()]
    span_x_vals = [float(x) for x in lines[14].split()]
    assert np.allclose(origin_vals, [-4.0 * to_ang] * 3, atol=1e-4)
    assert np.isclose(span_x_vals[0], 16.0 * to_ang, atol=1e-5)

    # Without center=True, PRIMCOORD stays at raw center=0.25 (2 a0) and DATAGRID origin is -6 a0:
    xsf_raw = tmp_path / "fluid_raw.xsf"
    write_xsf(str(cp_path), str(xsf_raw), dataset_symbol="fluid/shape", center=False)
    lines_raw = xsf_raw.read_text().splitlines()
    raw_pos1 = np.array([float(x) for x in lines_raw[7].split()[1:]])
    raw_pos2 = np.array([float(x) for x in lines_raw[8].split()[1:]])
    assert np.allclose(0.5 * (raw_pos1 + raw_pos2), [2.0 * to_ang] * 3, atol=1e-4)
    assert np.allclose(
        [float(x) for x in lines_raw[13].split()], [-6.0 * to_ang] * 3, atol=1e-4
    )


def _install_mock_skimage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install lightweight mock `skimage.measure` for unit-testing `x3d` without skimage."""
    skimage_mod = types.ModuleType("skimage")
    skimage_measure = types.ModuleType("skimage.measure")

    def _marching_cubes(
        field: np.ndarray, level: float, allow_degenerate: bool = False
    ):
        idx = np.argwhere(field >= level).mean(axis=0)
        verts = np.array([idx, idx + 0.5, idx - 0.5], dtype=float)
        faces = np.array([[0, 1, 2]], dtype=int)
        return verts, faces, None, None

    skimage_measure.marching_cubes = _marching_cubes  # type: ignore[attr-defined]
    skimage_mod.measure = skimage_measure  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "skimage", skimage_mod)
    monkeypatch.setitem(sys.modules, "skimage.measure", skimage_measure)


def test_x3d_viewer_mixed_solute_and_embedded_fluid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    h_pseudo: str,
) -> None:
    """Verify `read_checkpoint` and `x3d_view` align mixed solute + fluid contours."""
    if rc.n_procs > 1:
        pytest.skip("Interface checkpoint tests run serially.")
    _install_mock_skimage(monkeypatch)
    cp_path = tmp_path / "h2_x3d.h5"
    _run_dft_checkpoint(
        cp_path,
        h_pseudo,
        periodic=(False, False, False),
        center=(0.25, 0.25, 0.25),
        coords=[["H", 0.25, 0.25, 0.15], ["H", 0.25, 0.25, 0.35]],
        fluid=dict(
            solvent="H2O",
            linear=dict(n_iterations=25),
            save=dict(end=["phi", "shape", "rho_bound"]),
        ),
    )

    contours_n = [Contour("n", level=0.02, color=(0.0, 0.7, 1.0, 0.6))]
    atoms_n = read_checkpoint(str(cp_path), contours=contours_n)
    contours = [
        Contour("n", level=0.02, color=(0.0, 0.7, 1.0, 0.6)),
        Contour("fluid/shape", level=0.5, color=(1.0, 0.5, 0.0, 0.4)),
    ]
    atoms = read_checkpoint(str(cp_path), contours=contours)
    to_ang = Unit.convert(1, "Angstrom").value
    # Atoms and cell always stay in the original solute box (8 a0) regardless of contours:
    assert np.allclose(np.diag(atoms.get_cell()), 8.0 * to_ang, atol=1e-5)
    assert np.allclose(atoms.positions.mean(axis=0), [4.0 * to_ang] * 3, atol=1e-4)
    assert np.allclose(atoms.get_cell(), atoms_n.get_cell(), atol=1e-12)
    assert np.allclose(atoms.positions, atoms_n.positions, atol=1e-12)
    # Solute contour aligns directly to the solute cell; embedded fluid box (16 a0) is centered on it:
    assert contours[0].origin is not None and np.allclose(
        contours[0].origin, 0.0, atol=1e-12
    )
    assert contours[1].cell is not None and np.allclose(
        np.diag(contours[1].cell), 16.0 * to_ang, atol=1e-5
    )
    assert contours[1].origin is not None and np.allclose(
        contours[1].origin, [-4.0 * to_ang] * 3, atol=1e-4
    )

    # With center=False, atoms stay at exact original coordinates (center=0.25 -> 2.0 a0):
    fluid_unshifted = [Contour("fluid/shape", level=0.5, color=(1.0, 0.5, 0.0, 0.4))]
    atoms_raw = read_checkpoint(str(cp_path), contours=fluid_unshifted, center=False)
    assert np.allclose(atoms_raw.positions.mean(axis=0), [2.0 * to_ang] * 3, atol=1e-4)
    assert fluid_unshifted[0].origin is not None
    assert np.allclose(fluid_unshifted[0].origin, [-6.0 * to_ang] * 3, atol=1e-4)

    html_raw = view_checkpoint(
        str(cp_path),
        contours=[Contour("n", level=0.02, color=(0.0, 0.7, 1.0, 0.6))],
        iframe=False,
    )._repr_html_()
    assert (
        "<X3D>" in html_raw
        and "<Sphere" in html_raw
        and "<IndexedFaceSet" in html_raw
        and "cdn.jsdelivr.net/npm/x3dom@1.8.3/x3dom.js" in html_raw
    )
    html_iframe = view_checkpoint(
        str(cp_path),
        contours=[Contour("n", level=0.02, color=(0.0, 0.7, 1.0, 0.6))],
    )._repr_html_()
    assert '<iframe srcdoc="' in html_iframe


def test_x3d_surface_nets_unmocked(
    tmp_path: Path,
    h_pseudo: str,
) -> None:
    """Verify `view_checkpoint` generates valid X3D contours unmocked via Surface Nets."""
    if rc.n_procs > 1:
        pytest.skip("Interface checkpoint tests run serially.")
    cp_path = tmp_path / "h2_sn.h5"
    _run_dft_checkpoint(
        cp_path,
        h_pseudo,
        periodic=(False, False, False),
        center=(0.0, 0.0, 0.0),
        coords=[["H", 0.0, 0.0, -0.1], ["H", 0.0, 0.0, 0.1]],
    )
    html_raw = view_checkpoint(
        str(cp_path),
        contours=[Contour("n", level=0.02, color=(0.0, 0.7, 1.0, 0.6))],
        iframe=False,
    )._repr_html_()
    assert "<IndexedFaceSet solid='false' coordIndex='" in html_raw
    assert "<Coordinate point='" in html_raw


def test_slab_fluid_and_animated_xsf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    h_pseudo: str,
) -> None:
    """Verify 2D slab (`periodic=(True, True, False)`) X3D/XSF and animated XSF."""
    if rc.n_procs > 1:
        pytest.skip("Interface checkpoint tests run serially.")
    _install_mock_skimage(monkeypatch)
    cp_path = tmp_path / "h2_slab.h5"
    system = dft.System(
        lattice=dict(
            system=dict(name="cubic", a=8.0),
            periodic=(True, True, False),
            center=(0.0, 0.0, 0.25),
        ),
        ions=dict(
            pseudopotentials=[h_pseudo],
            fractional=True,
            coordinates=[["H", 0.0, 0.0, 0.15], ["H", 0.0, 0.0, 0.35]],
        ),
        electrons=dict(
            xc=dict(functional="lda_pz"),
            basis=dict(ke_cutoff=6.0),
            fillings=dict(n_bands=2),
            scf=dict(n_iterations=8, energy_threshold=1e-6),
        ),
        geometry=dict(relax=dict(n_iterations=1)),
        fluid=dict(
            solvent="H2O",
            linear=dict(n_iterations=25),
            save=dict(end=["phi", "shape"]),
        ),
        checkpoint=str(cp_path),
    )
    system.run()

    contours = [Contour("fluid/shape", level=0.5, color=(1.0, 0.5, 0.0, 0.4))]
    atoms = read_checkpoint(str(cp_path), contours=contours)
    to_ang = Unit.convert(1, "Angstrom").value
    assert np.allclose(np.diag(atoms.get_cell()), [8.0 * to_ang] * 3, atol=1e-5)
    # Only non-periodic z is centered to 0.5 * Lz = 4.0 a0; periodic x, y stay at 0:
    assert np.allclose(
        atoms.positions.mean(axis=0), [0.0, 0.0, 4.0 * to_ang], atol=1e-4
    )
    assert contours[0].cell is not None
    assert np.allclose(
        np.diag(contours[0].cell),
        [8.0 * to_ang, 8.0 * to_ang, 16.0 * to_ang],
        atol=1e-5,
    )
    assert contours[0].origin is not None
    assert np.allclose(contours[0].origin, [0.0, 0.0, -4.0 * to_ang], atol=1e-4)

    axsf_path = tmp_path / "h2_slab.axsf"
    write_xsf(str(cp_path), str(axsf_path), animated=True)
    axsf_text = axsf_path.read_text()
    assert "ANIMSTEPS " in axsf_text and "PRIMCOORD 1" in axsf_text

    # Animated X3D trajectory on the same relaxed checkpoint:
    frames = read_checkpoint(str(cp_path), animated=True)
    assert isinstance(frames, list) and len(frames) >= 2
    anim_html = view_checkpoint(str(cp_path), animated=True, iframe=False)._repr_html_()
    assert "<TimeSensor" in anim_html
    assert "<PositionInterpolator" in anim_html
    assert "<ROUTE " in anim_html
    assert "<CoordinateInterpolator" not in anim_html
    with pytest.raises(ValueError, match="Contours are not supported"):
        view_checkpoint(
            str(cp_path),
            contours=[Contour("n", 0.02, (0, 0.5, 1, 0.5))],
            animated=True,
        )

    # Verify movable lattice animates cell coordinates via CoordinateInterpolator too:
    frames[1].cell = frames[1].cell * 1.1
    from .x3d import x3d_view

    movable_html = x3d_view(frames, iframe=False)._repr_html_()
    assert "<CoordinateInterpolator DEF='cell_interp'" in movable_html


def test_bandstructure_ylim_and_multi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `--ylim` / `--relative-to-mu` and multi-file comparison in bandstructure."""
    if rc.n_procs > 1:
        pytest.skip("Interface bandstructure test runs serially.")
    import matplotlib
    import matplotlib.pyplot as plt
    from .bandstructure import plot as plot_bands

    matplotlib.use("Agg", force=True)
    monkeypatch.setattr(plt, "show", lambda: None)

    cp_files: list[str] = []
    for idx, gap in enumerate((0.02, 0.04, 0.06)):
        path = tmp_path / f"bands_{idx}.h5"
        cp_files.append(str(path))
        with h5py.File(path, "w") as f:
            k_len = np.linspace(0.0, 1.0, 5)
            eig = np.zeros((1, 5, 4), dtype=float)
            eig[0, :, 0] = -1.5  # semi-core band to verify ylim suppresses split axis
            eig[0, :, 1] = 0.2 - 0.1 * k_len
            eig[0, :, 2] = 0.2 + gap + 0.1 * k_len
            eig[0, :, 3] = 0.5 + 0.1 * k_len
            f.create_dataset("/electrons/eig", data=eig)
            g_k = f.create_group("/electrons/kpoints")
            g_k.attrs["variant_name"] = "k-path"
            g_k.create_dataset("k_length", data=k_len)
            g_k.create_dataset("labels", data=np.bytes_(r"$\Gamma$,X"))
            g_k.create_dataset("label_indices", data=np.array([0, 4]))
            g_fill = f.create_group("/electrons/fillings")
            g_fill.attrs["mu"] = 0.2 + 0.5 * gap

    out_png = tmp_path / "compare.png"
    plot_bands(
        cp_files,
        str(out_png),
        plot_labels=["m0", "m1", "m2"],
        units="eV",
        relative_to_mu=True,
        ylim=(-3.0, 3.0),
    )
    assert out_png.exists() and out_png.stat().st_size > 0
    axes = plt.gcf().axes
    assert len(axes) == 1
    assert np.allclose(axes[0].get_ylim(), (-3.0, 3.0))
    plt.close("all")

    with pytest.raises(ValueError, match="ymin < ymax"):
        plot_bands(cp_files[:1], str(out_png), None, "eV", ylim=(2.0, 1.0))
