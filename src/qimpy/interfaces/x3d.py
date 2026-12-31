"""Interactive 3D X3D notebook visualization for QimPy checkpoints."""

from __future__ import annotations
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import html
from io import StringIO
import sys
from typing import Any

import h5py
import numpy as np

from qimpy.dft.ions.symbols import ATOMIC_NUMBERS
from qimpy.io import Unit
from ._atom_data import get_atom_appearance
from ._checkpoint import align_field_to_solute, prepare_solute_geometry, to_angstrom
from ._isosurface import surface_nets


class _HTMLFallback:
    """Minimal notebook HTML wrapper when `IPython.display.HTML` is unavailable."""

    def __init__(self, data: str) -> None:
        self.data = data

    def _repr_html_(self) -> str:
        return self.data


def _make_html(markup: str) -> Any:
    try:
        from IPython.display import HTML

        return HTML(markup)
    except ImportError:
        return _HTMLFallback(markup)


@dataclass
class Atom:
    """Single atom entry compatible with ASE `Atom` attributes used by :func:`x3d_view`."""

    symbol: str
    number: int
    position: np.ndarray


class Structure:
    """Lightweight atomic structure container compatible with `ase.Atoms` for X3D views."""

    symbols: list[str]
    numbers: np.ndarray
    positions: np.ndarray  #: Cartesian positions `(n_ions, 3)` in Angstroms
    cell: np.ndarray  #: Lattice vectors `(3, 3)` as rows in Angstroms
    pbc: tuple[bool, bool, bool]

    def __init__(
        self,
        symbols: Sequence[str],
        positions: np.ndarray,
        cell: np.ndarray,
        pbc: tuple[bool, bool, bool] = (True, True, True),
    ) -> None:
        self.symbols = list(symbols)
        self.numbers = np.array(
            [ATOMIC_NUMBERS.get(sym, 0) for sym in self.symbols], dtype=int
        )
        self.positions = np.asarray(positions, dtype=float)
        self.cell = np.asarray(cell, dtype=float)
        self.pbc = tuple(bool(x) for x in pbc)  # type: ignore[assignment]

    def get_cell(self) -> np.ndarray:
        """Return `(3, 3)` lattice matrix with vectors in rows [Angstrom]."""
        return self.cell

    def __len__(self) -> int:
        return len(self.symbols)

    def __iter__(self) -> Iterator[Atom]:
        for sym, num, pos in zip(self.symbols, self.numbers, self.positions):
            yield Atom(sym, int(num), pos)


@dataclass
class Contour:
    """Isosurface specification for :func:`read_checkpoint` and :func:`x3d_view`."""

    name: str  #: Checkpoint field specifier (e.g. `'n'`, `'fluid/rho_bound'`, `'orbital[0]'`)
    level: float  #: Contour isosurface value
    color: Sequence[float]  #: RGBA color + opacity `(r, g, b, alpha)` in `[0, 1]`
    field: np.ndarray | None = None  #: Populated 3D scalar field
    cell: np.ndarray | None = None  #: Optional `(3, 3)` lattice rows [Angstrom]
    origin: np.ndarray | None = (
        None  #: Optional `(3,)` Cartesian origin offset [Angstrom]
    )


def read_checkpoint(
    checkpoint_file: str,
    contours: Sequence[Contour] | None = None,
    *,
    center: bool | Sequence[bool] = True,
) -> Structure:
    """Read atomic structure and optional scalar contour fields from a QimPy checkpoint.

    The returned :class:`Structure` always uses the original solute unit cell and
    atomic geometry regardless of which electronic, orbital, or fluid contours are
    requested. Any embedded fluid contours on an expanded cell are centered onto
    `lattice.center` inside the solute box so fluid and electron surfaces align cleanly.

    Parameters
    ----------
    checkpoint_file
        Path to QimPy HDF5 checkpoint file.
    contours
        Optional sequence of :class:`Contour` specs whose `field`, `cell`, and
        `origin` are populated in place.
    center
        Shift non-periodic directions so `lattice.center` sits at fractional `0.5`
        of the solute box (`True`, default), keeping non-periodic solute isosurfaces
        unbroken at box boundaries; set to `False` or per-axis booleans `(cx, cy, cz)`
        to leave atomic coordinates and solute grids unshifted.
    """
    to_ang = Unit.convert(1, "Angstrom").value
    with h5py.File(checkpoint_file, "r") as h5_file:
        (
            Rbasis_sol,
            pos_disp,
            symbols,
            periodic,
            center_sol,
            shape_sol,
            shift_frac_sol,
            wrap_axes,
        ) = prepare_solute_geometry(h5_file, center=center)

        if contours is not None:
            for contour in contours:
                aligned = align_field_to_solute(
                    h5_file,
                    contour.name,
                    Rbasis_sol,
                    shape_sol,
                    periodic,
                    center_sol,
                    shift_frac_sol,
                    wrap_axes,
                )
                contour.field = aligned.data
                contour.cell = (aligned.Rbasis * to_ang).T
                contour.origin = aligned.origin * to_ang

        lattice_ang, positions_ang = to_angstrom(Rbasis_sol, pos_disp)
        return Structure(
            symbols.tolist(),
            positions=positions_ang,
            cell=lattice_ang.T,
            pbc=periodic,
        )


def x3d_view(
    atoms: Any,
    repeat: Sequence[int] = (1, 1, 1),
    contours: Sequence[Contour] | None = None,
    *,
    iframe: bool = True,
    height: int = 480,
) -> Any:
    """Render interactive X3D notebook HTML for `atoms` (`Structure` or `ase.Atoms`).

    When `iframe` is True (default), wraps the scene document in an
    `<iframe srcdoc=...>` so X3DOM initializes reliably inside JupyterLab and
    multiple notebook cells stay isolated. Set `iframe=False` to return raw
    standalone HTML directly.
    """
    output = StringIO()
    output.write("""
        <!DOCTYPE html>
        <html><head><title>QimPy 3D visualization</title>
        <link rel="stylesheet" type="text/css" href="https://cdn.jsdelivr.net/npm/x3dom@1.8.3/x3dom.css"/>
        <script type="text/javascript" src="https://cdn.jsdelivr.net/npm/x3dom@1.8.3/x3dom.js"></script>
        <style>
          html, body, x3d { width: 100%; height: 100%; margin: 0; padding: 0; overflow: hidden; }
        </style>
        </head>
        <body><X3D><Scene>
        """)

    atom_numbers = {int(atom.number) for atom in atoms}
    atom_shapes = {}
    for atom_number in atom_numbers:
        radius, (r, g, b) = get_atom_appearance(atom_number)
        atom_shapes[atom_number] = f"""
            <Shape>
            <Appearance>
            <Material diffuseColor="{r:.3f} {g:.3f} {b:.3f}" specularColor="0.5 0.5 0.5"/>
            </Appearance>
            <Sphere radius="{radius:.2f}"/>
            </Shape>
            """

    RbasisT = np.array(atoms.get_cell())
    offsets1d = [np.arange(repeat_i) - ((repeat_i - 1) // 2) for repeat_i in repeat]
    offsets = np.array(np.meshgrid(*offsets1d, indexing="ij")).reshape(3, -1).T
    offsets_cart = offsets @ RbasisT

    pos_arr: list[np.ndarray] = []
    for offset_cart in offsets_cart:
        for atom in atoms:
            pos = atom.position + offset_cart
            x, y, z = pos
            output.write(f"""
                <Transform translation="{x:.2f} {y:.2f} {z:.2f}">
                {atom_shapes[int(atom.number)]}
                </Transform>
                """)
            pos_arr.append(pos)

    verts = (
        np.array(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")).reshape(3, -1).T
    )
    verts_cart = verts @ RbasisT
    output.write(f"""
        <Shape>
        <Appearance><Material diffuseColor='0 0 0' specularColor='0 0 0'/></Appearance>
        <IndexedLineSet coordIndex='0 1 3 2 0 -1 4 5 7 6 4 -1 0 4 -1 1 5 -1 2 6 -1 3 7 -1'>
        <Coordinate point='{np.array2string(verts_cart.flatten())[1:-1]}'/>
        </IndexedLineSet>
        </Shape>
        """)

    all_points = np.vstack((np.array(pos_arr), verts_cart)) if pos_arr else verts_cart
    bbox_min = all_points.min(axis=0)
    bbox_max = all_points.max(axis=0)

    if contours is not None:
        try:
            from skimage import measure

            def _marching_mesh(
                field: np.ndarray, level: float
            ) -> tuple[np.ndarray, np.ndarray]:
                verts_m, faces_m, _, _ = measure.marching_cubes(
                    field, level, allow_degenerate=False
                )
                return verts_m, faces_m

        except ImportError:
            _marching_mesh = surface_nets

        np.set_printoptions(
            linewidth=100, precision=5, suppress=True, threshold=sys.maxsize
        )
        for contour in contours:
            assert contour.field is not None
            field_min = float(contour.field.min())
            field_max = float(contour.field.max())
            if not (field_min < contour.level < field_max):
                raise ValueError(
                    f"Contour level must be between {field_min} and {field_max} "
                    f"for '{contour.name}'"
                )
            verts_mesh, faces = _marching_mesh(contour.field, contour.level)
            dx = 1.0 / np.array(contour.field.shape, dtype=float)
            cell_ang = RbasisT if (contour.cell is None) else np.asarray(contour.cell)
            origin_ang = (
                np.zeros(3, dtype=float)
                if (contour.origin is None)
                else np.asarray(contour.origin)
            )
            verts_cart = (verts_mesh * dx[None]) @ cell_ang + origin_ang[None, :]
            r, g, b, alpha = contour.color
            index_str = np.array2string(
                np.hstack((faces, np.full((faces.shape[0], 1), -1))).flatten()
            )[1:-1]
            output.write(f"""
                <Shape>
                <Appearance>
                <Material diffuseColor="{r:.3f} {g:.3f} {b:.3f}"
                    specularColor="0.5 0.5 0.5" transparency='{1 - alpha}'/>
                </Appearance>
                <IndexedFaceSet solid='false' coordIndex='{index_str}'>
                <Coordinate point='{np.array2string(verts_cart.flatten())[1:-1]}'/>
                </IndexedFaceSet>
                </Shape>
                """)

    x0, y0, z0 = 0.5 * (bbox_min + bbox_max)
    view_distance = float(np.linalg.norm(bbox_max - bbox_min)) * 1.5
    output.write(f"""
        <Viewpoint
        position='{x0:.1f} {y0:.1f} {z0 + view_distance:.1f}'
        centerOfRotation='{x0:.1f} {y0:.1f} {z0:.1f}'/>
        """)
    output.write("</Scene></X3D></body></html>")
    markup = output.getvalue()
    if iframe:
        escaped = html.escape(markup, quote=True)
        markup = (
            f'<iframe srcdoc="{escaped}" '
            f'style="width: 100%; height: {int(height)}px; border: none;"></iframe>'
        )
    return _make_html(markup)


def view_checkpoint(
    checkpoint_file: str,
    contours: Sequence[Contour] | None = None,
    *,
    repeat: Sequence[int] = (1, 1, 1),
    center: bool | Sequence[bool] = True,
    iframe: bool = True,
    height: int = 480,
) -> Any:
    """Load `checkpoint_file` and return an interactive X3D notebook view directly."""
    atoms = read_checkpoint(checkpoint_file, contours, center=center)
    return x3d_view(
        atoms, repeat=repeat, contours=contours, iframe=iframe, height=height
    )
