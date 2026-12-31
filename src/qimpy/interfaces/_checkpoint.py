"""Shared HDF5 checkpoint helpers for visualization and external interfaces."""

from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
import re

import h5py
import numpy as np

from qimpy.io import Unit

# Matches Kohn-Sham orbital specifiers with optional indices and real-space part:
# e.g. 'orbital', 'orbital[3]', 'C[0,0,3]', 'electrons/C[0,0,3,1]:density'
_ORBITAL_SPEC_RE = re.compile(
    r"^(?:(?:electrons/)?(?:orbital|C))(?:\[([^\]]+)\])?(?::(\w+))?$"
)
# Matches scalar grid datasets with a component index suffix: e.g. 'n[1]', 'electrons/V_ks[0]'
_INDEXED_SPEC_RE = re.compile(r"^(.+)\[(\d+)\]$")


@dataclass
class CheckpointField:
    """3D real-space scalar field and matching unit cell / ionic geometry."""

    data: np.ndarray  #: 3D float64 array on the field's grid
    Rbasis: np.ndarray  #: `(3, 3)` lattice vectors in columns [Bohr]
    positions: np.ndarray  #: `(n_ions, 3)` fractional coordinates in `Rbasis`
    symbols: np.ndarray  #: `(n_ions,)` chemical symbols
    periodic: tuple[bool, bool, bool]  #: periodicity along each lattice direction
    center_frac: np.ndarray  #: fractional center of coordinates on this field's grid
    is_fluid: bool  #: whether field lives on fluid grid (possibly embedded)


@dataclass
class AlignedField:
    """3D field aligned to a checkpoint's solute reference cell and origin."""

    data: np.ndarray  #: 3D float64 array on its native grid
    Rbasis: np.ndarray  #: `(3, 3)` lattice vectors in columns [Bohr]
    origin: np.ndarray  #: `(3,)` Cartesian origin offset [Bohr] relative to solute cell


def resolve_center_axes(
    periodic: tuple[bool, bool, bool], center: bool | Sequence[bool]
) -> tuple[bool, bool, bool]:
    """Resolve `center` flag or per-axis sequence into `(bool, bool, bool)`."""
    if isinstance(center, bool):
        return tuple(not p for p in periodic) if center else (False, False, False)
    if len(center) != 3:
        raise ValueError(f"center must be a bool or 3 booleans, got {center!r}")
    return tuple(bool(x) for x in center)


def get_ion_symbols(h5_file: h5py.File) -> np.ndarray:
    """Return chemical symbol array `(n_ions,)` from checkpoint `h5_file`."""
    ions = h5_file["ions"]
    types = np.asarray(ions["types"][:], dtype=int)
    raw_symbols = (
        np.bytes_(ions["symbols"][()]).decode()
        if "symbols" in ions
        else str(ions.attrs["symbols"])
    )
    type_symbols = raw_symbols.split(",") if raw_symbols else []
    return np.array([type_symbols[t] for t in types])


def get_geometry(
    h5_file: h5py.File,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[bool, bool, bool], np.ndarray]:
    """Read `(Rbasis_bohr, positions_frac, symbols, periodic, center)` from checkpoint."""
    lattice = h5_file["lattice"]
    Rbasis = np.asarray(lattice.attrs["Rbasis"], dtype=float)
    periodic_attr = lattice.attrs.get("periodic", (True, True, True))
    periodic = tuple(bool(x) for x in periodic_attr)
    assert len(periodic) == 3
    center = np.asarray(lattice.attrs.get("center", (0.0, 0.0, 0.0)), dtype=float)
    positions = np.asarray(h5_file["ions/positions"][:], dtype=float)
    symbols = get_ion_symbols(h5_file)
    return Rbasis, positions, symbols, periodic, center


def _is_embedded_fluid(
    h5_file: h5py.File, periodic: tuple[bool, bool, bool]
) -> tuple[bool, int]:
    """Return `(is_embedded, embed_scale)` for fluid fields in `h5_file`."""
    coulomb = h5_file.get("coulomb")
    is_embedded = (
        (coulomb is not None)
        and bool(coulomb.attrs.get("embed", False))
        and (not all(periodic))
    )
    embed_scale = (
        int(coulomb.attrs.get("embed_scale", 2)) if (coulomb is not None) else 1
    )
    return is_embedded, embed_scale


def get_fluid_basis(
    h5_file: h5py.File,
    Rbasis: np.ndarray,
    periodic: tuple[bool, bool, bool],
    fluid_shape: tuple[int, ...],
) -> np.ndarray:
    """Return lattice vectors `(3, 3)` [Bohr] matching a fluid dataset's grid."""
    is_embedded, embed_scale = _is_embedded_fluid(h5_file, periodic)
    if not is_embedded:
        return Rbasis

    shape_small = np.asarray(h5_file["grid"].attrs["shape"], dtype=int)
    dim_scale = np.where(periodic, 1, embed_scale)
    expected_shape = tuple(int(s) for s in dim_scale * shape_small)
    if tuple(int(s) for s in fluid_shape) != expected_shape:
        raise ValueError(
            f"Fluid dataset shape {fluid_shape} does not match expected embedded grid "
            f"shape {expected_shape}."
        )
    return Rbasis * dim_scale[None, :]


def center_field_and_ions(
    data: np.ndarray,
    positions: np.ndarray,
    axes: tuple[bool, bool, bool],
    center_frac: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift `data` and fractional `positions` so `center_frac` lands at `0.5` along `axes`."""
    shape = np.array(data.shape, dtype=int)
    iv_center = (
        np.zeros(3, dtype=int)
        if (center_frac is None)
        else np.round(center_frac * shape).astype(int)
    )
    shift_iv = np.where(axes, (shape // 2) - iv_center, 0)
    if not np.any(shift_iv):
        return data, positions
    shifted_data = np.roll(data, shift=tuple(int(s) for s in shift_iv), axis=(0, 1, 2))
    frac_shift = shift_iv / shape.astype(float)
    shifted_positions = (positions + frac_shift[None, :]) % 1.0
    return shifted_data, shifted_positions


def _parse_orbital_indices(index_str: str | None) -> tuple[int, int, int, int]:
    """Parse `band` or `spin,k,band[,spinor]` into `(spin, k, band, spinor)`."""
    if not index_str:
        return (0, 0, 0, 0)
    parts = [int(token.strip()) for token in index_str.split(",")]
    if len(parts) == 1:
        return (0, 0, parts[0], 0)
    if len(parts) == 3:
        return (parts[0], parts[1], parts[2], 0)
    if len(parts) == 4:
        return (parts[0], parts[1], parts[2], parts[3])
    raise ValueError(
        f"Orbital index '[{index_str}]' must have 1, 3, or 4 integers "
        "(band or spin,k,band[,spinor])."
    )


def _phase_align_orbital(psi: np.ndarray) -> np.ndarray:
    """Rotate `psi` by a constant phase so its maximum-amplitude value is positive real."""
    peak_val = psi.flat[int(np.argmax(np.abs(psi)))]
    peak_mag = abs(peak_val)
    if peak_mag > 0.0:
        psi = psi * (np.conj(peak_val) / peak_mag)
    return psi


def read_orbital(
    h5_file: h5py.File,
    *,
    spin: int = 0,
    k: int = 0,
    band: int = 0,
    spinor: int = 0,
    part: str = "real",
    align_phase: bool = True,
) -> np.ndarray:
    """Reconstruct a real-space Kohn-Sham orbital `[a0^-3/2]` from `/electrons/C`."""
    if "electrons/C" not in h5_file:
        raise KeyError("Checkpoint does not contain wavefunctions '/electrons/C'.")
    C_dset = h5_file["electrons/C"]
    n_spins, n_k, n_bands, n_spinor, _ = C_dset.shape
    for name, idx, limit in (
        ("spin", spin, n_spins),
        ("k", k, n_k),
        ("band", band, n_bands),
        ("spinor", spinor, n_spinor),
    ):
        if not (0 <= idx < limit):
            raise IndexError(f"Orbital index {name}={idx} out of range [0, {limit}).")

    basis = h5_file["electrons/basis"]
    real_wfn = bool(basis.attrs.get("real_wavefunctions", False))
    shape = tuple(int(s) for s in basis["grid"].attrs["shape"])
    n_pw = int(basis["n"][k])
    fft_index = np.asarray(basis["fft_index"][k, :n_pw], dtype=np.int64)
    coeff = np.asarray(C_dset[spin, k, band, spinor, :n_pw], dtype=np.complex128)

    Rbasis = np.asarray(h5_file["lattice"].attrs["Rbasis"], dtype=float)
    volume = abs(float(np.linalg.det(Rbasis)))
    norm_factor = 1.0 / np.sqrt(volume)

    if real_wfn:
        shapeH = (shape[0], shape[1], shape[2] // 2 + 1)
        grid_H = np.zeros(int(np.prod(shapeH)), dtype=np.complex128)
        grid_H[fft_index] = coeff
        psi = (
            np.fft.irfftn(
                grid_H.reshape(shapeH), s=shape, axes=(0, 1, 2), norm="forward"
            )
            * norm_factor
        )
        if part in ("real", "abs"):
            return np.abs(psi) if (part == "abs") else psi
        if part == "imag":
            return np.zeros_like(psi)
        if part in ("density", "sq"):
            return psi * psi
        if part == "complex":
            return psi.astype(np.complex128)
        raise ValueError(f"Unsupported orbital part {part!r}.")

    grid_G = np.zeros(int(np.prod(shape)), dtype=np.complex128)
    grid_G[fft_index] = coeff
    psi = (
        np.fft.ifftn(grid_G.reshape(shape), s=shape, axes=(0, 1, 2), norm="forward")
        * norm_factor
    )
    if align_phase and part in ("real", "imag"):
        psi = _phase_align_orbital(psi)
    if part == "real":
        return np.asarray(psi.real, dtype=float)
    if part == "imag":
        return np.asarray(psi.imag, dtype=float)
    if part == "abs":
        return np.asarray(np.abs(psi), dtype=float)
    if part in ("density", "sq"):
        return np.asarray(psi.real**2 + psi.imag**2, dtype=float)
    if part == "complex":
        return psi
    raise ValueError(f"Unsupported orbital part {part!r}.")


def _resolve_scalar_dataset(h5_file: h5py.File, spec: str) -> tuple[str, int | None]:
    """Resolve `spec` to `(hdf5_path, optional_component_index)`."""
    clean = spec.strip().lstrip("/")
    if clean in ("M", "Mz"):
        return "electrons/n", -1
    if clean == "Mx":
        return "electrons/n", 1
    if clean == "My":
        return "electrons/n", 2

    index: int | None = None
    if match := _INDEXED_SPEC_RE.match(clean):
        clean = match.group(1)
        index = int(match.group(2))

    if clean in h5_file and isinstance(h5_file[clean], h5py.Dataset):
        return clean, index
    if ("electrons/" + clean) in h5_file:
        return "electrons/" + clean, index
    if ("fluid/" + clean) in h5_file:
        return "fluid/" + clean, index
    raise KeyError(
        f"Dataset {spec!r} not found directly or under 'electrons/' or 'fluid/'."
    )


def _extract_3d_component(
    dset: h5py.Dataset, index: int | None, spec: str
) -> np.ndarray:
    """Extract a 3D float array from a 3D or 4D checkpoint dataset."""
    arr = np.asarray(dset[:], dtype=float)
    if arr.ndim == 3:
        if index is not None:
            raise ValueError(
                f"Dataset {spec!r} is 3D and does not accept component index."
            )
        return arr
    if arr.ndim == 4:
        comp = 0 if (index is None) else index
        n_comp = arr.shape[0]
        if comp < 0:
            comp += n_comp
        if not (0 <= comp < n_comp):
            raise IndexError(
                f"Component index {index} out of range for {spec!r} with {n_comp} components."
            )
        if spec.strip().lstrip("/") in ("M", "Mz") and n_comp < 2:
            raise ValueError(
                "Magnetization component requires spin-polarized checkpoint."
            )
        if spec.strip().lstrip("/") in ("Mx", "My") and n_comp < 4:
            raise ValueError(
                "Mx/My components require spinorial spin-polarized checkpoint."
            )
        return arr[comp]
    raise ValueError(
        f"Expected 3D or 4D grid dataset for {spec!r}, got shape {arr.shape}."
    )


def read_field(h5_file: h5py.File, spec: str) -> CheckpointField:
    """Read any electron, fluid, spin, or orbital field from a QimPy checkpoint.

    Supported `spec` forms:
    - Electronic fields: ``'n'``, ``'V_ks'``, ``'tau'``, ``'n_aug'``, ``'electrons/n[1]'``
    - Spin shortcuts: ``'n_up'``, ``'n_dn'``, ``'M'`` / ``'Mz'``, ``'Mx'``, ``'My'``
    - Fluid fields: ``'fluid/rho_bound'`` (or ``'rho_bound'``), ``'shape'``, ``'shape_ion'``,
      ``'eps'``, ``'phi'``, ``'rho_ion'``, ``'rho'`` (aligned onto embedded fluid grids)
    - Real-space orbitals: ``'orbital[band]'`` / ``'orbital[s,k,band]'`` /
      ``'orbital[s,k,band,spinor]:part'`` (or ``'C[...]'``) with ``part`` in
      ``{'real', 'imag', 'abs', 'density', 'sq'}``
    """
    Rbasis, positions, symbols, periodic, center = get_geometry(h5_file)
    clean = spec.strip().lstrip("/")

    if match := _ORBITAL_SPEC_RE.match(clean):
        spin, k, band, spinor = _parse_orbital_indices(match.group(1))
        part = match.group(2) or "real"
        if part == "complex":
            raise ValueError(
                "Scalar field extraction requires a real-valued orbital part."
            )
        data = read_orbital(
            h5_file, spin=spin, k=k, band=band, spinor=spinor, part=part
        )
        return CheckpointField(
            data=data,
            Rbasis=Rbasis,
            positions=positions,
            symbols=symbols,
            periodic=periodic,
            center_frac=center,
            is_fluid=False,
        )

    if clean in ("n_up", "n_dn"):
        n_arr = np.asarray(h5_file["electrons/n"][:], dtype=float)
        if n_arr.shape[0] < 2:
            raise ValueError(f"{clean!r} requires a spin-polarized checkpoint.")
        sign = +1.0 if (clean == "n_up") else -1.0
        data = 0.5 * (n_arr[0] + sign * n_arr[-1])
        return CheckpointField(
            data=data,
            Rbasis=Rbasis,
            positions=positions,
            symbols=symbols,
            periodic=periodic,
            center_frac=center,
            is_fluid=False,
        )

    path, index = _resolve_scalar_dataset(h5_file, clean)
    data = _extract_3d_component(h5_file[path], index, clean)
    is_fluid = path.startswith("fluid/")
    is_embedded, _ = _is_embedded_fluid(h5_file, periodic)
    if is_fluid:
        Rbasis = get_fluid_basis(h5_file, Rbasis, periodic, data.shape)
    center_field = np.zeros(3, dtype=float) if (is_fluid and is_embedded) else center
    return CheckpointField(
        data=data,
        Rbasis=Rbasis,
        positions=positions,
        symbols=symbols,
        periodic=periodic,
        center_frac=center_field,
        is_fluid=is_fluid,
    )


def align_field_to_solute(
    h5_file: h5py.File,
    spec: str,
    Rbasis_sol: np.ndarray,
    shape_sol: np.ndarray,
    periodic: tuple[bool, bool, bool],
    center_sol: np.ndarray,
    shift_frac_sol: np.ndarray,
    wrap_axes: tuple[bool, bool, bool],
) -> AlignedField:
    """Load `spec` from `h5_file` and reference its box to the solute cell [Bohr]."""
    field = read_field(h5_file, spec)
    is_embedded, _ = _is_embedded_fluid(h5_file, periodic)
    if field.is_fluid and is_embedded:
        # Always roll non-periodic fluid axes by half a box so the fluid shell stays intact
        # around grid index 0 (which Embedder maps to iv_center of the solute grid),
        # then translate the expanded fluid box so its center lands at c_disp in solute frame.
        non_periodic = tuple(not p for p in periodic)
        shape_fluid = np.asarray(field.data.shape, dtype=int)
        shift_fluid = np.where(non_periodic, shape_fluid // 2, 0)
        data = np.roll(
            field.data, shift=tuple(int(s) for s in shift_fluid), axis=(0, 1, 2)
        )
        iv_center_sol = np.round(center_sol * shape_sol).astype(int)
        c_grid_sol = iv_center_sol / shape_sol
        r_center_bohr = Rbasis_sol @ (c_grid_sol + shift_frac_sol)
        origin_bohr = r_center_bohr - field.Rbasis @ (shift_fluid / shape_fluid)
        return AlignedField(data=data, Rbasis=field.Rbasis, origin=origin_bohr)

    data, _ = center_field_and_ions(field.data, field.positions, wrap_axes, center_sol)
    shape_f = np.asarray(field.data.shape, dtype=int)
    iv_c_f = np.round(center_sol * shape_f).astype(int)
    shift_f = np.where(wrap_axes, (shape_f // 2) - iv_c_f, 0) / shape_f
    origin_bohr = Rbasis_sol @ (shift_frac_sol - shift_f)
    return AlignedField(data=data, Rbasis=Rbasis_sol, origin=origin_bohr)


def prepare_solute_geometry(
    h5_file: h5py.File,
    center: bool | Sequence[bool] = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[bool, bool, bool],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[bool, bool, bool],
]:
    """Return solute cell, displaced positions, and centering parameters."""
    Rbasis_sol, pos_sol, symbols, periodic, center_sol = get_geometry(h5_file)
    shape_sol = np.asarray(h5_file["grid"].attrs["shape"], dtype=int)
    wrap_axes = resolve_center_axes(periodic, center)
    if any(wrap_axes):
        iv_center_sol = np.round(center_sol * shape_sol).astype(int)
        shift_iv_sol = np.where(wrap_axes, (shape_sol // 2) - iv_center_sol, 0)
        shift_frac_sol = shift_iv_sol / shape_sol
        pos_disp = pos_sol + shift_frac_sol[None, :]
        pos_disp[:, wrap_axes] %= 1.0
    else:
        shift_frac_sol = np.zeros(3, dtype=float)
        pos_disp = pos_sol
    return (
        Rbasis_sol,
        pos_disp,
        symbols,
        periodic,
        center_sol,
        shape_sol,
        shift_frac_sol,
        wrap_axes,
    )


def read_trajectory(
    h5_file: h5py.File,
    center: bool | Sequence[bool] = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[bool, bool, bool]]:
    """Read `(Rbasis_steps, positions_steps, symbols, periodic)` from `geometry/action/history`.

    Returns `Rbasis_steps` `(n_steps, 3, 3)` [Bohr] and fractional `positions_steps`
    `(n_steps, n_ions, 3)`, centering non-periodic directions when `center` is enabled.
    """
    Rbasis_sol, _, symbols, periodic, center_sol = get_geometry(h5_file)
    lattice = h5_file["lattice"]
    history = h5_file["geometry/action/history"]
    positions_steps = np.asarray(history["positions"][:], dtype=float)
    n_steps = positions_steps.shape[0]
    if bool(lattice.attrs.get("movable", False)):
        Rbasis_steps = np.asarray(history["Rbasis"][:], dtype=float)
    else:
        Rbasis_steps = np.broadcast_to(Rbasis_sol[None], (n_steps, 3, 3)).copy()

    wrap_axes = resolve_center_axes(periodic, center)
    if any(wrap_axes):
        shape_sol = np.asarray(h5_file["grid"].attrs["shape"], dtype=int)
        iv_center_sol = np.round(center_sol * shape_sol).astype(int)
        shift_frac = (
            np.where(wrap_axes, (shape_sol // 2) - iv_center_sol, 0) / shape_sol
        )
        positions_steps = positions_steps + shift_frac[None, None, :]
        positions_steps[..., wrap_axes] %= 1.0

    return Rbasis_steps, positions_steps, symbols, periodic


def to_angstrom(
    Rbasis_bohr: np.ndarray, positions_frac: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert lattice vectors `[3x3 columns, Bohr]` and fractional positions to Angstroms."""
    to_ang = Unit.convert(1, "Angstrom").value
    lattice_ang = Rbasis_bohr * to_ang
    positions_ang = (lattice_ang @ positions_frac.T).T
    return lattice_ang, positions_ang
