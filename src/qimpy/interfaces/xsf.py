"""Write XSF file from HDF5 checkpoint file.

Command-line parameters (obtained using :code:`python -m qimpy.interfaces.xsf -h`):

.. code-block:: bash

    python -m qimpy.interfaces.xsf [-h] -c FILE [-x FILE] [-a] [-d SYMBOL] [-C]

Options:
  -h, --help            show this help message and exit
  -c FILE, --checkpoint-file FILE
                        checkpoint file in HDF5 format
  -x FILE, --xsf-file FILE
                        output file in XSF format (crystal.xsf if unspecified)
  -a, --animated        make output an animated XSF file
  -d SYMBOL, --data-symbol SYMBOL
                        add 3d data to XSF file such as electron density (SYMBOL=n),
                        spin density (n_up/n_dn/M), fluid field (fluid/rho_bound),
                        or Kohn-Sham orbital (orbital[band] or orbital[s,k,band])
  -C, --center          center non-periodic axes inside [0, 1) fractional bounds
"""

from __future__ import annotations
import argparse
from typing import TextIO

import h5py
import numpy as np

from qimpy.io import Unit
from ._checkpoint import (
    align_field_to_solute,
    get_ion_symbols,
    prepare_solute_geometry,
    to_angstrom,
)


def print_header(
    f: TextIO, animated: bool = False, animsteps: int | None = None
) -> None:
    if animated:
        f.write(f"ANIMSTEPS {animsteps}\n")
    f.write("CRYSTAL\n")


def print_lattice_vecs(f: TextIO, lattice_vecs: np.ndarray, n: str) -> None:
    f.write(f"PRIMVEC {n}\n")
    for vec in lattice_vecs.T:
        f.write(f"{vec[0]:10.6f} {vec[1]:10.6f} {vec[2]:10.6f}\n")


def print_positions(
    f: TextIO, symbols: np.ndarray, positions: np.ndarray, n: str
) -> None:
    f.write(f"PRIMCOORD {n}\n")
    f.write(f"  {len(positions)} 1\n")
    for i, pos in enumerate(positions):
        f.write(f"  {symbols[i]} {pos[0]:10.6f} {pos[1]:10.6f} {pos[2]:10.6f}\n")


def print_dataset(
    f: TextIO,
    lattice_vecs: np.ndarray,
    dataset_symbol: str,
    dataset: np.ndarray,
    origin: np.ndarray | None = None,
) -> None:
    safe_label = dataset_symbol.replace("/", "_")
    orig = np.zeros(3, dtype=float) if (origin is None) else np.asarray(origin)
    f.write("BEGIN_BLOCK_DATAGRID_3D\n")
    f.write(f" {safe_label}\n")
    f.write(f" BEGIN_DATAGRID_3D_{safe_label}\n")
    f.write(f"  {dataset.shape[0]} {dataset.shape[1]} {dataset.shape[2]}\n")
    f.write(f"  {orig[0]:10.6f} {orig[1]:10.6f} {orig[2]:10.6f}\n")
    for vec in lattice_vecs.T:
        f.write(f"  {vec[0]:10.6f} {vec[1]:10.6f} {vec[2]:10.6f}\n")

    for k in range(dataset.shape[2]):
        for j in range(dataset.shape[1]):
            for i in range(dataset.shape[0]):
                f.write(f" {dataset[i, j, k]:e}")
            f.write("\n")

    f.write(" END_DATAGRID_3D\n")
    f.write("END_BLOCK_DATAGRID_3D\n")


def write_xsf(
    checkpoint: str,
    xsf_file: str,
    animated: bool = False,
    dataset_symbol: str | None = None,
    center: bool = False,
) -> None:
    """Write XSF file from HDF5 checkpoint file.

    Parameters
    ----------
    checkpoint
        Checkpoint file in HDF5 format.
    xsf_file
        Output file in XSF format.
    animated
        Make output an animated XSF file.
    dataset_symbol
        Optional 3D scalar field specifier (e.g. ``'n'``, ``'fluid/rho_bound'``,
        ``'n_up'``, or ``'orbital[0]'``). Fluid fields on embedded grids are
        automatically placed on the expanded fluid cell with aligned ion positions.
    center
        Center non-periodic axes in `[0, 1)` fractional bounds so structures and
        isosurfaces are unbroken at box boundaries.
    """
    to_ang = Unit.convert(1, "Angstrom").value
    with h5py.File(checkpoint, "r") as h5_file, open(xsf_file, "w") as f:
        if animated:
            symbols = get_ion_symbols(h5_file)
            lattice = h5_file["lattice"]
            history = h5_file["geometry/action/history"]
            fractional_positions = history["positions"][:]
            animsteps = fractional_positions.shape[0]
            print_header(f, animated, animsteps)

            if lattice.attrs["movable"]:
                lattice_vecs = history["Rbasis"][:] * to_ang
                positions = np.einsum(
                    "ijk,ilk->ilj", lattice_vecs, fractional_positions
                )
                for n, vec_n, pos_n in zip(range(animsteps), lattice_vecs, positions):
                    print_lattice_vecs(f, vec_n, f"{n + 1}")
                    print_positions(f, symbols, pos_n, f"{n + 1}")
            else:
                lattice_vecs = np.asarray(lattice.attrs["Rbasis"], dtype=float) * to_ang
                positions = np.einsum("ij,klj->kli", lattice_vecs, fractional_positions)
                print_lattice_vecs(f, lattice_vecs, "")
                for n, pos_n in enumerate(positions):
                    print_positions(f, symbols, pos_n, f"{n + 1}")
            return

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
        lattice_vecs, positions = to_angstrom(Rbasis_sol, pos_disp)
        print_header(f)
        print_lattice_vecs(f, lattice_vecs, "")
        print_positions(f, symbols, positions, "")
        if dataset_symbol is None:
            return

        aligned = align_field_to_solute(
            h5_file,
            dataset_symbol,
            Rbasis_sol,
            shape_sol,
            periodic,
            center_sol,
            shift_frac_sol,
            wrap_axes,
        )
        print_dataset(
            f,
            aligned.Rbasis * to_ang,
            dataset_symbol,
            aligned.data,
            aligned.origin * to_ang,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m qimpy.interfaces.xsf",
        description="Write XSF file from HDF5 checkpoint file",
    )
    parser.add_argument(
        "-c",
        "--checkpoint-file",
        metavar="FILE",
        help="checkpoint file in HDF5 format",
        required=True,
    )
    parser.add_argument(
        "-x",
        "--xsf-file",
        default="crystal.xsf",
        metavar="FILE",
        help="output file in XSF format (crystal.xsf if unspecified)",
    )
    parser.add_argument(
        "-a", "--animated", action="store_true", help="make output an animated XSF file"
    )
    parser.add_argument(
        "-d",
        "--data-symbol",
        default=None,
        metavar="SYMBOL",
        help=(
            "add 3d data to XSF file (e.g. 'n', 'n_up', 'fluid/rho_bound', "
            "'orbital[0]')"
        ),
    )
    parser.add_argument(
        "-C",
        "--center",
        action="store_true",
        help="center non-periodic directions inside [0, 1) fractional bounds",
    )

    args = parser.parse_args()
    write_xsf(
        args.checkpoint_file,
        args.xsf_file,
        args.animated,
        args.data_symbol,
        args.center,
    )


if __name__ == "__main__":
    main()
