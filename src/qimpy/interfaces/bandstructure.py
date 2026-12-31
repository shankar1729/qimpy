"""Plot band structure from HDF5 checkpoint file.

Command-line parameters (obtained using
:code:`python -m qimpy.interfaces.bandstructure -h`):

.. code-block:: bash

    python -m qimpy.interfaces.bandstructure [-h] -c FILE [FILE ...] -o FILE [-u UNITS] [-l Labels [Labels ...]] [-r] [-y YMIN YMAX]

Options:

  -h, --help            show this help message and exit
  -c FILE [FILE ...], --checkpoint-file FILE [FILE ...]
                        checkpoint file(s) in HDF5 format
  -o FILE, --output-file FILE
                        output plot in matplotlib supported format (based on extension)
  -u UNITS, --units UNITS
                        energy units for band structure
  -l Labels [Labels ...], --labels Labels [Labels ...]
                        labels for band structure plots
  -r, --relative-to-mu  plot energies relative to chemical potential (E - mu)
  -y YMIN YMAX, --ylim YMIN YMAX
                        y-axis energy limits (relative to mu when -r is specified)
"""

import argparse
from collections.abc import Sequence

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from qimpy.io import Unit, Checkpoint, CheckpointPath


def _get_band_range_energies(
    eigs: list[np.ndarray],
    n_occupied_bands: np.ndarray,
    plot_units: float,
) -> list[tuple[float, float]]:
    """Find contiguous energy intervals of occupied bands separated by semi-core gaps."""
    gap_cut = 0.5 * plot_units  # threshold on semi-core gap at which to break y-axis
    intervals: list[tuple[float, float]] = []
    for eig, n_occ in zip(eigs, n_occupied_bands):
        if not n_occ:
            continue
        occ = np.sort(eig[..., :n_occ], axis=2)
        for i_band in range(n_occ):
            band = occ[..., i_band]
            intervals.append((float(band.min()), float(band.max())))
    if not intervals:
        return [
            (
                min(float(e.min()) for e in eigs) - 0.01 * plot_units,
                max(float(e.max()) for e in eigs) + 0.01 * plot_units,
            )
        ]

    intervals.sort(key=lambda bounds: bounds[0])
    merged: list[tuple[float, float]] = [intervals[0]]
    for lo, hi in intervals[1:]:
        prev_lo, prev_hi = merged[-1]
        if (lo - prev_hi) <= gap_cut:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return [(lo - 0.01 * plot_units, hi + 0.01 * plot_units) for lo, hi in merged]


def plot(
    checkpoint_files: list[str],
    output_file: str,
    plot_labels: list[str] | None,
    units: str,
    relative_to_mu: bool = False,
    ylim: Sequence[float] | None = None,
) -> None:
    """Plot band structure from HDF5 checkpoint name(s) `checkpoint_files`.
    Save plot to `output_file` in a matplotlib supported format (based on extension).
    If `relative_to_mu` is True, shift energies by each checkpoint's chemical
    potential `mu`. Optional `ylim` overrides automatic y-axis limits (in `units`,
    and relative to `mu` when `relative_to_mu` is True).
    """
    if plot_labels is not None:
        assert len(plot_labels) == len(checkpoint_files)
    if ylim is not None:
        if len(ylim) != 2 or ylim[0] >= ylim[1]:
            raise ValueError(f"ylim must satisfy ymin < ymax, got {tuple(ylim)}.")
    eigs = []  # list of eigenvalues for each checkpoint
    k_lengths = []  # list of k-path coordinates for each checkpoint
    labels_list = []  # list of high-symmetry labels for each checkpoint
    mus = np.array([])  # list of chemical potentials for each checkpoint
    n_occupied_bands = np.array([], dtype=int)
    plot_units = 1 if units == "Hartree" else Unit.convert(1, units).value
    for checkpoint_file in checkpoint_files:
        with Checkpoint(checkpoint_file) as checkpoint:
            eig = np.array(checkpoint["/electrons/eig"]) * plot_units
            cp_k = CheckpointPath(checkpoint, "/electrons/kpoints")
            assert cp_k.attrs["variant_name"] == "k-path"
            k_length = np.array(cp_k["k_length"])
            k_lengths.append(k_length)
            label_names = cp_k.read_str("labels").split(",")
            label_indices = list(cp_k["label_indices"])  # type: ignore
            labels_list.append(dict(zip(label_indices, label_names)))
            mu = float(checkpoint["/electrons/fillings"].attrs["mu"]) * plot_units
            if relative_to_mu:
                if np.isnan(mu):
                    raise ValueError(
                        f"Chemical potential 'mu' is NaN in {checkpoint_file}; "
                        "cannot plot relative to mu."
                    )
                eig = eig - mu
                mu = 0.0
            eigs.append(eig)
            mus = np.append(mus, mu)
            # Check for semi-core gap (only among occupied bands):
            if np.isnan(mu):
                f = np.array(checkpoint["/electrons/fillings/f"])
                occ_indices = np.where(f.max(axis=(0, 1)) > 0.5)[0]
            else:
                occ_indices = np.where(eig.min(axis=(0, 1)) < mu)[0]
            n_occupied_bands = np.append(
                n_occupied_bands,
                (int(occ_indices[-1]) + 1) if len(occ_indices) else 0,
            )

    band_range_energies = _get_band_range_energies(eigs, n_occupied_bands, plot_units)
    split_axis = (ylim is None) and (len(band_range_energies) > 1)
    if ylim is not None:
        band_range_energies = [(float(ylim[0]), float(ylim[1]))]
    ax_heights = [3] + [1] * (len(band_range_energies) - 1)
    multi_compare = len(checkpoint_files) > 2
    linestyles = ("solid", "dashed", "dashdot", "dotted")
    legend_handles = []
    legend_labels = []

    # Prepare figure and panels:
    yformatter = ticker.ScalarFormatter(useOffset=False)
    if split_axis:
        _, axes = plt.subplots(
            len(band_range_energies),
            1,
            sharex="all",
            gridspec_kw={"height_ratios": ax_heights},
        )
        plt.subplots_adjust(hspace=0.03)
    else:
        plt.figure()
        axes = [plt.gca()]

    for cf_num, (mu, eig, k_length) in enumerate(zip(mus, eigs, k_lengths)):
        n_spins = eig.shape[0]
        plot_label = plot_labels[cf_num] if (plot_labels is not None) else None
        if cf_num == 0:
            # Plot:
            labels = labels_list[0]
            tick_pos = [k_length[i] for i in labels.keys()]
            for i_ax, brange_energy in enumerate(band_range_energies[::-1]):
                plt.sca(axes[i_ax])
                for i_spin in range(n_spins):
                    color = "k" if (multi_compare and n_spins == 1) else "kr"[i_spin]
                    lines = plt.plot(
                        k_length,
                        eig[i_spin, ...],
                        color=color,
                        linestyle="solid",
                    )
                    if (i_ax == 0) and (i_spin == 0) and (plot_label is not None):
                        if multi_compare:
                            legend_handles.append(lines[0])
                            legend_labels.append(plot_label)
                        else:
                            first_legend = plt.gca().legend(
                                lines[:1], [plot_label], loc="upper right"
                            )
                            plt.gca().add_artist(first_legend)
                for pos in tick_pos[1:-1]:
                    plt.axvline(pos, color="k", ls="dotted", lw=1)
                plt.xlim(0, k_length[-1])
                axes[i_ax].yaxis.set_major_formatter(yformatter)
                axes[i_ax].set_ylim(brange_energy)
                if (not np.isnan(mu)) and (not i_ax):
                    plt.axhline(mu, color="k", ls="dotted", lw=1)

            # Axis settings for arbitrary number of splits:
            energy_label = r"E - \mu" if relative_to_mu else "E"
            unit_label = r"$E_h$" if units == "Hartree" else units
            axes[0].set_ylabel(rf"${energy_label}$ [{unit_label}]")
            if ylim is None:
                y_max = min(float(e[..., -1].min()) for e in eigs)
                if y_max > band_range_energies[-1][0]:
                    axes[0].set_ylim(None, y_max)
            for ax in axes[:-1]:
                ax.spines["bottom"].set_visible(False)
                ax.tick_params(axis="x", top=False, bottom=False)  # no x-ticks
            for ax in axes[1:]:
                ax.spines["top"].set_visible(False)
            axes[-1].xaxis.tick_bottom()
            axes[-1].set_xticks(tick_pos)
            axes[-1].set_xticklabels(labels.values())

            # Axis break annotations:
            for i_ax, ax in enumerate(axes):
                dx = 0.01
                dy = (dx * 0.5 * sum(ax_heights)) / ax_heights[i_ax]
                kwargs = dict(transform=ax.transAxes, color="k", clip_on=False, lw=1)
                for x0 in (0, 1):
                    if i_ax + 1 < len(axes):
                        ax.plot((x0 - dx, x0 + dx), (-dy, +dy), **kwargs)
                    if i_ax:
                        ax.plot((x0 - dx, x0 + dx), (1 - dy, 1 + dy), **kwargs)

        else:
            axes = plt.gcf().axes
            for i_ax, ax in enumerate(axes):
                plt.sca(ax)
                xlim = ax.get_xlim()
                cur_ylim = ax.get_ylim()
                for i_spin in range(n_spins):
                    if multi_compare and n_spins == 1:
                        color = f"C{cf_num - 1}"
                        linestyle = "solid"
                        linewidth = 1.5
                    else:
                        color = "kr"[i_spin]
                        linestyle = linestyles[cf_num % len(linestyles)]
                        linewidth = 2.0
                    lines = plt.plot(
                        k_length,
                        eig[i_spin, :, :],
                        color=color,
                        linestyle=linestyle,
                        linewidth=linewidth,
                    )
                    if (i_ax == 0) and (i_spin == 0) and (plot_label is not None):
                        if multi_compare:
                            legend_handles.append(lines[0])
                            legend_labels.append(plot_label)
                        else:
                            additional_legend = plt.legend(
                                [*lines[:1]], [plot_label], loc="lower right"
                            )
                            plt.gca().add_artist(additional_legend)
                ax.set_xlim(xlim)
                ax.set_ylim(cur_ylim)
                if (not np.isnan(mu)) and (not i_ax):
                    plt.axhline(mu, color="k", ls="dashed", lw=1)

    if legend_handles:
        axes[0].legend(legend_handles, legend_labels, loc="upper right")

    plt.savefig(output_file, bbox_inches="tight")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m qimpy.interfaces.bandstructure",
        description="Plot band structure from one or more HDF5 checkpoint file(s)",
    )
    parser.add_argument(
        "-c",
        "--checkpoint-file",
        metavar="FILE",
        nargs="+",
        help="checkpoint file(s) in HDF5 format",
        required=True,
    )
    parser.add_argument(
        "-o",
        "--output-file",
        metavar="FILE",
        help="output plot in matplotlib supported format (based on extension)",
        required=True,
    )
    parser.add_argument(
        "-u",
        "--units",
        metavar="UNITS",
        help="energy units for band structure",
        choices=["Hartree", "eV"],
        default="Hartree",
    )
    parser.add_argument(
        "-l",
        "--labels",
        metavar="Labels",
        nargs="+",
        help="labels for band structure plots",
    )
    parser.add_argument(
        "-r",
        "--relative-to-mu",
        action="store_true",
        help="plot energies relative to chemical potential (E - mu)",
    )
    parser.add_argument(
        "-y",
        "--ylim",
        metavar=("YMIN", "YMAX"),
        nargs=2,
        type=float,
        help="y-axis energy limits (relative to mu when -r is specified)",
    )
    args = parser.parse_args()
    plot(
        args.checkpoint_file,
        args.output_file,
        args.labels,
        args.units,
        relative_to_mu=args.relative_to_mu,
        ylim=args.ylim,
    )


if __name__ == "__main__":
    main()
