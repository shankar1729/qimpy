"""Compute density of states (DOS) of Cu using in-memory fixed-H blocks."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

import qimpy as qp
import qimpy.dft
import qimpy.lattice
from qimpy.io import Unit
from qimpy.rc import MPI


def main() -> None:
    qp.io.log_config()  # log from MPI head alone
    qp.log.info("Using QimPy " + qp.__version__)
    qp.rc.init()

    # Run totalE SCF + lattice relaxation in memory from totalE.yaml:
    cu_dir = os.path.dirname(os.path.abspath(__file__))
    params = qp.io.yaml.load(os.path.join(cu_dir, "totalE.yaml"))
    params = qp.io.dict.remove_units(qp.io.dict.key_cleanup(params))
    params["checkpoint_out"] = None  # keep state strictly in memory

    system_scf = qp.dft.System(**params)
    system_scf.run()

    # Construct standalone high-resolution Kmesh on the relaxed lattice:
    kmesh_dos = qp.lattice.Kmesh(
        symmetries=system_scf.symmetries,
        lattice=system_scf.lattice,
        offset=(0.5, 0.5, 0.5),
        size=(24, 24, 24),
    )

    # Shared fixed-H electronic settings (additional bands matching bandstruct.yaml):
    el_scf = system_scf.electrons
    basis_cfg = dict(ke_cutoff=el_scf.basis.ke_cutoff)
    fillings_cfg = dict(
        smearing=el_scf.fillings.smearing,
        sigma=el_scf.fillings.sigma,
        n_bands=15,
        n_bands_extra=5,
    )

    # Evaluate fixed-H eigenvalues in blocks of k-points, retaining only eigenvalues:
    block_size = 64
    eigs_blocks: list[np.ndarray] = []
    weights_blocks: list[np.ndarray] = []
    n_kpts = len(kmesh_dos.k)
    for i_start in range(0, n_kpts, block_size):
        i_stop = min(i_start + block_size, n_kpts)
        k_block = kmesh_dos.k[i_start:i_stop]
        wk_block = kmesh_dos.wk[i_start:i_stop]
        qp.log.info(f"\n=== DOS k-block [{i_start}:{i_stop}] of {n_kpts} ===")

        sys_block = qp.dft.System(
            lattice=system_scf.lattice,
            ions=system_scf.ions,
            symmetries=system_scf.symmetries,
            grid=system_scf.grid,
            coulomb=system_scf.coulomb,
            fluid=system_scf.fluid,
            electrons=dict(
                fixed_H=system_scf,
                basis=basis_cfg,
                fillings=fillings_cfg,
                k_points=dict(k=k_block, wk=wk_block / wk_block.sum()),
                xc=el_scf.xc,
                lcao=el_scf.lcao,
                scf=el_scf.scf,
            ),
            geometry="fixed",
            checkpoint=None,
            checkpoint_out=None,
        )
        sys_block.run()

        el = sys_block.electrons
        if el.basis.division.i_proc == 0:
            n_bands = el.fillings.n_bands
            eig_mine = qp.rc.to_np(el.eig[..., :n_bands])
            wk_mine = qp.rc.to_np(
                wk_block[el.kpoints.division.i_start : el.kpoints.division.i_stop]
            )
            state_weights = np.broadcast_to(
                el.w_spin * wk_mine[None, :, None], eig_mine.shape
            )
            eigs_blocks.append(eig_mine.ravel())
            weights_blocks.append(state_weights.ravel())
        del sys_block

    # Compute DOS histogram relative to Fermi level (in eV) across MPI ranks:
    eV_per_Eh = Unit.convert(1.0, "eV").value
    mu_eV = system_scf.electrons.fillings.mu * eV_per_Eh
    if eigs_blocks:
        eigs_eV = np.concatenate(eigs_blocks) * eV_per_Eh - mu_eV
        weights = np.concatenate(weights_blocks)
    else:
        eigs_eV = np.empty(0, dtype=float)
        weights = np.empty(0, dtype=float)

    e_min_local = float(eigs_eV.min()) if eigs_eV.size else np.inf
    e_max_local = float(eigs_eV.max()) if eigs_eV.size else -np.inf
    e_min = qp.rc.comm.allreduce(e_min_local, op=MPI.MIN)
    e_max = qp.rc.comm.allreduce(e_max_local, op=MPI.MAX)

    dE = 0.1  # bin width in eV
    bin_edges = np.arange(
        np.floor(e_min / dE) * dE, np.ceil(e_max / dE) * dE + 0.5 * dE, dE
    )
    hist_local, _ = np.histogram(eigs_eV, bins=bin_edges, weights=weights)
    hist = np.zeros_like(hist_local)
    qp.rc.comm.Allreduce(hist_local, hist, op=MPI.SUM)

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    dos = hist / dE
    n_occ = float(hist[bin_centers < 0.0].sum())
    n_tot = float(hist.sum())
    dos_ef = float(np.interp(0.0, bin_centers, dos))
    qp.log.info(
        f"\nDOS summary: mu = {mu_eV:.4f} eV, DOS(E_F) = {dos_ef:.4f} states/eV, "
        f"N(E < E_F) = {n_occ:.3f}, N_tot = {n_tot:.3f}"
    )

    if qp.rc.is_head:
        np.savetxt(
            "dos.dat",
            np.column_stack((bin_centers, dos)),
            header="E - E_F [eV]    DOS [states/eV/cell]",
        )
        plt.switch_backend("Agg")
        plt.figure(figsize=(6, 4))
        plt.plot(bin_centers, dos, lw=1.2)
        plt.axvline(0.0, color="k", ls="--", lw=0.8, label="$E_F$")
        plt.xlim(-12.0, 10.0)
        plt.ylim(0.0, 10.0)
        plt.xlabel(r"$E - E_F$ [eV]")
        plt.ylabel(r"DOS [states / eV / unit cell]")
        plt.legend()
        plt.savefig("dos.pdf", bbox_inches="tight")

    qp.rc.free()
    qp.rc.report_end()
    qp.profiler.StopWatch.print_stats()


if __name__ == "__main__":
    main()
