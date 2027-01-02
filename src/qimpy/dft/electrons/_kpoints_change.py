"""Helpers for transferring k-point-indexed state across checkpoint changes."""

from __future__ import annotations
from dataclasses import dataclass

import torch

from qimpy import log, rc
from qimpy.grid import Grid
from qimpy.io import CheckpointPath
from qimpy.lattice import Kpoints, Lattice
from qimpy.mpi import TaskDivision, globalreduce
from qimpy.symmetries import Symmetries
from . import Basis, Wavefunction, WavefunctionTransform


@dataclass
class KpointTransfer:
    """Mapping from checkpoint k-points to local destination k-points."""

    sym_src: Symmetries
    kpoints_src: Kpoints
    ik_src: list[int]  #: Source k-point index per local destination k-point
    i_sym: list[int]  #: Symmetry index in `sym_src` mapping `ik_src` to `ik_dst`
    invert: list[int]  #: Time-reversal factor (+1 or -1) for each local k-point


def _load_source_lattice(cp_el: CheckpointPath, lattice_dst: Lattice) -> Lattice:
    """Construct source lattice from checkpoint root, falling back to `lattice_dst`."""
    if not cp_el.checkpoint:
        return lattice_dst
    cp_lat = CheckpointPath(cp_el.checkpoint, "").member("lattice")
    if cp_lat and ("Rbasis" in cp_lat.attrs):
        return Lattice(
            Rbasis=CheckpointPath.decode_attr(cp_lat.attrs["Rbasis"]), verbose=False
        )
    return lattice_dst


def _load_source_symmetries(cp_el: CheckpointPath, lattice_src: Lattice) -> Symmetries:
    """Construct source symmetries from checkpoint root, defaulting to identity."""
    if cp_el.checkpoint:
        cp_sym = CheckpointPath(cp_el.checkpoint, "").member("symmetries")
        if cp_sym and cp_sym._has_dataset("rot"):
            return Symmetries.from_checkpoint(cp_sym, lattice_src)
    return Symmetries(lattice=lattice_src, override="identity", verbose=False)


def _identity_kpoint_transfer(
    cp_el: CheckpointPath, basis_dst: Basis
) -> KpointTransfer:
    """Construct identity k-point transfer when only basis parameters changed."""
    kpoints_dst = basis_dst.kpoints
    k_div = kpoints_dst.division
    lattice_src = _load_source_lattice(cp_el, basis_dst.lattice)
    sym_src = _load_source_symmetries(cp_el, lattice_src)
    ik_local = list(range(k_div.i_start, k_div.i_stop))
    kpoints_src = Kpoints(process_grid=None, k=kpoints_dst.k, wk=kpoints_dst.wk)
    return KpointTransfer(
        sym_src=sym_src,
        kpoints_src=kpoints_src,
        ik_src=ik_local,
        i_sym=[sym_src.i_id] * len(ik_local),
        invert=[1] * len(ik_local),
    )


def prepare_kpoint_transfer(
    cp_el: CheckpointPath,
    kpoints_dst: Kpoints,
    lattice_dst: Lattice,
) -> tuple[KpointTransfer | None, bool]:
    """Build symmetry mapping from checkpoint k-points to `kpoints_dst`.

    Returns `(transfer, all_matched)`. When `all_matched` is `False`, at least one
    destination k-point has no symmetry-equivalent source k-point and `transfer` is
    `None`. When `kpoints_dst` matches checkpoint k-points, returns `(None, True)`
    so callers can use direct slice reads (or identity basis transfer if needed).
    """
    if (
        (not cp_el)
        or (not (cp_k := cp_el.member("kpoints")))
        or (not cp_k._has_dataset("k"))
    ):
        return None, True

    k_div = kpoints_dst.division
    kpoints_changed = kpoints_dst.changed_from_checkpoint or (
        cp_k.attrs.get("variant_name", "") != getattr(kpoints_dst, "variant_name", "")
    )
    if not kpoints_changed:
        return None, True

    # Load checkpoint lattice, symmetries, and source k-points:
    lattice_src = _load_source_lattice(cp_el, lattice_dst)
    sym_src = _load_source_symmetries(cp_el, lattice_src)
    k_src = cp_k.read("k", report=False)
    wk_src = cp_k.read("wk", report=False)
    use_inv = (
        bool(CheckpointPath.decode_attr(cp_k.attrs["use_inversion"]))
        if ("use_inversion" in cp_k.attrs)
        else False
    )

    # Map every source k-point under all saved symmetries (+ optional inversion):
    rot_inv = torch.linalg.inv(sym_src.rot).round().to(torch.double)
    k_mapped_pos = torch.einsum("ka, sab -> skb", k_src, rot_inv)
    nk_src = k_src.shape[0]
    inv_candidates = (1, -1) if use_inv else (1,)
    tol = sym_src.tolerance

    ik_src_list: list[int] = []
    i_sym_list: list[int] = []
    invert_list: list[int] = []
    local_matched = True
    for k_d in kpoints_dst.k[k_div.i_start : k_div.i_stop]:
        found = False
        for inv_factor in inv_candidates:
            diff = inv_factor * k_mapped_pos - k_d
            err = (diff - torch.round(diff)).abs().amax(dim=-1)
            # Prefer exact identity match when available:
            if (inv_factor == 1) and (err[sym_src.i_id].min() < tol):
                ik_src_list.append(int(err[sym_src.i_id].argmin().item()))
                i_sym_list.append(sym_src.i_id)
                invert_list.append(1)
                found = True
                break
            if err.min() < tol:
                i_sym_found, ik_found = divmod(int(err.argmin().item()), nk_src)
                ik_src_list.append(ik_found)
                i_sym_list.append(i_sym_found)
                invert_list.append(inv_factor)
                found = True
                break
        if not found:
            local_matched = False
            break

    # Verify all k-point ranks matched before constructing auxiliary Kpoints:
    if kpoints_dst.group.size() > 1:
        matched_t = torch.tensor(int(local_matched), dtype=torch.int, device=rc.device)
        all_matched = bool(globalreduce.min(matched_t, kpoints_dst.group).item())
    else:
        all_matched = local_matched
    if not all_matched:
        return None, False

    kpoints_src = Kpoints(process_grid=None, k=k_src, wk=wk_src)
    return (
        KpointTransfer(
            sym_src=sym_src,
            kpoints_src=kpoints_src,
            ik_src=ik_src_list,
            i_sym=i_sym_list,
            invert=invert_list,
        ),
        True,
    )


def transfer_band_scalars(
    cp_path: CheckpointPath,
    target: torch.Tensor,
    k_division: TaskDivision,
    k_transfer: KpointTransfer | None,
) -> int:
    """Read `(n_spins, nk, n_bands)` scalars into `target`, mapping k-points if needed.
    Returns number of bands read (0 if spin dimensions are incompatible)."""
    if k_transfer is None:
        shape = (target.shape[0], k_division.n_tot, target.shape[-1])
        v_in = cp_path.read("", division=k_division, dim=1, shape=shape)
        if v_in.shape[0] != target.shape[0]:
            return 0
        n_bands_in = v_in.shape[-1]
        target[..., :n_bands_in] = v_in
        return n_bands_in

    v_in = cp_path.read("")
    if v_in.shape[0] != target.shape[0]:
        return 0
    n_bands_in = min(v_in.shape[-1], target.shape[-1])
    if k_transfer.ik_src:
        target[..., :n_bands_in] = v_in[:, k_transfer.ik_src, :n_bands_in]
    return n_bands_in


def transfer_wavefunctions(
    basis_dst: Basis,
    cp_el: CheckpointPath,
    k_transfer: KpointTransfer | None,
    n_bands: int,
) -> tuple[Wavefunction, int]:
    """Read checkpoint `C` and transform across changed basis, lattice, or k-points."""
    if k_transfer is None:
        k_transfer = _identity_kpoint_transfer(cp_el, basis_dst)
    cp_C = cp_el.member("C")
    cp_basis = cp_el.member("basis")
    assert cp_C and cp_basis
    cp_grid = cp_basis.member("grid")
    shape_cp = tuple(int(s) for s in CheckpointPath.decode_attr(cp_grid.attrs["shape"]))
    real_wf_cp = bool(CheckpointPath.decode_attr(cp_basis.attrs["real_wavefunctions"]))

    # Construct auxiliary unsplit basis matching checkpoint G-vectors:
    sym_src = k_transfer.sym_src
    grid_cp = Grid(
        lattice=sym_src.lattice,
        symmetries=sym_src,
        group=None,
        shape=shape_cp,
        check_shape_symmetries=False,
        verbose=False,
    )
    basis_cp = Basis(
        process_grid=None,
        lattice=sym_src.lattice,
        ions=basis_dst.ions,
        symmetries=None,
        kpoints=k_transfer.kpoints_src,
        n_spins=basis_dst.n_spins,
        n_spinor=basis_dst.n_spinor,
        ke_cutoff=0.0,
        real_wavefunctions=real_wf_cp,
        grid=grid_cp,
        fft_block_size=basis_dst.fft_block_size,
        mpi_block_size=basis_dst.mpi_block_size,
    )
    basis_cp._read_indices(cp_basis)
    basis_cp.ke_cutoff = float(CheckpointPath.decode_attr(cp_basis.attrs["ke_cutoff"]))

    # Check compatibility of spin dimensions before allocating band-split buffers:
    dset = cp_C._get_dataset("", report=True)
    n_spins_cp, _, n_bands_cp, n_spinor_cp, _ = dset.shape
    if (n_spins_cp != basis_dst.n_spins) or (n_spinor_cp != basis_dst.n_spinor):
        log.info(
            "Note: checkpoint wavefunction spin dimensions incompatible "
            f"({n_spins_cp}x{n_spinor_cp} vs {basis_dst.n_spins}x{basis_dst.n_spinor}); "
            "skipping wavefunction transfer."
        )
        return Wavefunction(basis_dst, n_bands=n_bands), 0

    n_bands_done = min(n_bands_cp, n_bands)
    band_division = (
        TaskDivision(
            n_tot=n_bands,
            n_procs=basis_dst.division.n_procs,
            i_proc=basis_dst.division.i_proc,
        )
        if (basis_dst.division.n_procs > 1)
        else None
    )
    C_dst = Wavefunction(basis_dst, band_division=band_division, n_bands=n_bands)

    # Read checkpoint bands owned by this rank and transform each local k-point:
    b_start = 0 if (band_division is None) else band_division.i_start
    b_stop = min(
        n_bands_cp, n_bands if (band_division is None) else band_division.i_stop
    )
    if (b_stop > b_start) and k_transfer.ik_src:
        coeff_src_cache: dict[int, torch.Tensor] = {}
        for ik_dst, (ik_src, i_sym, invert) in enumerate(
            zip(k_transfer.ik_src, k_transfer.i_sym, k_transfer.invert)
        ):
            if ik_src not in coeff_src_cache:
                n_src = int(basis_cp.n[ik_src].item())
                coeff_src_cache[ik_src] = rc.from_np(
                    dset[:, ik_src, b_start:b_stop, :, :n_src]
                )
            transform = WavefunctionTransform(
                sym_src,
                i_sym,
                invert,
                basis_cp,
                ik_src,
                basis_dst,
                ik_dst,
                allow_basis_change=True,
            )
            transform.transform_coeff(
                coeff_src_cache[ik_src],
                C_dst.coeff[:, ik_dst, : (b_stop - b_start)],
            )

    if band_division is not None:
        C_dst = C_dst.split_basis().wait()
    C_dst.constrain()
    return C_dst, n_bands_done
