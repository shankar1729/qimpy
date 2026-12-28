"""Shared periodic neighbor-mesh and force/stress accumulation for vdW models."""

from __future__ import annotations
from collections.abc import Iterator
from typing import NamedTuple

import torch
import torch.distributed as dist

from qimpy import dft
from qimpy.grid import coulomb
from qimpy.grid.coulomb._periodic import get_mesh
from qimpy.lattice import Lattice
from qimpy.mpi import TaskDivision


class PeriodicPairMesh:
    """Cached real-space periodic image generator and chunked pair iterator."""

    r_cut: float
    _cache: _MeshCache | None

    def __init__(self, r_cut: float) -> None:
        self.r_cut = float(r_cut)
        self._cache = None

    def get_lattice_vectors(self, lattice: Lattice) -> torch.Tensor:
        """Return cached periodic image vectors `iR` covering `self.r_cut`."""
        Rbasis_det = lattice.Rbasis.detach()
        periodic = tuple(bool(p) for p in lattice.periodic)
        if self._cache is not None:
            c = self._cache
            if (c.periodic == periodic) and torch.equal(c.Rbasis, Rbasis_det):
                return c.iR
        sigma = self.r_cut / coulomb.N_SIGMAS_PER_WIDTH
        iR = get_mesh(
            sigma,
            Rbasis_det,
            lattice.Gbasis.detach(),
            periodic,
            include_margin=True,
            exclude_zero=False,
        )
        self._cache = _MeshCache(Rbasis=Rbasis_det.clone(), periodic=periodic, iR=iR)
        return iR

    def iter_chunks(
        self, system: dft.System, *, track_lattice: bool
    ) -> Iterator[_PairChunk]:
        """Yield chunked periodic pair geometry on this rank."""
        ions = system.ions
        lattice = system.lattice
        pos_det = ions.positions.detach()
        # Wrap only periodic coordinates so margin=1 in get_mesh covers r_cut:
        periodic_t = torch.tensor(lattice.periodic, device=pos_det.device)
        pos = torch.where(periodic_t, pos_det - torch.floor(0.5 + pos_det), pos_det)
        dx_ij = pos[:, None, :] - pos[None, :, :]  # (N, N, 3)

        iR = self.get_lattice_vectors(lattice)
        group = system.electrons.group
        div = TaskDivision(n_tot=len(iR), n_procs=group.size(), i_proc=group.rank())
        iR_mine = iR[div.i_start : div.i_stop]

        chunk_size = max(1, 2_000_000 // max(1, ions.n_ions * ions.n_ions))
        Rbasis = lattice.Rbasis if track_lattice else lattice.Rbasis.detach()
        for start in range(0, len(iR_mine), chunk_size):
            iR_blk = iR_mine[start : start + chunk_size]
            x = iR_blk[None, None, :, :] + dx_ij[:, :, None, :]  # (N, N, B, 3)
            r_vec = x @ Rbasis.T
            r_sq = r_vec.square().sum(dim=-1)
            valid = r_sq > 1e-24  # excludes self (i == j, iR == 0)
            yield _PairChunk(r_vec=r_vec, r_sq=r_sq, valid=valid, Rbasis=Rbasis)


def accumulate_pair_grad(
    pos_grad: torch.Tensor | None,
    lat_grad: torch.Tensor | None,
    E_r_by_r: torch.Tensor,
    r_vec: torch.Tensor,
    Rbasis: torch.Tensor,
) -> None:
    """Accumulate local force and stress tensors from `(dE/dr) / r` for a chunk."""
    if pos_grad is not None:
        pos_grad += torch.einsum("ijr, ijra -> ia", E_r_by_r, r_vec @ Rbasis)
    if lat_grad is not None:
        lat_grad += 0.5 * torch.einsum("ijr, ijra, ijrb -> ab", E_r_by_r, r_vec, r_vec)


def finish_pair_grad(
    system: dft.System,
    pos_grad: torch.Tensor | None,
    lat_grad: torch.Tensor | None,
) -> None:
    """All-reduce force/stress buffers over replica group and apply to `system`."""
    group = system.electrons.group
    if pos_grad is not None:
        if group.size() > 1:
            dist.all_reduce(pos_grad, group=group)
        assert system.ions.positions.grad is not None
        system.ions.positions.grad += pos_grad
    if lat_grad is not None:
        if group.size() > 1:
            dist.all_reduce(lat_grad, group=group)
        assert system.lattice.grad is not None
        system.lattice.grad += lat_grad


class _MeshCache(NamedTuple):
    """Cached real-space image mesh keyed on lattice basis and periodicity."""

    Rbasis: torch.Tensor
    periodic: tuple[bool, bool, bool]
    iR: torch.Tensor


class _PairChunk(NamedTuple):
    """Chunked real-space pair separations, mask, and lattice basis."""

    r_vec: torch.Tensor
    r_sq: torch.Tensor
    valid: torch.Tensor
    Rbasis: torch.Tensor
