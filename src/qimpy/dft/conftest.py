from __future__ import annotations
from collections.abc import Callable, Iterator
from importlib import resources
import lzma
from pathlib import Path
import tempfile

import pytest

from qimpy import rc
from qimpy.dft import System


@pytest.fixture(scope="session")
def test_pseudo_dir() -> Iterator[Path]:
    """Decompress packaged test pseudopotentials once per session (MPI-safe)."""
    tmp_dir = (
        tempfile.TemporaryDirectory(prefix="qimpy_test_pseudos_")
        if rc.is_head
        else None
    )
    pseudo_dir_str = tmp_dir.name if tmp_dir is not None else ""
    if rc.n_procs > 1:
        pseudo_dir_str = rc.comm.bcast(pseudo_dir_str, root=0)
    pseudo_dir = Path(pseudo_dir_str)
    if rc.is_head:
        pkg = resources.files("qimpy.dft.ions.test_pseudos")
        for item in pkg.iterdir():
            if item.name.endswith(".xz"):
                (pseudo_dir / item.name[:-3]).write_bytes(
                    lzma.decompress(item.read_bytes())
                )
    if rc.n_procs > 1:
        rc.comm.Barrier()
    try:
        yield pseudo_dir
    finally:
        if rc.n_procs > 1:
            rc.comm.Barrier()
        if tmp_dir is not None:
            tmp_dir.cleanup()


def _resolve_test_pseudo(
    pseudo_dir: Path,
    symbol: str,
    *,
    relativistic: bool = False,
    ultrasoft: bool = False,
) -> str:
    """Return path to packaged test pseudopotential for `(symbol, relativistic, ultrasoft)`."""
    rel_tag = "rel-pbe" if relativistic else "pbe"
    type_tag = "us" if ultrasoft else "nc"
    candidates = [f"{symbol}.{rel_tag}-{type_tag}.upf"]
    if ultrasoft and not relativistic:
        candidates.append(f"{symbol}.pbe.uspp")
    for name in candidates:
        path = pseudo_dir / name
        if path.exists():
            return str(path)
    raise FileNotFoundError(
        f"No packaged test pseudopotential found in {pseudo_dir} for "
        f"{symbol=} {relativistic=} {ultrasoft=}"
    )


@pytest.fixture
def get_test_pseudo(test_pseudo_dir: Path) -> Callable[..., str]:
    """Return helper resolving packaged test pseudopotential paths."""

    def _get(
        symbol: str, *, relativistic: bool = False, ultrasoft: bool = False
    ) -> str:
        return _resolve_test_pseudo(
            test_pseudo_dir, symbol, relativistic=relativistic, ultrasoft=ultrasoft
        )

    return _get


@pytest.fixture
def system_Si(test_pseudo_dir: Path) -> System:
    return make_system_Si(test_pseudo_dir)


@pytest.fixture
def system_Si_perturbed(test_pseudo_dir: Path) -> System:
    return make_system_Si(test_pseudo_dir, perturbed=True)


@pytest.fixture
def system_Si_k_parallel_only(test_pseudo_dir: Path) -> System:
    return make_system_Si(test_pseudo_dir, k_parallel_only=True)


def make_system_Si(
    test_pseudo_dir: Path,
    perturbed: bool = False,
    k_parallel_only: bool = False,
) -> System:
    psp_filename = _resolve_test_pseudo(test_pseudo_dir, "Si", ultrasoft=True)
    delta = 0.01 if perturbed else 0.0  # lower symmetries by displacing an atom
    return System(
        lattice=dict(system=dict(name="Cubic", modification="face-centered", a=10.35)),
        ions=dict(
            pseudopotentials=psp_filename,
            coordinates=[["Si", 0.0, 0.0, 0.0], ["Si", 0.25, 0.25, 0.25 + delta]],
        ),
        electrons=dict(basis=dict(ke_cutoff=10.0), k_mesh=dict(size=[2, 2, 2])),
        process_grid_shape=((1, -1, 1) if k_parallel_only else None),
    )


@pytest.fixture
def system_H2O(test_pseudo_dir: Path) -> System:
    psp_filenames = [
        _resolve_test_pseudo(test_pseudo_dir, symbol, ultrasoft=True) for symbol in "OH"
    ]
    return System(
        lattice=dict(system=dict(name="Cubic", a=10.0)),
        ions=dict(
            pseudopotentials=psp_filenames,
            fractional=False,
            coordinates=[
                ["H", 0.0, -1.43, 0.0],
                ["H", 0.0, +1.43, 0.0],
                ["O", 0.0, 0.0, 1.2],
            ],
        ),
        electrons=dict(basis=dict(ke_cutoff=10.0, real_wavefunctions=True)),
        process_grid_shape=(1, 1, -1),
    )
