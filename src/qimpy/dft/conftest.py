from __future__ import annotations
from collections.abc import Callable, Iterator
from importlib import resources
import lzma
from pathlib import Path
import tempfile
from typing import Any

import pytest

from qimpy import rc
from qimpy.conftest import CrystalGeometry
from qimpy.dft import System
from qimpy.io import Unit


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
def mpi_tmp_path(tmp_path: Path) -> Iterator[Path]:
    """Return a single `tmp_path` shared across all MPI ranks."""
    shared_str = str(tmp_path) if rc.is_head else ""
    if rc.n_procs > 1:
        shared_str = rc.comm.bcast(shared_str, root=0)
        rc.comm.Barrier()
    yield Path(shared_str)
    if rc.n_procs > 1:
        rc.comm.Barrier()


@pytest.fixture
def make_dft_system(get_test_pseudo: Callable[..., str]) -> Callable[..., System]:
    """Return helper building parameterizable DFT `System` objects for tests."""

    def _make(
        name: str,
        *,
        symbol: str = "Si",
        relativistic: bool = False,
        ultrasoft: bool = False,
        spinorial: bool = False,
        spin_polarized: bool = False,
        a: float | None = None,
        c: float | None = None,
        delta: float = 0.0,
        compute_stress: bool = False,
        sym_override: str | None = None,
        k_size: tuple[int, int, int] = (2, 2, 2),
        use_inversion: bool = True,
        ke_cutoff: float = 5.0,
        real_wavefunctions: bool = False,
        n_bands: int | None = None,
        smearing: str | None = None,
        sigma: float | None = None,
        fillings_M: float | list[float] | None = None,
        lcao_iterations: int | None = None,
        functional: str | None = None,
        plus_U: dict[str, float] | None = None,
        exact_exchange: dict[str, Any] | None = None,
        vdw: dict[str, Any] | str | None = None,
        scf: dict[str, Any] | None = None,
        davidson: dict[str, Any] | None = None,
        k_path: dict[str, Any] | None = None,
        fixed_H: str | System = "",
        save_wavefunction: bool = True,
        process_grid_shape: tuple[int, int, int] | None = None,
    ) -> System:
        geom = CrystalGeometry.build(name, a=a, c=c, delta=delta)
        upf_file = get_test_pseudo(
            symbol, relativistic=relativistic, ultrasoft=ultrasoft
        )
        m_init: float | list[float] | None = (
            [0.0, 0.0, 1.0]
            if (spinorial and spin_polarized)
            else (1.0 if spin_polarized else None)
        )
        coords = [
            [symbol, *pos, {} if m_init is None else {"M": m_init}]
            for pos in geom.positions
        ]
        fillings_cfg: dict[str, Any] = {}
        if n_bands is not None:
            fillings_cfg["n_bands"] = n_bands
        if smearing is not None:
            fillings_cfg["smearing"] = smearing
        if sigma is not None:
            fillings_cfg["sigma"] = sigma
        if spin_polarized:
            fillings_cfg["M"] = m_init if fillings_M is None else fillings_M
        electrons_cfg: dict[str, Any] = dict(
            basis=dict(ke_cutoff=ke_cutoff, real_wavefunctions=real_wavefunctions),
            spinorial=spinorial,
            spin_polarized=spin_polarized,
            save_wavefunction=save_wavefunction,
        )
        if k_path is not None:
            electrons_cfg["k_path"] = k_path
        else:
            electrons_cfg["k_mesh"] = dict(size=k_size, use_inversion=use_inversion)
        if fixed_H:
            electrons_cfg["fixed_H"] = fixed_H
        if davidson is not None:
            electrons_cfg["davidson"] = davidson
        if fillings_cfg:
            electrons_cfg["fillings"] = fillings_cfg
        if lcao_iterations is not None:
            electrons_cfg["lcao"] = dict(n_iterations=lcao_iterations)
        if functional is not None or plus_U is not None or exact_exchange is not None:
            xc_cfg: dict[str, Any] = {}
            if functional is not None:
                xc_cfg["functional"] = functional
            if plus_U is not None:
                xc_cfg["plus_U"] = plus_U
            if exact_exchange is not None:
                xc_cfg["exact_exchange"] = exact_exchange
            electrons_cfg["xc"] = xc_cfg
        if scf is not None:
            electrons_cfg["scf"] = scf
        lattice_cfg = dict(geom.lattice_kwargs)
        if compute_stress:
            lattice_cfg["compute_stress"] = True
        return System(
            lattice=lattice_cfg,
            ions=dict(pseudopotentials=upf_file, coordinates=coords, vdw=vdw),
            symmetries=({} if sym_override is None else dict(override=sym_override)),
            electrons=electrons_cfg,
            process_grid_shape=process_grid_shape,
        )

    return _make


@pytest.fixture
def system_Si(make_dft_system: Callable[..., System]) -> System:
    return make_dft_system("Fd3m_diamond", ultrasoft=True, ke_cutoff=10.0)


@pytest.fixture
def system_Si_perturbed(make_dft_system: Callable[..., System]) -> System:
    return make_dft_system("Fd3m_diamond", delta=0.01, ultrasoft=True, ke_cutoff=10.0)


@pytest.fixture
def system_Si_vdw(make_dft_system: Callable[..., System]) -> System:
    return make_dft_system(
        "Fd3m_diamond", delta=0.01, ultrasoft=True, ke_cutoff=10.0, vdw="d2"
    )


@pytest.fixture
def system_Si_d3(make_dft_system: Callable[..., System]) -> System:
    return make_dft_system(
        "Fd3m_diamond",
        delta=0.01,
        ultrasoft=True,
        ke_cutoff=10.0,
        functional="mgga-r2scan",
        vdw="d3",
    )


@pytest.fixture
def system_Si_k_parallel_only(make_dft_system: Callable[..., System]) -> System:
    return make_dft_system(
        "Fd3m_diamond",
        ultrasoft=True,
        ke_cutoff=10.0,
        process_grid_shape=(1, -1, 1),
    )


@pytest.fixture
def system_Si_mgga_U(make_dft_system: Callable[..., System]) -> System:
    return make_dft_system(
        "Fd3m_diamond",
        delta=0.01,
        ultrasoft=False,
        spin_polarized=True,
        ke_cutoff=10.0,
        functional="mgga-tpss",
        plus_U={"Si s": 0.25, "Si p": 0.40},
        scf=dict(energy_threshold=1e-10, residual_threshold=1e-9),
    )


@pytest.fixture
def system_Si_uspp_mgga(make_dft_system: Callable[..., System]) -> System:
    return make_dft_system(
        "Fd3m_diamond",
        delta=0.01,
        ultrasoft=True,
        spin_polarized=True,
        ke_cutoff=10.0,
        functional="mgga-r2scan",
        scf=dict(energy_threshold=1e-10, residual_threshold=1e-9),
    )


@pytest.fixture
def system_Si_exx(make_dft_system: Callable[..., System]) -> System:
    return make_dft_system(
        "Fd3m_diamond",
        delta=0.01,
        ultrasoft=False,
        k_size=(2, 1, 1),
        ke_cutoff=6.0,
        functional="hyb-pbe0",
        scf=dict(
            energy_threshold=1e-10,
            residual_threshold=1e-9,
            eig_threshold=1e-9,
        ),
    )


@pytest.fixture
def system_Si_uspp_exx(make_dft_system: Callable[..., System]) -> System:
    return make_dft_system(
        "Fd3m_diamond",
        delta=0.01,
        ultrasoft=True,
        k_size=(2, 1, 1),
        ke_cutoff=6.0,
        functional="hyb-pbe0",
        scf=dict(
            energy_threshold=1e-10,
            residual_threshold=1e-9,
            eig_threshold=1e-9,
        ),
    )


def _make_H2O_system(
    test_pseudo_dir: Path,
    *,
    periodic: tuple[bool, bool, bool] = (True, True, True),
    coulomb: dict[str, Any] | None = None,
    fluid: dict[str, Any] | None = None,
    scf: dict[str, Any] | None = None,
) -> System:
    psp_filenames = [
        _resolve_test_pseudo(test_pseudo_dir, symbol, ultrasoft=True) for symbol in "OH"
    ]
    electrons_cfg: dict[str, Any] = dict(
        basis=dict(ke_cutoff=10.0, real_wavefunctions=True)
    )
    if scf is not None:
        electrons_cfg["scf"] = scf
    return System(
        lattice=dict(system=dict(name="Cubic", a=10.0), periodic=periodic),
        ions=dict(
            pseudopotentials=psp_filenames,
            fractional=False,
            coordinates=[
                ["H", 0.0, -1.43, 0.0],
                ["H", 0.0, +1.43, 0.0],
                ["O", 0.0, 0.0, 1.2],
            ],
        ),
        electrons=electrons_cfg,
        coulomb=coulomb,
        fluid=fluid,
        process_grid_shape=(1, 1, -1),
    )


@pytest.fixture
def system_H2O(test_pseudo_dir: Path) -> System:
    return _make_H2O_system(test_pseudo_dir)


@pytest.fixture
def system_H2O_fluid(test_pseudo_dir: Path) -> System:
    return _make_H2O_system(
        test_pseudo_dir,
        fluid=dict(solvent="H2O", linear=dict(threshold=1e-11)),
        scf=dict(n_iterations=40, energy_threshold=1e-10, residual_threshold=1e-9),
    )


@pytest.fixture
def system_H2O_isolated_fluid(test_pseudo_dir: Path) -> System:
    conc = 1.0 * Unit.MAP["M"]
    return _make_H2O_system(
        test_pseudo_dir,
        periodic=(False, False, False),
        fluid=dict(
            solvent="H2O",
            ions={"Na+": conc, "Cl-": conc},
            linear=dict(
                threshold=1e-11,
                GLSSA13=dict(),
            ),
        ),
        scf=dict(n_iterations=40, energy_threshold=1e-10, residual_threshold=1e-9),
    )


@pytest.fixture
def system_H2O_candle(test_pseudo_dir: Path) -> System:
    conc = 1.0 * Unit.MAP["M"]
    return _make_H2O_system(
        test_pseudo_dir,
        periodic=(False, False, False),
        fluid=dict(
            solvent="H2O",
            ions={"Na+": conc, "Cl-": conc},
            linear=dict(
                threshold=1e-11,
                CANDLE=dict(),
            ),
        ),
        scf=dict(n_iterations=40, energy_threshold=1e-10, residual_threshold=1e-9),
    )


@pytest.fixture
def system_H2O_nonlinear(test_pseudo_dir: Path) -> System:
    conc = 1.0 * Unit.MAP["M"]
    return _make_H2O_system(
        test_pseudo_dir,
        periodic=(False, False, False),
        fluid=dict(
            solvent="H2O",
            ions={"Na+": conc, "Cl-": conc},
            nonlinear=dict(
                energy_threshold=1e-11,
                grad_threshold=1e-6,
                GLSSA13=dict(),
            ),
        ),
        scf=dict(n_iterations=40, energy_threshold=1e-10, residual_threshold=1e-9),
    )


@pytest.fixture
def system_H2O_soft_sphere(test_pseudo_dir: Path) -> System:
    conc = 1.0 * Unit.MAP["M"]
    return _make_H2O_system(
        test_pseudo_dir,
        periodic=(False, False, False),
        fluid=dict(
            solvent="H2O",
            ions={"Na+": conc, "Cl-": conc},
            nonlinear=dict(
                energy_threshold=1e-11,
                grad_threshold=1e-6,
                SoftSphere=dict(ion_spacing=0.4, cavity_pressure=-1e-6),
            ),
        ),
        scf=dict(n_iterations=40, energy_threshold=1e-10, residual_threshold=1e-9),
    )


@pytest.fixture
def system_H2O_canon(test_pseudo_dir: Path) -> System:
    conc = 1.0 * Unit.MAP["M"]
    return _make_H2O_system(
        test_pseudo_dir,
        periodic=(False, False, False),
        fluid=dict(
            solvent="H2O",
            ions={"Na+": conc, "Cl-": conc},
            nonlinear=dict(
                energy_threshold=1e-11,
                grad_threshold=1e-6,
                CANON=dict(ion_spacing=0.6, cavity_pressure=-1e-6),
            ),
        ),
        scf=dict(n_iterations=40, energy_threshold=1e-10, residual_threshold=1e-9),
    )


@pytest.fixture
def system_H2O_sga13(test_pseudo_dir: Path) -> System:
    conc = 1.0 * Unit.MAP["M"]
    return _make_H2O_system(
        test_pseudo_dir,
        periodic=(False, False, False),
        fluid=dict(
            solvent="H2O",
            ions={"Na+": conc, "Cl-": conc},
            nonlinear=dict(
                energy_threshold=1e-11,
                grad_threshold=1e-6,
                SGA13={},
            ),
        ),
        scf=dict(n_iterations=40, energy_threshold=1e-10, residual_threshold=1e-9),
    )


@pytest.fixture
def system_H2O_salsa(test_pseudo_dir: Path) -> System:
    conc = 1.0 * Unit.MAP["M"]
    return _make_H2O_system(
        test_pseudo_dir,
        periodic=(False, False, False),
        fluid=dict(
            solvent="H2O",
            ions={"Na+": conc, "Cl-": conc},
            salsa=dict(threshold=1e-11),
        ),
        scf=dict(n_iterations=40, energy_threshold=1e-10, residual_threshold=1e-9),
    )
