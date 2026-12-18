from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
import pytest
import torch

from . import rc
from .lattice import Lattice
from .symmetries import LabeledPositions


@pytest.hookimpl(hookwrapper=True)
def pytest_report_teststatus(report, config):
    """Add timing to test result if passed."""
    outcome = yield
    category, short_letter, verbose_word = outcome.get_result()
    if category == "passed":
        verbose_word = f"{verbose_word} in {report.duration:.2f}s"
        outcome.force_result((category, short_letter, verbose_word))


@pytest.fixture(scope="session", autouse=True)
def init_run_config():
    rc.init()
    yield
    rc.free()


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    # Modify pytest-mpi to deselect instead of skip mpi/non-mpi tests based on mode:
    with_mpi = config.getoption("--with-mpi")
    deselect_mark = "mpi_skip" if with_mpi else "mpi"
    removed = []
    kept = []
    for item in items:
        if item.get_closest_marker(deselect_mark):
            removed.append(item)
        else:
            # Guard against directory names (e.g. qimpy/mpi/) matching pytest-mpi's keyword check:
            if not with_mpi and item.get_closest_marker("mpi") is None:
                item.own_markers = [
                    m
                    for m in item.own_markers
                    if not (
                        m.name == "skip"
                        and m.kwargs.get("reason") == "need --with-mpi option to run"
                    )
                ]
            kept.append(item)
    if removed:
        config.hook.pytest_deselected(items=removed)
        items[:] = kept


def pytest_configure(config):
    warnings.filterwarnings("ignore", message=".*Sparse.*")


def check_derivative(
    calc_energy: Callable[[Any], float | torch.Tensor],
    direction: Any,
    step: float,
    dE_analytic: float,
    *,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> None:
    """Assert 4th-order finite-difference derivative matches `dE_analytic`.
    Evaluates `calc_energy((scale * step) * direction)` across the 4-point stencil.
    """
    dE_fd = 0.0
    for scale, weight in ((-2, 1 / 12), (-1, -2 / 3), (1, 2 / 3), (2, -1 / 12)):
        E_t = calc_energy((scale * step) * direction)
        dE_fd += weight * float(E_t.detach() if isinstance(E_t, torch.Tensor) else E_t)
    dE_fd /= step
    assert np.isclose(dE_analytic, dE_fd, rtol=rtol, atol=atol)


@dataclass
class CrystalGeometry:
    """Shared lattice, fractional coordinates, and optional symmetry labels.
    Used to parameterize synthetic geometries with specific space groups,
    shared between tests of just the symmetries, and of DFT systems."""

    lattice_kwargs: dict[str, Any]
    positions: list[list[float]]
    lattice: Lattice
    labeled_positions: LabeledPositions | None

    @classmethod
    def build(
        cls,
        name: str,
        *,
        a: float | None = None,
        c: float | None = None,
        delta: float = 0.0,
        periodic: tuple[bool, bool, bool] = (True, True, True),
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        vectors: torch.Tensor | None = None,
        pseudovectors: torch.Tensor | None = None,
    ) -> CrystalGeometry:
        """Construct a named `CrystalGeometry` by symmetry group and lattice type."""
        positions: list[list[float]]
        if name == "Oh_skewed":
            U = torch.tensor(
                [[3.0, 2.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 1.0]],
                dtype=torch.double,
                device=rc.device,
            )
            lattice_kwargs: dict[str, Any] = dict(Rbasis=(5.0 if a is None else a) * U)
            positions = []
        elif name == "Oh_cubic":
            lattice_kwargs = dict(
                system=dict(name="cubic", a=(5.0 if a is None else a))
            )
            positions = []
        elif name == "Oh_atom":
            lattice_kwargs = dict(
                system=dict(name="cubic", a=(16.0 if a is None else a))
            )
            positions = [[0.0, 0.0, 0.0]]
        elif name == "Fd3m_diamond":
            lattice_kwargs = dict(
                system=dict(
                    name="cubic",
                    modification="face-centered",
                    a=(10.35 if a is None else a),
                )
            )
            positions = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25 + delta]]
        elif name == "D4h_nonsymmorphic":
            lattice_kwargs = dict(
                system=dict(name="cubic", a=(5.0 if a is None else a))
            )
            positions = [[0.0, 0.0, 0.25], [0.5, 0.0, 0.75 + delta]]
        elif name == "D3h_ring":
            lattice_kwargs = dict(
                system=dict(
                    name="hexagonal",
                    a=(9.6 if a is None else a),
                    c=(11.0 if c is None else c),
                )
            )
            positions = [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [-0.2, -0.2, 0.0]]
        elif name == "D6h_dimer":
            lattice_kwargs = dict(
                system=dict(
                    name="hexagonal",
                    a=(8.0 if a is None else a),
                    c=(10.0 if c is None else c),
                )
            )
            positions = [[0.0, 0.0, -0.2], [0.0, 0.0, 0.2]]
        elif name == "C1_triclinic":
            lattice_kwargs = dict(
                system=dict(
                    name="triclinic",
                    a=7.5,
                    b=8.0,
                    c=8.5,
                    alpha=1.45,
                    beta=1.60,
                    gamma=1.70,
                )
            )
            positions = [
                [0.15, 0.05, 0.02],
                [-0.08, 0.22, -0.04],
                [-0.21, -0.17, 0.09],
            ]
        elif name in ("C4v_polar", "C4h_axial"):
            lattice_kwargs = dict(
                system=dict(name="cubic", a=(5.0 if a is None else a))
            )
            positions = [[0.0, 0.0, 0.0]]
            z_vec = torch.tensor(
                [[[0.0, 0.0, 1.0]]], dtype=torch.double, device=rc.device
            )
            if name == "C4v_polar":
                vectors = z_vec
            else:
                pseudovectors = z_vec
        else:
            raise ValueError(f"Unknown test geometry: {name}")

        lattice_kwargs["periodic"] = periodic
        lattice_kwargs["center"] = center
        lattice = Lattice(**lattice_kwargs)
        labeled_positions = (
            LabeledPositions(
                positions=torch.tensor(positions, dtype=torch.double, device=rc.device),
                scalars=torch.ones(
                    (1, len(positions)), dtype=torch.double, device=rc.device
                ),
                vectors=vectors,
                pseudovectors=pseudovectors,
            )
            if positions
            else None
        )
        return cls(
            lattice_kwargs=lattice_kwargs,
            positions=positions,
            lattice=lattice,
            labeled_positions=labeled_positions,
        )
