from __future__ import annotations
import os
import warnings

import pytest

# Default tests to eager mode for fast startup (override with QIMPY_COMPILE_MODE):
os.environ.setdefault("QIMPY_COMPILE_MODE", "eager")


@pytest.hookimpl(hookwrapper=True)
def pytest_report_teststatus(report, config):
    """Add timing to test result if passed."""
    outcome = yield
    category, short_letter, verbose_word = outcome.get_result()
    if category == "passed":
        verbose_word = f"{verbose_word} in {report.duration:.2f}s"
        outcome.force_result((category, short_letter, verbose_word))


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Deselect mpi/mpi_skip tests cleanly when --with-mpi is toggled."""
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
