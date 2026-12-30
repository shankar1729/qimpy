"""Warm up `torch.compile` kernels on a single process and persist cache artifacts.

Run as:
    python -m qimpy.compile.warm_cache [--scope dft,fluid[,transport|all]] [-o PATH]

For GPU jobs on a cluster, run with a single process on a GPU node
so that compiled artifacts match the target GPU architecture.
For example, using SLURM:

    srun -n 1 -G 1 python -m qimpy.compile.warm_cache
"""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import time
from typing import Callable, Iterator

import torch

from qimpy import rc
from . import (
    compile as qimpy_compile,
    get_cache_path,
    get_compile_mode,
    get_default_cache_path,
    is_torch_compile,
    save_cache,
    update_compile,
)

_ALL_SCOPES = ("dft", "fluid", "transport")
_DEFAULT_SCOPES = ("dft", "fluid")
_GRID_SHAPE = (4, 4, 4)


@contextmanager
def _isolated_inductor_env() -> Iterator[None]:
    """Use a fresh temporary Inductor/Triton cache directory during warm-up."""
    with tempfile.TemporaryDirectory(prefix="qimpy_warm_cache_") as tmp_dir:
        prev_inductor = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        prev_triton = os.environ.get("TRITON_CACHE_DIR")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = tmp_dir
        os.environ["TRITON_CACHE_DIR"] = os.path.join(tmp_dir, "triton")
        try:
            yield
        finally:
            if prev_inductor is None:
                os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
            else:
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = prev_inductor
            if prev_triton is None:
                os.environ.pop("TRITON_CACHE_DIR", None)
            else:
                os.environ["TRITON_CACHE_DIR"] = prev_triton


def _init_single_process() -> None:
    """Configure `rc.device` and compiler backend on a single process without c10d."""
    if rc.n_procs > 1:
        raise RuntimeError(
            "warm_cache must run on a single process (1 MPI rank); "
            f"got {rc.n_procs} processes."
        )
    if torch.accelerator.is_available():
        torch.accelerator.set_device_index(0)
        rc.device = torch.device(0)
        rc.use_accelerator = True
    else:
        rc.device = rc.cpu
        rc.use_accelerator = False
    update_compile(rc.device, rc.use_accelerator)


def _eval_xc(
    functional, *, spin_polarized: bool, requires_grad: bool, device: torch.device
) -> None:
    """Execute one XC functional across spin channels and grad setting."""
    n_spins = 2 if spin_polarized else 1
    n = torch.full((n_spins, *_GRID_SHAPE), 0.25, dtype=torch.double, device=device)
    if spin_polarized:
        n[1] = 0.15
    sigma = (
        torch.full(
            (2 * n_spins - 1, *_GRID_SHAPE), 0.05, dtype=torch.double, device=device
        )
        if functional.needs_sigma
        else torch.tensor(0.0, device=device)
    )
    lap = (
        torch.full((n_spins, *_GRID_SHAPE), 0.01, dtype=torch.double, device=device)
        if functional.needs_lap
        else torch.tensor(0.0, device=device)
    )
    tau = (
        torch.full((n_spins, *_GRID_SHAPE), 0.1, dtype=torch.double, device=device)
        if functional.needs_tau
        else torch.tensor(0.0, device=device)
    )
    if requires_grad:
        n.grad = torch.zeros_like(n)
        sigma.grad = torch.zeros_like(sigma)
        lap.grad = torch.zeros_like(lap)
        tau.grad = torch.zeros_like(tau)
    functional(n, sigma, lap, tau, requires_grad)


def _make_xc_task(
    make_functional: Callable[[], object], device: torch.device
) -> Callable[[], int]:
    """Create deferred XC warm-up task so functional objects construct lazily."""

    def _run() -> int:
        functional = make_functional()
        n_calls = 0
        for spin_polarized in (False, True):
            for requires_grad in (True, False):
                _eval_xc(
                    functional,
                    spin_polarized=spin_polarized,
                    requires_grad=requires_grad,
                    device=device,
                )
                n_calls += 1
        return n_calls

    return _run


def _dft_tasks(device: torch.device) -> list[tuple[str, Callable[[], int]]]:
    """Return `(label, runner)` tasks for all internal LDA, GGA, and MGGA XC functionals."""
    from functools import partial
    from qimpy.dft.electrons.xc import gga, lda, mgga

    specs: list[tuple[str, Callable[[], object]]] = [
        ("DFT XC: lda.ke_tf", lda.ke_tf),
        ("DFT XC: lda.x_slater", lda.x_slater),
        ("DFT XC: lda.c_pz", lda.c_pz),
        ("DFT XC: lda.c_pw (standard)", partial(lda.c_pw, high_precision=False)),
        ("DFT XC: lda.c_pw (high_precision)", partial(lda.c_pw, high_precision=True)),
        ("DFT XC: lda.c_vwn", lda.c_vwn),
        ("DFT XC: lda.xc_teter", lda.xc_teter),
        ("DFT XC: gga.x_pbe", partial(gga.x_pbe, sol=False)),
        ("DFT XC: gga.x_pbe (sol)", partial(gga.x_pbe, sol=True)),
        ("DFT XC: gga.x_wpbe", gga.x_wpbe),
        ("DFT XC: gga.c_pbe", partial(gga.c_pbe, sol=False)),
        ("DFT XC: gga.c_pbe (sol)", partial(gga.c_pbe, sol=True)),
        ("DFT XC: mgga.x_tpss", partial(mgga.x_tpss, rev=False)),
        ("DFT XC: mgga.x_tpss (rev)", partial(mgga.x_tpss, rev=True)),
        ("DFT XC: mgga.c_tpss", partial(mgga.c_tpss, rev=False)),
        ("DFT XC: mgga.c_tpss (rev)", partial(mgga.c_tpss, rev=True)),
        *(
            (f"DFT XC: mgga.x_scan ({v})", partial(mgga.x_scan, variant=v))
            for v in ("scan", "rscan", "r2scan")
        ),
        *(
            (f"DFT XC: mgga.c_scan ({v})", partial(mgga.c_scan, variant=v))
            for v in ("scan", "rscan", "r2scan")
        ),
    ]
    return [(label, _make_xc_task(factory, device)) for label, factory in specs]


def _fluid_tasks(device: torch.device) -> list[tuple[str, Callable[[], int]]]:
    """Return `(label, runner)` tasks for Nonlinear fluid spline kernels."""
    from qimpy.fluid._nonlinear import _DielectricLookup, _ScreeningLookup
    from qimpy.fluid._solvent_properties import get_dielectric_properties
    from qimpy.io import Unit

    flags = ((False, False), (True, False), (True, True), (False, True))

    def _run_dielectric() -> int:
        h2o = get_dielectric_properties()["H2O"]
        T = 298.0 * Unit.MAP["K"]
        dielectric = _DielectricLookup(
            linear=False,
            T=T,
            N_mol=h2o.N_bulk,
            p_mol=h2o.p_mol,
            eps_bulk=h2o.epsilon_0,
            eps_inf=h2o.epsilon_inf,
        )
        s = torch.full(_GRID_SHAPE, 0.5, dtype=torch.double, device=device)
        Dphi = torch.full((3, *_GRID_SHAPE), 1e-2, dtype=torch.double, device=device)
        for need_deriv, need_shape in flags:
            dielectric.apply(s, Dphi, need_dphi=need_deriv, need_shape=need_shape)
        return len(flags)

    def _run_screening() -> int:
        T = 298.0 * Unit.MAP["K"]
        screening = _ScreeningLookup(
            linear=False,
            T=T,
            kappa_sq=1e-4,
            N_ion=1e-5,
            Z_anion=-1.0,
            Vhs_plus=4.0,
            Vhs_minus=4.0,
        )
        s = torch.full(_GRID_SHAPE, 0.5, dtype=torch.double, device=device)
        phi = torch.full(_GRID_SHAPE, 1e-2, dtype=torch.double, device=device)
        for need_deriv, need_shape in flags:
            screening.apply(s, phi, need_phi=need_deriv, need_shape=need_shape)
        return len(flags)

    return [
        ("Fluid: Nonlinear dielectric", _run_dielectric),
        ("Fluid: Nonlinear screening", _run_screening),
    ]


def _transport_tasks(device: torch.device) -> list[tuple[str, Callable[[], int]]]:
    """Return `(label, runner)` tasks for transport compiled kernels."""
    from qimpy.transport.advect import Advect
    from qimpy.transport.geometry._geometry import _face_limiter

    def _run_face_limiter() -> int:
        compiled_limiter = qimpy_compile(_face_limiter)
        n_cells, n_sel, n_faces, n_nbr, n_kbb = 16, 8, 3, 4, 2
        rho = torch.rand((n_cells, n_kbb), dtype=torch.double, device=device)
        rho_sel = rho[:n_sel]
        neighbors = torch.randint(
            0, n_cells, (n_sel, n_nbr), dtype=torch.long, device=device
        )
        recon = torch.rand((n_sel, n_faces, n_nbr), dtype=torch.double, device=device)
        compiled_limiter(rho_sel, rho, neighbors, recon, 0.0)
        return 1

    def _run_advect() -> int:
        advect = qimpy_compile(Advect(cent_diff_deriv=False))
        flux = torch.rand((2, 2, 3, 2, 2, 8), dtype=torch.double, device=device)
        riemann_mask = torch.ones(
            (1, 1, 1, 1, 1, 6, 2), dtype=torch.double, device=device
        )
        advect(flux, riemann_mask, axis=-1)
        return 1

    return [
        ("Transport: face limiter", _run_face_limiter),
        ("Transport: EMField Advect", _run_advect),
    ]


def _run_tasks(
    tasks: list[tuple[str, Callable[[], int]]], *, verbose: bool = True
) -> int:
    """Execute warm-up tasks sequentially, optionally printing `(x/N)` progress."""
    n_calls = 0
    n_tasks = len(tasks)
    for idx, (label, runner) in enumerate(tasks, 1):
        if verbose:
            print(f"  ({idx}/{n_tasks}) {label}...", end="", flush=True)
        t0 = time.perf_counter()
        n_calls += runner()
        if verbose:
            print(f" {time.perf_counter() - t0:.2f}s", flush=True)
    return n_calls


def warm_dft(device: torch.device, *, verbose: bool = True) -> int:
    """Warm all internal LDA, GGA, and MGGA XC functionals; return call count."""
    return _run_tasks(_dft_tasks(device), verbose=verbose)


def warm_fluid(device: torch.device, *, verbose: bool = True) -> int:
    """Warm Nonlinear dielectric and screening spline kernels; return call count."""
    return _run_tasks(_fluid_tasks(device), verbose=verbose)


def warm_transport(device: torch.device, *, verbose: bool = True) -> int:
    """Warm transport face-limiter and Advect kernels; return call count."""
    return _run_tasks(_transport_tasks(device), verbose=verbose)


def parse_scopes(raw_scopes: list[str] | None) -> list[str]:
    """Normalize `--scope` arguments into an ordered, deduplicated list."""
    if not raw_scopes:
        return list(_DEFAULT_SCOPES)
    selected: list[str] = []
    for item in raw_scopes:
        for token in item.split(","):
            name = token.strip().lower()
            if not name:
                continue
            if name == "all":
                for scope in _ALL_SCOPES:
                    if scope not in selected:
                        selected.append(scope)
            elif name in _ALL_SCOPES:
                if name not in selected:
                    selected.append(name)
            else:
                raise ValueError(
                    f"Unknown warm-up scope {name!r}; expected one of "
                    f"{', '.join((*_ALL_SCOPES, 'all'))}."
                )
    return selected or list(_DEFAULT_SCOPES)


def warm_cache(
    scopes: list[str], output_path: Path | None = None
) -> tuple[Path, int, int]:
    """Compile kernels for `scopes` and save portable cache artifacts to `output_path`."""
    _init_single_process()
    if not is_torch_compile():
        raise RuntimeError(
            f"torch.compile is disabled (mode={get_compile_mode()!r}). "
            "Run on a supported GPU/toolchain or set QIMPY_COMPILE_MODE=default."
        )

    target = (
        output_path.expanduser()
        if output_path is not None
        else (
            get_cache_path(rc.device, rc.use_accelerator)
            or get_default_cache_path(rc.device, rc.use_accelerator)
        )
    )
    print(
        f"Warming torch.compile cache on device={rc.device} "
        f"(mode={get_compile_mode()!r}, scopes={','.join(scopes)})...",
        flush=True,
    )

    task_builders = {
        "dft": _dft_tasks,
        "fluid": _fluid_tasks,
        "transport": _transport_tasks,
    }
    tasks: list[tuple[str, Callable[[], int]]] = []
    for scope in scopes:
        tasks.extend(task_builders[scope](rc.device))

    t_total = time.perf_counter()
    with _isolated_inductor_env():
        _run_tasks(tasks, verbose=True)
        n_bytes, n_artifacts = save_cache(target)
    total_elapsed = time.perf_counter() - t_total
    print(
        f"Saved {n_artifacts} artifacts ({n_bytes / 1e6:.2f} MB) "
        f"to {target} in {total_elapsed:.2f}s.",
        flush=True,
    )
    return target, n_bytes, n_artifacts


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for `python -m qimpy.compile.warm_cache`."""
    parser = argparse.ArgumentParser(
        prog="qimpy.compile.warm_cache",
        description="Warm up QimPy torch.compile kernels into a portable cache blob.",
    )
    parser.add_argument(
        "--scope",
        action="append",
        help=(
            "Comma-separated or repeated scopes from {dft, fluid, transport, all}. "
            "Default: dft,fluid."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output path for the cache blob (default: QIMPY_COMPILE_CACHE or ~/.cache/qimpy/...).",
    )
    args = parser.parse_args(argv)
    scopes = parse_scopes(args.scope)
    warm_cache(scopes, args.output)


if __name__ == "__main__":
    main()
