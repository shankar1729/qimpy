"""Warm up `torch.compile` kernels and persist portable cache artifacts.

Run as:
    python -m qimpy.compile.warm_cache [--scope dft,fluid[,transport|all]] [-o PATH]

Runs across all visible local GPUs (or splits tasks across MPI ranks).
For example, on a 4-GPU node using SLURM (keeping all GPUs visible for NCCL):

    srun -n 4 -G 4 python -m qimpy.compile.warm_cache
"""

import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
import os
from pathlib import Path
import tempfile
import time
from typing import Callable, Iterator

from mpi4py import MPI
import torch

from qimpy import rc
from . import (
    compile as qimpy_compile,
    export_cache_bytes,
    get_cache_path,
    get_compile_mode,
    get_default_cache_path,
    is_torch_compile,
    merge_cache_blobs,
    update_compile,
    write_cache_blob,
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


def _select_device(gpu_id: int | None) -> None:
    """Configure `rc.device` and compiler backend without `torch.distributed`."""
    if gpu_id is None:
        rc.device = rc.cpu
        rc.use_accelerator = False
    else:
        torch.accelerator.set_device_index(gpu_id)
        rc.device = torch.device(gpu_id)
        rc.use_accelerator = True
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
    from qimpy.dft.electrons.xc import gga, lda, mgga

    # Unpack internal functionals by Jacob's rung and variant:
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

    # Nonlinear dielectric response kernel across gradient/cavity-derivative combinations:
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

    # Nonlinear steric ionic screening kernel across potential/cavity-derivative flags:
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

    # Finite-volume face reconstruction limiter kernel:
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

    # 1D-along-axis advection operator used by EMField:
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
    tasks: list[tuple[str, Callable[[], int]]],
    *,
    verbose: bool = True,
    prefix: str = "",
    atomic_lines: bool = False,
    reset_dynamo: bool = False,
) -> int:
    """Execute warm-up tasks sequentially, optionally printing `(x/N)` progress."""
    n_calls = 0
    n_tasks = len(tasks)
    for idx, (label, runner) in enumerate(tasks, 1):
        # Clear in-memory Dynamo guards between tasks to avoid hitting recompile_limit
        # across shared wrapper classes while keeping disk/artifact caches intact:
        if reset_dynamo and idx > 1 and is_torch_compile():
            torch._dynamo.reset()
        if verbose and not atomic_lines:
            print(f"  {prefix}({idx}/{n_tasks}) {label}...", end="", flush=True)
        t0 = time.perf_counter()
        n_calls += runner()
        dt = time.perf_counter() - t0
        if verbose:
            if atomic_lines:
                print(
                    f"  {prefix}({idx}/{n_tasks}) {label}... {dt:.2f}s",
                    flush=True,
                )
            else:
                print(f" {dt:.2f}s", flush=True)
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


def _build_scope_tasks(
    scopes: list[str], device: torch.device
) -> list[tuple[str, Callable[[], int]]]:
    task_builders = {
        "dft": _dft_tasks,
        "fluid": _fluid_tasks,
        "transport": _transport_tasks,
    }
    tasks: list[tuple[str, Callable[[], int]]] = []
    for scope in scopes:
        tasks.extend(task_builders[scope](device))
    return tasks


def warm_cache(
    scopes: list[str], output_path: Path | None = None
) -> tuple[Path, int, int]:
    """Compile kernels for `scopes` across MPI ranks/GPUs and save merged cache."""
    # Assign local GPUs and intra-GPU MPI slices across ranks:
    comm = rc.comm
    comm_node = comm.Split_type(MPI.COMM_TYPE_SHARED)
    comm_gpu: MPI.Comm | None = None
    try:
        i_node = comm_node.Get_rank()
        n_node = comm_node.Get_size()
        has_accel = torch.accelerator.is_available()
        n_gpus = torch.accelerator.device_count() if has_accel else 0

        if not has_accel:
            assignments = [(None, comm.rank, comm.size)]
        elif n_node >= n_gpus:
            gpu_id = i_node % n_gpus
            comm_gpu = comm.Split(color=gpu_id, key=comm.rank)
            assignments = [(gpu_id, comm_gpu.Get_rank(), comm_gpu.Get_size())]
        else:
            assignments = [(g, 0, 1) for g in range(i_node, n_gpus, n_node)]

        # Validate torch.compile availability and resolve output path:
        _select_device(assignments[0][0])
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
        if comm.rank == 0:
            gpu_info = f"{n_gpus} GPU(s)/node" if has_accel else "CPU"
            print(
                f"Warming torch.compile cache across {comm.size} rank(s) on "
                f"{gpu_info} (mode={get_compile_mode()!r}, "
                f"scopes={','.join(scopes)})...",
                flush=True,
            )

        # Compile assigned kernels in isolated scratch dirs and export per-rank blobs:
        try:
            from torch.compiler._cache import CacheArtifactManager

            fresh_cache = CacheArtifactManager.with_fresh_cache()
        except ImportError:
            fresh_cache = nullcontext()

        t_total = time.perf_counter()
        with _isolated_inductor_env(), fresh_cache:
            torch.compiler.reset()
            for gpu_id, sub_rank, sub_size in assignments:
                _select_device(gpu_id)
                tasks = _build_scope_tasks(scopes, rc.device)[sub_rank::sub_size]
                if comm.size > 1:
                    prefix = f"[rank {comm.rank}/{comm.size} {rc.device}] "
                elif len(assignments) > 1:
                    prefix = f"[{rc.device}] "
                else:
                    prefix = ""
                _run_tasks(
                    tasks,
                    verbose=True,
                    prefix=prefix,
                    atomic_lines=(comm.size > 1),
                    reset_dynamo=True,
                )
            local_blob, local_count = export_cache_bytes()

        # Gather, deduplicate, and write the merged cache blob from rank 0:
        if comm.size == 1:
            n_bytes, n_artifacts = len(local_blob), local_count
            if local_blob:
                write_cache_blob(target, local_blob)
        else:
            blobs = comm.gather(local_blob, root=0)
            if comm.rank == 0:
                merged_blob, n_artifacts = merge_cache_blobs(blobs or [])
                n_bytes = len(merged_blob)
                if merged_blob:
                    write_cache_blob(target, merged_blob)
            else:
                n_bytes, n_artifacts = 0, 0
            n_bytes, n_artifacts = comm.bcast((n_bytes, n_artifacts), root=0)

        total_elapsed = time.perf_counter() - t_total
        if comm.rank == 0:
            print(
                f"Saved {n_artifacts} artifacts ({n_bytes / 1e6:.2f} MB) "
                f"to {target} in {total_elapsed:.2f}s.",
                flush=True,
            )
        return target, n_bytes, n_artifacts
    finally:
        if comm_gpu is not None:
            comm_gpu.Free()
        comm_node.Free()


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
        help=(
            "Output path for the cache blob "
            "(default: QIMPY_COMPILE_CACHE or ~/.cache/qimpy/...)."
        ),
    )
    args = parser.parse_args(argv)
    scopes = parse_scopes(args.scope)
    warm_cache(scopes, args.output)


if __name__ == "__main__":
    main()
