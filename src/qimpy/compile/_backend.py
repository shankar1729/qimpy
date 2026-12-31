"""Compilation backend selection for QimPy (`torch.compile`, `torch.jit.script`, eager)."""

from functools import partial
import importlib.util
import os
import shutil
from typing import Literal, TypeVar
import warnings

import torch

__all__ = (
    "CompileReps",
    "compile",
    "get_compile_mode",
    "is_torch_compile",
    "update_compile",
)

T = TypeVar("T")
CompileReps = Literal["low", "high"]

_HAS_JIT_SCRIPT = importlib.util.find_spec("torch.jit") is not None and hasattr(
    getattr(torch, "jit", None), "script"
)
_DISABLED_MODES = ("", "none", "eager", "0", "false")
_VALID_REPS = ("low", "high")

_device: torch.device = torch.device("cpu")
_use_accelerator: bool = False


def _compile_eager(fn: T) -> T:
    return fn


def _compile_jit_script(fn: T) -> T:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*torch\.jit\.script.*deprecated.*",
            category=FutureWarning,
        )
        return torch.jit.script(fn)


def _auto_compile_mode(
    device: torch.device, use_accelerator: bool, reps: CompileReps = "high"
) -> str:
    """Select default compilation mode from hardware, toolchain, and `reps`."""
    if reps not in _VALID_REPS:
        raise ValueError(
            f"Unknown compile reps {reps!r}; expected one of {_VALID_REPS}."
        )
    if reps == "low":
        return "jit-script" if _HAS_JIT_SCRIPT else "eager"
    if torch.cuda.is_available():
        has_triton = importlib.util.find_spec("triton") is not None
        dev = device if use_accelerator else 0
        if has_triton and (
            (torch.version.hip is not None)
            or (torch.cuda.get_device_capability(dev)[0] >= 7)
        ):
            # ROCm or Volta+ NVIDIA GPU with Triton: use torch.compile
            return "default"
        # No triton or older GPU: fallback to torch.jit.script if available
        return "jit-script" if _HAS_JIT_SCRIPT else "eager"
    if torch.accelerator.is_available():
        # Non CUDA/ROCm-accelerator: disable compilation
        return "eager"
    if shutil.which(os.environ.get("CXX", "c++")) is not None:
        # CPU with C++ compiler: use torch.compile
        return "default"
    # CPU without C++ compiler: disable compilation
    return "eager"


def _resolve_mode(domain: str = "", reps: CompileReps = "high") -> str:
    """Resolve effective mode from per-domain/global env vars and `reps`."""
    if reps not in _VALID_REPS:
        raise ValueError(
            f"Unknown compile reps {reps!r}; expected one of {_VALID_REPS}."
        )
    raw: str | None = None
    if domain:
        raw = os.environ.get(f"QIMPY_COMPILE_MODE_{domain.strip().upper()}")
    if raw is None:
        raw = os.environ.get("QIMPY_COMPILE_MODE", "auto")
    mode = raw.strip().lower()
    if mode == "auto":
        mode = _auto_compile_mode(_device, _use_accelerator, reps)
    if mode in _DISABLED_MODES:
        return "eager"
    if mode == "jit-script":
        return "jit-script" if _HAS_JIT_SCRIPT else "eager"
    return mode


def update_compile(device: torch.device, use_accelerator: bool) -> None:
    """Update target device metadata used when resolving `"auto"` compile modes."""
    global _device, _use_accelerator
    _device = device
    _use_accelerator = use_accelerator


def get_compile_mode(domain: str = "", reps: CompileReps = "high") -> str:
    """Return resolved compilation mode (`"eager"`, `"jit-script"`, or inductor mode)."""
    return _resolve_mode(domain=domain, reps=reps)


def is_torch_compile(domain: str = "", reps: CompileReps = "high") -> bool:
    """Return whether `compile` delegates to `torch.compile` for `(domain, reps)`."""
    return get_compile_mode(domain=domain, reps=reps) not in ("eager", "jit-script")


def compile(fn: T, *, domain: str = "", reps: CompileReps = "high") -> T:
    """Compile a callable or `torch.nn.Module`.

    Controlled by `QIMPY_COMPILE_MODE_<DOMAIN>` (when `domain` is given) and the
    top-level `QIMPY_COMPILE_MODE` fallback (default `"auto"`). Supported values are
    `"auto"`, `"eager"` (also `""`, `"none"`, `"0"`, `"false"`), `"jit-script"`, or any
    `torch.compile` mode name (e.g., `"default"`, `"reduce-overhead"`, `"max-autotune"`).

    Under `"auto"`, `reps="high"` selects `torch.compile(..., dynamic=True)` on CPU
    with a C++ compiler or Volta+ CUDA/ROCm GPUs with Triton (falling back to
    `torch.jit.script` on older GPUs), while `reps="low"` selects `torch.jit.script`
    to avoid excessive Inductor startup overhead on outer-loop kernels.
    """
    mode = _resolve_mode(domain=domain, reps=reps)
    if mode == "eager":
        return _compile_eager(fn)
    if mode == "jit-script":
        return _compile_jit_script(fn)
    return partial(torch.compile, mode=mode, dynamic=True)(fn)


update_compile(torch.device("cpu"), False)
