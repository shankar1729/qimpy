"""Compilation backend selection for QimPy (`torch.compile`, `torch.jit.script`, eager)."""

from functools import partial
import importlib.util
import os
import shutil
from typing import Any, Callable, TypeVar
import warnings

import torch

__all__ = (
    "compile",
    "get_compile_mode",
    "is_torch_compile",
    "update_compile",
)

T = TypeVar("T")

_HAS_JIT_SCRIPT = importlib.util.find_spec("torch.jit") is not None and hasattr(
    getattr(torch, "jit", None), "script"
)

_compile_mode: str = "eager"
_using_torch_compile: bool = False


def _compile_eager(fn: T) -> T:
    return fn


_compile: Callable[[Any], Any] = _compile_eager


def _compile_jit_script(fn: T) -> T:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*torch\.jit\.script.*deprecated.*",
            category=FutureWarning,
        )
        return torch.jit.script(fn)


def _auto_compile_mode(device: torch.device, use_accelerator: bool) -> str:
    """Select default compilation mode based on available hardware and toolchain."""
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


def update_compile(device: torch.device, use_accelerator: bool) -> None:
    """Update active compiler callable from `QIMPY_COMPILE_MODE` and `device`."""
    global _compile, _compile_mode, _using_torch_compile
    mode = os.environ.get("QIMPY_COMPILE_MODE", "auto").lower()
    if mode == "auto":
        mode = _auto_compile_mode(device, use_accelerator)
    if mode in ("", "none", "eager", "0", "false"):
        _compile = _compile_eager
        _compile_mode = "eager"
        _using_torch_compile = False
    elif mode == "jit-script":
        if _HAS_JIT_SCRIPT:
            _compile = _compile_jit_script
            _compile_mode = "jit-script"
        else:
            _compile = _compile_eager
            _compile_mode = "eager"
        _using_torch_compile = False
    else:
        _compile = partial(torch.compile, mode=mode, dynamic=True)
        _compile_mode = mode
        _using_torch_compile = True


def get_compile_mode() -> str:
    """Return resolved compilation mode name (`"eager"`, `"jit-script"`, or inductor mode)."""
    return _compile_mode


def is_torch_compile() -> bool:
    """Return whether `compile` currently delegates to `torch.compile`."""
    return _using_torch_compile


def compile(fn: T) -> T:
    """Compile a callable or `torch.nn.Module` according to `QIMPY_COMPILE_MODE`.
    Supported values: `"auto"` (default; uses `torch.compile(..., dynamic=True)`
    on CPU with a C++ compiler or Volta+ CUDA GPUs with Triton, and `torch.jit.script`
    on older GPUs), `"eager"` (also `""`, `"none"`, `"0"`, `"false"`),
    `"jit-script"`, or any `torch.compile` mode name (e.g., `"default"`,
    `"reduce-overhead"`, `"max-autotune"`).
    """
    return _compile(fn)


update_compile(torch.device("cpu"), False)
